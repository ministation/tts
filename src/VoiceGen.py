"""Быстрая генерация голосов Silero на CPU.

Голос Silero v3_1_ru это тензор 2x128 в .pt: строка 0 (mel) задаёт тембр и
высоту, строка 1 это темп (0:64) и интонация (64:128). Новый голос можно
получить без обучения: возмутить mel-эмбеддинг подходящего якоря или взять
случайный, а затем проверить высоту тона (F0), разборчивость через
faster-whisper и отличие от уже существующих голосов через ECAPA.
"""
from __future__ import annotations

import glob
import os
import re
import tempfile

import numpy as np
import torch

SAMPLE_RATE = 24000
F0_RANGES = {"Male": (65.0, 160.0), "Female": (175.0, 310.0)}
# Якоря из voices/*.pt: oleg мужской и zina женский. eugene и aidar как якоря
# плохо отделяются от встроенных голосов или теряют разборчивость.
DEFAULT_ANCHORS = {
    "Male": ("oleg",),
    "Female": ("zina",),
}
# oleg сам по себе говорит медленно; с темпом aidar разборчивость остаётся,
# а речь заметно быстрее. Темп eugene, наоборот, ломает разборчивость.
ANCHOR_REST = {"oleg": "aidar"}
# Темп/интонацию случайного кандидата берём у стандартного голоса.
REST_SPEAKER = {"Male": "eugene", "Female": "xenia"}
PROBE_TEXTS = (
    "Капитан, доложите обстановку на мостике. Внимание, обнаружена утечка плазмы в инженерном отсеке.",
    "Добро пожаловать на станцию. Соблюдайте технику безопасности и не покидайте отсек без разрешения.",
)


def load_model(model_path="model.pt"):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Нет {model_path}. Запустите сервис один раз или скачайте v3_1_ru.pt."
        )
    model = torch.package.PackageImporter(model_path).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    return model


def builtin_embeddings(model):
    """Встроенные голоса Silero в том же формате 2x128, что и .pt."""
    tm = model.model.tts_model
    mel = tm.tacotron.speaker_embedding.weight.detach().cpu().clone()
    dur = tm.dur_predictor.dur_pred.speaker_embedding.weight.detach().cpu().clone()
    pit = tm.pitch_predictor.pitch_pred.speaker_embedding.weight.detach().cpu().clone()
    out = {}
    for name, idx in model.speaker_to_id.items():
        if name == "random":
            continue
        out[name] = torch.stack([mel[idx], torch.cat([dur[idx], pit[idx]])])
    return out


def load_anchors(model, voices_dir, sex, names=None):
    """Якоря для возмущения: .pt из voices/ или встроенные голоса."""
    builtin = builtin_embeddings(model)
    anchors = []
    for name in (names or DEFAULT_ANCHORS.get(sex, ())):
        if name in builtin:
            anchors.append((name, builtin[name]))
            continue
        path = os.path.join(voices_dir, f"{name}.pt")
        if not os.path.isfile(path):
            continue
        try:
            emb = torch.load(path, map_location="cpu")
        except Exception:
            continue
        if isinstance(emb, torch.Tensor) and tuple(emb.shape) == (2, 128):
            anchors.append((name, emb.float()))
    if not anchors:
        # Если .pt-якорей нет, берём встроенные голоса того же пола.
        fallback = {"Male": ("aidar",), "Female": ("baya", "kseniya", "xenia")}
        for name in fallback.get(sex, ()):
            if name in builtin:
                anchors.append((name, builtin[name]))
    for i, (name, emb) in enumerate(anchors):
        alt = ANCHOR_REST.get(name)
        if alt and alt in builtin:
            anchors[i] = (name, torch.stack([emb[0], builtin[alt][1]]))
    return anchors


def rest_row(model, sex):
    builtin = builtin_embeddings(model)
    name = REST_SPEAKER.get(sex)
    if name in builtin:
        return builtin[name][1]
    return next(iter(builtin.values()))[1]


def make_embedding(anchors, rest, rng, strategy="mixed", sigma=(0.7, 1.15)):
    """Собрать кандидата: mel якоря или случайный, темп/интонация от якоря.

    Для якоря берём его же вторую строку: темп и интонация якоря согласованы
    с его тембром, чужая строка заметно портит разборчивость.
    """
    if strategy == "random" or not anchors or (strategy == "mixed" and rng.random() < 0.25):
        mel = torch.from_numpy(rng.standard_normal(128).astype(np.float32))
        return torch.stack([mel, rest.clone()]), "random"
    name, anchor = anchors[int(rng.integers(len(anchors)))]
    scale = float(rng.uniform(sigma[0], max(sigma[0], sigma[1])))
    mel = anchor[0] + torch.from_numpy(rng.standard_normal(128).astype(np.float32)) * scale
    return torch.stack([mel, anchor[1].clone()]), f"{name}:{scale:.2f}"


def _to_mono_float(audio):
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 0:
        return audio.reshape(1)
    if audio.ndim == 1:
        return np.ascontiguousarray(audio)
    if audio.shape[0] <= 8 and audio.shape[0] < audio.shape[-1]:
        audio = audio.mean(axis=0)
    else:
        audio = audio.mean(axis=-1)
    return np.ascontiguousarray(audio.reshape(-1))


def synthesize_embedding(model, embedding, text, tmp_path=None):
    """Синтез реплики конкретным эмбеддингом (через файл, как в рантайме)."""
    if tmp_path is None:
        fd, tmp_path = tempfile.mkstemp(suffix=".pt", prefix="voicegen_")
        os.close(fd)
        cleanup = True
    else:
        cleanup = False
    torch.save(embedding.detach().cpu().float(), tmp_path)
    try:
        import io
        import contextlib

        with contextlib.redirect_stdout(io.StringIO()):
            audio = model.apply_tts(
                text=text,
                speaker="random",
                voice_path=tmp_path,
                sample_rate=SAMPLE_RATE,
                put_accent=True,
                put_yo=False,
            )
    finally:
        if cleanup:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return _to_mono_float(audio)


def estimate_f0(audio, sr=SAMPLE_RATE, fmin=60.0, fmax=360.0):
    """Медианная высота тона по автокорреляции (numpy, без librosa)."""
    x = _to_mono_float(audio)
    if x.size < int(0.15 * sr):
        return 0.0
    x = x - float(x.mean())
    win = int(0.04 * sr)
    hop = int(0.01 * sr)
    if x.size < win:
        return 0.0
    nfft = 1 << int(2 * win - 1).bit_length()
    min_lag = max(1, int(sr / fmax))
    max_lag = min(int(sr / fmin), win - 1)
    if max_lag <= min_lag:
        return 0.0
    values = []
    for start in range(0, x.size - win + 1, hop):
        frame = x[start : start + win]
        if float(np.sqrt(np.mean(frame * frame))) < 0.01:
            continue
        spec = np.fft.rfft(frame, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:win]
        if ac[0] <= 0:
            continue
        seg = ac[min_lag : max_lag + 1]
        k = int(np.argmax(seg))
        if seg[k] / ac[0] < 0.3:
            continue
        values.append(sr / float(min_lag + k))
    return float(np.median(values)) if values else 0.0


def normalize_text(text):
    text = str(text).lower().replace("ё", "е")
    return re.sub(r"[^а-яa-z0-9 ]+", " ", text).split()


def word_error_rate(ref_text, hyp_text):
    ref = ref_text if isinstance(ref_text, list) else normalize_text(ref_text)
    hyp = hyp_text if isinstance(hyp_text, list) else normalize_text(hyp_text)
    if not ref:
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / float(len(ref))


def _resample(audio, sr_from, sr_to):
    audio = _to_mono_float(audio)
    if sr_from == sr_to or audio.size < 2:
        return audio
    try:
        import librosa

        return librosa.resample(audio, orig_sr=sr_from, target_sr=sr_to).astype(np.float32)
    except Exception:
        n = max(1, int(round(audio.size * sr_to / float(sr_from))))
        return np.interp(np.linspace(0, audio.size - 1, n), np.arange(audio.size), audio).astype(np.float32)


def cosine(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))


class AsrScorer:
    """Разборчивость через faster-whisper (русский, int8, CPU)."""

    def __init__(self, model_name=None, threads=None):
        from faster_whisper import WhisperModel

        self.model_name = model_name or os.environ.get("WHISPER_MODEL", "small")
        self.model = WhisperModel(
            self.model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads or max(1, min(8, os.cpu_count() or 4)),
        )

    def score(self, audio, ref_text):
        y = _resample(audio, SAMPLE_RATE, 16000)
        segments, _ = self.model.transcribe(y, language="ru", beam_size=1)
        hyp = " ".join(s.text.strip() for s in segments).strip()
        return word_error_rate(ref_text, hyp), hyp


class SpeakerScorer:
    """Похожесть голосов через ECAPA (speechbrain), чтобы новые не дублировали старые."""

    def __init__(self, model_dir=None):
        from speechbrain.inference.speaker import EncoderClassifier

        savedir = model_dir or os.environ.get(
            "SPK_MODEL_DIR", os.path.join(os.getcwd(), "models", "spkrec-ecapa")
        )
        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=savedir,
            run_opts={"device": "cpu"},
        )

    def embed(self, audio):
        y = _resample(audio, SAMPLE_RATE, 16000)
        with torch.no_grad():
            emb = self.encoder.encode_batch(torch.from_numpy(y).unsqueeze(0)).squeeze().cpu().numpy()
        emb = np.asarray(emb, dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-9)


def evaluate_embedding(
    model,
    embedding,
    sex,
    probes=PROBE_TEXTS,
    *,
    asr=None,
    speaker_scorer=None,
    existing_embs=(),
    wer_max=0.16,
    max_sim=0.78,
    min_consistency=0.55,
    tmp_path=None,
):
    """Проверить кандидата. Возвращает dict с ok, причиной отказа и метриками."""
    audio1 = synthesize_embedding(model, embedding, probes[0], tmp_path=tmp_path)
    peak = float(np.max(np.abs(audio1))) if audio1.size else 0.0
    f0 = estimate_f0(audio1)
    result = {"f0": round(f0, 1), "peak": round(peak, 3)}
    lo, hi = F0_RANGES.get(sex, (60.0, 320.0))
    if not (lo <= f0 <= hi):
        return {"ok": False, "reason": "f0", **result, "audio": audio1}
    if audio1.size < int(0.2 * SAMPLE_RATE) or peak < 0.05 or peak > 1.05 or not np.isfinite(peak):
        return {"ok": False, "reason": "audio", **result, "audio": audio1}

    e1 = None
    if asr is not None:
        w1, hyp1 = asr.score(audio1, probes[0])
        result["wer1"] = round(w1, 3)
        result["hyp1"] = hyp1
        if w1 > wer_max:
            return {"ok": False, "reason": "asr", **result, "audio": audio1}
    if speaker_scorer is not None:
        e1 = speaker_scorer.embed(audio1)
        sim = max((cosine(e1, e) for e in existing_embs), default=0.0)
        result["max_sim"] = round(sim, 3)
        if sim > max_sim:
            return {"ok": False, "reason": "similar", **result, "audio": audio1}

    audio2 = synthesize_embedding(model, embedding, probes[1], tmp_path=tmp_path)
    f0_2 = estimate_f0(audio2)
    result["f0_2"] = round(f0_2, 1)
    if not (lo <= f0_2 <= hi):
        return {"ok": False, "reason": "f0_2", **result, "audio": audio1}
    if asr is not None:
        w2, hyp2 = asr.score(audio2, probes[1])
        result["wer2"] = round(w2, 3)
        result["hyp2"] = hyp2
        if w2 > wer_max:
            return {"ok": False, "reason": "asr2", **result, "audio": audio1}
    if speaker_scorer is not None:
        e2 = speaker_scorer.embed(audio2)
        consistency = cosine(e1, e2)
        result["consistency"] = round(consistency, 3)
        if consistency < min_consistency:
            return {"ok": False, "reason": "consistency", **result, "audio": audio1}
        result["embedding"] = e1
    result.update({"ok": True, "audio": audio1})
    return result


def atomic_save_embedding(embedding, path):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".voice_", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        torch.save(embedding.detach().cpu().float(), tmp)
        os.replace(tmp, path)
        os.chmod(path, 0o644)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def existing_voice_embeddings(model, voices_dir, speaker_scorer, tmp_path, exclude=()):
    """ECAPA-эмбеддинги уже звучащих голосов (встроенные + custom .pt)."""
    from src.VoiceRegistry import get_voice_config, load_config

    config = load_config()
    embs = []
    builtin = builtin_embeddings(model)
    for name, emb in builtin.items():
        audio = synthesize_embedding(model, emb, PROBE_TEXTS[0], tmp_path=tmp_path)
        embs.append(speaker_scorer.embed(audio))
    for path in sorted(glob.glob(os.path.join(voices_dir, "*.pt"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name in exclude:
            continue
        # oleg/zina в config.yml помечены builtin и сейчас не звучат, это только якоря.
        entry = get_voice_config(name, config) or {}
        if entry.get("source", "builtin") != "custom":
            continue
        if entry.get("engine", "silero") != "silero":
            continue
        try:
            emb = torch.load(path, map_location="cpu")
        except Exception:
            continue
        if isinstance(emb, torch.Tensor) and tuple(emb.shape) == (2, 128):
            audio = synthesize_embedding(model, emb.float(), PROBE_TEXTS[0], tmp_path=tmp_path)
            embs.append(speaker_scorer.embed(audio))
    return embs


def generate_voices(
    model,
    targets,
    *,
    voices_dir="voices",
    out_dir=None,
    preview_dir=None,
    strategy="mixed",
    sigma=(0.7, 1.15),
    attempts=16,
    seed=0,
    anchor_names=None,
    asr=None,
    speaker_scorer=None,
    wer_max=0.16,
    max_sim=0.78,
    min_consistency=0.55,
    log=print,
):
    """Сгенерировать голоса для targets=[{id, sex, name}].

    Голос сохраняется в out_dir/<id>.pt; если задан preview_dir, туда пишется
    WAV с пробной фразой и manifest.json.
    """
    import json
    import shutil

    out_dir = out_dir or voices_dir
    os.makedirs(out_dir, exist_ok=True)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    rest_by_sex = {}
    anchors_by_sex = {}
    for sex in {t.get("sex", "Unsexed") for t in targets}:
        rest_by_sex[sex] = rest_row(model, sex if sex in REST_SPEAKER else "Male")
        anchors_by_sex[sex] = load_anchors(model, voices_dir, sex, anchor_names)

    tmp_fd, tmp_path = tempfile.mkstemp(prefix="voicegen_", suffix=".pt")
    os.close(tmp_fd)
    results = []
    try:
        existing = []
        if speaker_scorer is not None:
            existing = existing_voice_embeddings(
                model, voices_dir, speaker_scorer, tmp_path, exclude={t["id"] for t in targets}
            )
        selected_embs = list(existing)
        for target in targets:
            vid = target["id"]
            sex = target.get("sex") or "Unsexed"
            anchors = anchors_by_sex.get(sex, [])
            rest = rest_by_sex[sex] if sex in rest_by_sex else rest_row(model, "Male")
            bonus = 0.0
            accepted = None
            tried = 0
            for _ in range(attempts):
                tried += 1
                lo = sigma[0] + bonus
                hi = min(2.0, sigma[1] + bonus)
                emb, anchor_info = make_embedding(anchors, rest, rng, strategy=strategy, sigma=(lo, hi))
                res = evaluate_embedding(
                    model,
                    emb,
                    sex,
                    asr=asr,
                    speaker_scorer=speaker_scorer,
                    existing_embs=selected_embs,
                    wer_max=wer_max,
                    max_sim=max_sim,
                    min_consistency=min_consistency,
                    tmp_path=tmp_path,
                )
                res.update({"id": vid, "sex": sex, "anchor": anchor_info, "attempt": tried})
                if res["ok"]:
                    accepted = res
                    break
                if res["reason"] == "similar":
                    bonus = min(1.2, bonus + 0.12)
                log(
                    f"  {vid}: попытка {tried}/{attempts} отклонена "
                    f"({res['reason']}, anchor={anchor_info}, f0={res.get('f0')}, "
                    f"wer={res.get('wer1')}, sim={res.get('max_sim')})"
                )
            if accepted is None:
                log(f"  {vid}: не найден подходящий кандидат за {attempts} попыток")
                results.append({"id": vid, "ok": False})
                continue
            path = os.path.join(out_dir, f"{vid}.pt")
            atomic_save_embedding(emb, path)
            if preview_dir:
                try:
                    import soundfile as sf

                    sf.write(os.path.join(preview_dir, f"{vid}.wav"), accepted["audio"], SAMPLE_RATE)
                except Exception as exc:
                    log(f"  {vid}: не удалось сохранить превью: {exc}")
            if "embedding" in accepted:
                selected_embs.append(accepted["embedding"])
            accepted.pop("audio", None)
            accepted.pop("embedding", None)
            accepted.update({"path": path, "name": target.get("name", vid), "attempt": tried})
            results.append(accepted)
            log(
                f"  {vid}: готов ({accepted['anchor']}, f0={accepted['f0']} Гц, "
                f"wer={accepted.get('wer1')}/{accepted.get('wer2')}, "
                f"sim={accepted.get('max_sim')}, cons={accepted.get('consistency')})"
            )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if preview_dir:
        with open(os.path.join(preview_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    return results


def missing_custom_targets(voices_dir="voices"):
    """Настроенные custom Silero-голоса, для которых ещё нет .pt."""
    from src.VoiceRegistry import get_voice_model_path, load_config

    config = load_config()
    targets = []
    for vid, entry in (config.get("voices") or {}).items():
        if entry.get("source", "builtin") != "custom":
            continue
        if entry.get("engine", "silero") != "silero":
            continue
        if os.path.isfile(get_voice_model_path(vid, voices_dir)):
            continue
        targets.append({"id": vid, "sex": entry.get("sex", "Unsexed"), "name": entry.get("name", vid)})
    return targets
