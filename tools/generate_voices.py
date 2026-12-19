#!/usr/bin/env python3
"""
Быстрая генерация новых голосов Silero на CPU.

Примеры:
  python tools/generate_voices.py --fill-missing
  python tools/generate_voices.py --ids viktor,roman --sex Male --register
  python tools/generate_voices.py --count 10 --sex Female --prefix voice --register
  python tools/generate_voices.py --fill-missing --no-asr --no-ecapa   # очень быстро, без проверок
"""
from __future__ import annotations

import argparse
import io
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEX_ARGS = {"male": "Male", "female": "Female", "unsexed": "Unsexed"}


def _parse_ids(raw):
    return [x.strip().lower() for x in (raw or "").split(",") if x.strip()]


def _targets_from_config(args, config):
    from src.VoiceRegistry import get_voice_model_path

    voices = config.get("voices") or {}
    targets = []

    if args.ids:
        for vid in _parse_ids(args.ids):
            entry = voices.get(vid)
            if entry is None:
                sex = SEX_ARGS.get((args.sex or "").lower())
                if not sex:
                    raise SystemExit(f"Голос '{vid}' не настроен: укажите --sex и --register")
                if not args.register:
                    raise SystemExit(f"Голос '{vid}' не настроен: добавьте его в voices/config.yml или передайте --register")
                targets.append({"id": vid, "sex": sex, "name": args.name or vid, "new": True})
                continue
            if entry.get("engine", "silero") != "silero":
                raise SystemExit(f"Голос '{vid}' использует движок {entry.get('engine')}, генератор только для Silero")
            targets.append({"id": vid, "sex": entry.get("sex", "Unsexed"), "name": entry.get("name", vid)})
        return targets

    if args.count:
        sex = SEX_ARGS.get((args.sex or "").lower())
        if not sex:
            raise SystemExit("Для --count нужен --sex male|female")
        if not args.register:
            raise SystemExit("Для --count нужен --register, иначе голоса не попадут в config.yml")
        prefix = (args.prefix or "voice").strip().lower()
        idx = 1
        while len(targets) < args.count:
            vid = f"{prefix}_{idx:02d}"
            idx += 1
            if vid in voices or os.path.isfile(get_voice_model_path(vid)):
                continue
            n = len(targets) + 1
            targets.append({"id": vid, "sex": sex, "name": args.name or f"Голос {n:02d}", "new": True})
        return targets

    from src.VoiceGen import missing_custom_targets

    targets = missing_custom_targets()
    if not targets:
        print("Все настроенные custom Silero-голоса уже имеют .pt; генерировать нечего.")
    return targets


def _build_scorers(args):
    from src.VoiceGen import AsrScorer, SpeakerScorer

    asr = None
    if not args.no_asr:
        try:
            asr = AsrScorer(args.asr_model)
            print(f"Проверка разборчивости: faster-whisper {asr.model_name}")
        except Exception as exc:
            print(f"faster-whisper недоступен ({exc}); проверка разборчивости пропущена")
    scorer = None
    if not args.no_ecapa:
        try:
            scorer = SpeakerScorer(args.spk_model_dir)
            print("Проверка отличия голосов: ECAPA")
        except Exception as exc:
            print(f"ECAPA недоступна ({exc}); проверка отличия пропущена")
    return asr, scorer


def main():
    parser = argparse.ArgumentParser(description="Быстрая генерация голосов Silero на CPU")
    parser.add_argument("--fill-missing", action="store_true", help="Заполнить настроенные custom Silero-голоса без .pt")
    parser.add_argument("--ids", help="Список ID через запятую")
    parser.add_argument("--count", type=int, default=0, help="Сгенерировать N новых голосов")
    parser.add_argument("--prefix", default="voice", help="Префикс ID для --count")
    parser.add_argument("--sex", choices=list(SEX_ARGS), help="Пол для новых голосов")
    parser.add_argument("--name", help="Имя нового голоса")

    parser.add_argument("--strategy", choices=["anchor", "random", "mixed"], default="mixed",
                        help="mixed: якорь + 25%% случайных (по умолчанию); anchor: только якорь; random: случайный")
    parser.add_argument("--sigma", nargs=2, type=float, default=[0.7, 1.15], metavar=("LO", "HI"),
                        help="Сила возмущения якоря")
    parser.add_argument("--attempts", type=int, default=16, help="Попыток на голос")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wer-max", type=float, default=0.16, help="Допустимый WER на пробу")
    parser.add_argument("--max-sim", type=float, default=0.78, help="Макс. похожесть на существующий голос (ECAPA)")
    parser.add_argument("--min-consistency", type=float, default=0.55, help="Мин. согласованность голоса на двух фразах")
    parser.add_argument("--no-asr", action="store_true", help="Без проверки Whisper (быстрее)")
    parser.add_argument("--no-ecapa", action="store_true", help="Без проверки ECAPA")
    parser.add_argument("--asr-model", default=os.environ.get("WHISPER_MODEL", "small"))
    parser.add_argument("--spk-model-dir", default=None)
    parser.add_argument("--preview-dir", default="previews", help="Куда писать WAV-превью ('' чтобы выключить)")
    parser.add_argument("--register", action="store_true", help="Добавить новые ID в voices/config.yml")
    parser.add_argument("--sync-game", action="store_true", help="Дописать новые голоса в tts-voices.yml и ftl")
    parser.add_argument("--model", default="model.pt")
    args = parser.parse_args()

    from src.VoiceGen import generate_voices, load_model
    from src.VoiceRegistry import add_voice_to_config, load_config

    config = load_config()
    targets = _targets_from_config(args, config)
    if not targets:
        return 0

    torch_threads = int(os.environ.get("threads", min(8, os.cpu_count() or 4)))
    import torch

    torch.set_num_threads(torch_threads)
    print(f"Генерация {len(targets)} голос(ов) на CPU, потоков torch: {torch_threads}")
    model = load_model(args.model)
    asr, scorer = _build_scorers(args)
    preview_dir = args.preview_dir.strip() if args.preview_dir else None
    if preview_dir:
        print(f"Превью: {os.path.join(ROOT, preview_dir)}/")

    results = generate_voices(
        model,
        targets,
        out_dir="voices",
        preview_dir=preview_dir,
        strategy=args.strategy,
        sigma=tuple(args.sigma),
        attempts=args.attempts,
        seed=args.seed,
        asr=asr,
        speaker_scorer=scorer,
        wer_max=args.wer_max,
        max_sim=args.max_sim,
        min_consistency=args.min_consistency,
    )

    done = [r for r in results if r.get("ok")]
    failed = [r for r in results if not r.get("ok")]
    new_ids = [t["id"] for t in targets if t.get("new")]
    if args.register and new_ids:
        by_id = {t["id"]: t for t in targets}
        for r in done:
            if r["id"] in new_ids:
                t = by_id[r["id"]]
                from src.VoiceRegistry import get_voice_config

                if get_voice_config(t["id"]) is None:
                    add_voice_to_config(
                        t["id"], t["name"], t["sex"], None,
                        "Silero custom (быстрый голос)", source="custom", engine="silero",
                    )
        if args.sync_game:
            from tools.install_fast_pack import sync_game_files

            sync_game_files([r["id"] for r in done if r["id"] in new_ids])

    print(f"\nГотово: {len(done)}, ошибок: {len(failed)}")
    for r in done:
        print(f"  + {r['id']}: f0={r['f0']} Гц, wer={r.get('wer1')}/{r.get('wer2')}, sim={r.get('max_sim')}, cons={r.get('consistency')}")
    for r in failed:
        print(f"  - {r['id']}: не получилось")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
