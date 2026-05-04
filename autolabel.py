"""Auto-transcribe a directory of wavs with OpenAI Whisper and emit a VITS
filelist.

Output format matches upstream VITS preprocess.py (single-pipe separator):

    audio_path|text                       # single-speaker
    audio_path|speaker_id|text            # multi-speaker (when --speaker-id is given)

The script is idempotent: if --out already exists, lines whose audio path is
already listed are skipped, so partial runs can be resumed.

Usage:
    python autolabel.py --wav-dir wavs/ --out filelists/train.txt --language ko
    python autolabel.py --wav-dir wavs/ --out filelists/train.txt --language ko --speaker-id 0
"""

import argparse
import os
import sys


def iter_wavs(root):
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            if name.lower().endswith(".wav"):
                yield os.path.join(dirpath, name)


def load_existing_paths(path):
    """Return the set of audio paths already listed in `path` (empty if the
    file does not exist). Audio path is the first '|'-separated field."""
    if not os.path.exists(path):
        return set()
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            seen.add(line.split("|", 1)[0])
    return seen


def main():
    p = argparse.ArgumentParser(description="Auto-transcribe wavs with Whisper.")
    p.add_argument("--wav-dir", required=True, help="directory of .wav files (recursively)")
    p.add_argument("--out", required=True, help="path to output filelist (appended to)")
    p.add_argument("--language", default="ko", help="Whisper language code (default: ko)")
    p.add_argument("--model", default="base", help="Whisper model size (default: base)")
    p.add_argument("--speaker-id", type=int, default=None,
                   help="if given, emit multi-speaker format with this id")
    p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    args = p.parse_args()

    if not os.path.isdir(args.wav_dir):
        sys.exit(f"wav-dir not found: {args.wav_dir}")

    try:
        import whisper
    except ImportError:
        sys.exit("openai-whisper is not installed. `pip install openai-whisper`")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seen = load_existing_paths(args.out)
    if seen:
        print(f"resuming: {len(seen)} entries already in {args.out}")

    print(f"loading whisper model '{args.model}'...", flush=True)
    model = whisper.load_model(args.model, device=args.device)

    n_done = n_skip = 0
    with open(args.out, "a", encoding="utf-8") as f:
        for wav in iter_wavs(args.wav_dir):
            if wav in seen:
                n_skip += 1
                continue
            try:
                result = model.transcribe(wav, language=args.language, fp16=False)
                text = (result.get("text") or "").strip()
            except Exception as e:
                print(f"  ! {wav}: {e}", flush=True)
                continue
            if not text:
                continue
            if args.speaker_id is None:
                line = f"{wav}|{text}"
            else:
                line = f"{wav}|{args.speaker_id}|{text}"
            f.write(line + "\n")
            f.flush()
            n_done += 1
            if n_done % 25 == 0:
                print(f"  transcribed {n_done}", flush=True)

    print(f"done: {n_done} written, {n_skip} skipped (already present)")


if __name__ == "__main__":
    main()
