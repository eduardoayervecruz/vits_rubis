"""Resample a directory of wavs to a target sample rate.

Usage:
    python resample.py --src raw/ --dst wavs/ --sr 22050

The destination mirror has the same relative layout as src. Files already
present in dst are skipped, so the script is safe to re-run.
"""

import argparse
import os
import sys

import librosa
import soundfile as sf


def iter_wavs(root):
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name.lower().endswith(".wav"):
                yield os.path.join(dirpath, name)


def main():
    p = argparse.ArgumentParser(description="Resample wavs to a target sample rate.")
    p.add_argument("--src", required=True, help="source directory of .wav files")
    p.add_argument("--dst", required=True, help="destination directory (created if missing)")
    p.add_argument("--sr", type=int, default=22050, help="target sample rate (default 22050)")
    p.add_argument("--mono", action="store_true", help="downmix to mono")
    p.add_argument("--overwrite", action="store_true", help="overwrite existing files in dst")
    args = p.parse_args()

    if not os.path.isdir(args.src):
        sys.exit(f"src not found: {args.src}")
    os.makedirs(args.dst, exist_ok=True)

    src_root = os.path.abspath(args.src)
    n_done = n_skip = 0
    for src_path in iter_wavs(src_root):
        rel = os.path.relpath(src_path, src_root)
        dst_path = os.path.join(args.dst, rel)
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
        if os.path.exists(dst_path) and not args.overwrite:
            n_skip += 1
            continue
        audio, _ = librosa.load(src_path, sr=args.sr, mono=args.mono)
        sf.write(dst_path, audio, args.sr)
        n_done += 1
        if n_done % 50 == 0:
            print(f"  resampled {n_done}", flush=True)

    print(f"done: {n_done} written, {n_skip} skipped (use --overwrite to replace)")


if __name__ == "__main__":
    main()
