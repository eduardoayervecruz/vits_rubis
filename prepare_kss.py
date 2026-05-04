"""Download Bingsu/KSS_Dataset from HuggingFace and emit VITS filelists.

KSS already ships with transcripts, so this replaces both `resample.py` and
`autolabel.py` for testing the pipeline end-to-end.

Outputs:
    <out-dir>/wavs/<id>.wav                               (resampled, mono)
    filelists/korean_audio_text_train_filelist.txt
    filelists/korean_audio_text_val_filelist.txt
    filelists/korean_audio_text_test_filelist.txt

Each line is `<wav_path>|<text>` (single-speaker), which is what
`preprocess.py --text_cleaners korean_cleaners` expects.

Usage (small smoke test, ~200 clips):
    pip install datasets soundfile librosa
    python prepare_kss.py --out-dir kss_data --limit 200
    python preprocess.py \
        --text_cleaners korean_cleaners \
        --filelists \
            filelists/korean_audio_text_train_filelist.txt \
            filelists/korean_audio_text_val_filelist.txt \
            filelists/korean_audio_text_test_filelist.txt
"""

import argparse
import os
import random
import sys


_TEXT_COLUMN_CANDIDATES = ("original_script", "expanded_script", "text", "transcription", "sentence")


def pick_text_column(features):
    for name in _TEXT_COLUMN_CANDIDATES:
        if name in features:
            return name
    raise SystemExit(
        f"None of {_TEXT_COLUMN_CANDIDATES} found in dataset columns: {list(features)}"
    )


def main():
    p = argparse.ArgumentParser(description="Prepare KSS dataset for VITS.")
    p.add_argument("--out-dir", default="kss_data",
                   help="where wavs are written (default kss_data/wavs/)")
    p.add_argument("--filelists-dir", default="filelists",
                   help="where to write the train/val/test filelists")
    p.add_argument("--sr", type=int, default=22050,
                   help="target sample rate (must match config sampling_rate)")
    p.add_argument("--limit", type=int, default=None,
                   help="cap number of clips (handy for a smoke test)")
    p.add_argument("--val-size", type=int, default=50,
                   help="number of clips for validation split")
    p.add_argument("--test-size", type=int, default=50,
                   help="number of clips for test split")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--split", default="train",
                   help="HF split to download (KSS only ships 'train')")
    args = p.parse_args()

    try:
        from datasets import load_dataset, Audio
    except ImportError:
        sys.exit("`pip install datasets` first (and `soundfile`).")

    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(args.filelists_dir, exist_ok=True)

    print(f"loading Bingsu/KSS_Dataset ({args.split}) ...", flush=True)
    ds = load_dataset("Bingsu/KSS_Dataset", split=args.split)
    ds = ds.cast_column("audio", Audio(sampling_rate=args.sr, mono=True))

    text_col = pick_text_column(ds.features)
    print(f"using text column: {text_col}", flush=True)

    indices = list(range(len(ds)))
    if args.limit is not None:
        indices = indices[: args.limit]

    rng = random.Random(args.seed)
    rng.shuffle(indices)

    n = len(indices)
    n_val = min(args.val_size, max(1, n // 20))
    n_test = min(args.test_size, max(1, n // 20))
    if n_val + n_test >= n:
        sys.exit(f"not enough clips ({n}) for val={n_val} + test={n_test}")

    val_idx = set(indices[:n_val])
    test_idx = set(indices[n_val : n_val + n_test])
    # everything else is train

    import soundfile as sf

    train_lines, val_lines, test_lines = [], [], []
    for written, i in enumerate(indices):
        row = ds[i]
        audio = row["audio"]
        text = (row[text_col] or "").strip()
        if not text:
            continue

        wav_name = f"kss_{i:06d}.wav"
        wav_path = os.path.join(wav_dir, wav_name)
        if not os.path.exists(wav_path):
            sf.write(wav_path, audio["array"], audio["sampling_rate"])

        line = f"{wav_path}|{text}"
        if i in val_idx:
            val_lines.append(line)
        elif i in test_idx:
            test_lines.append(line)
        else:
            train_lines.append(line)

        if (written + 1) % 100 == 0:
            print(f"  prepared {written + 1}/{n}", flush=True)

    def _write(name, lines):
        path = os.path.join(args.filelists_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"  wrote {len(lines):>5} -> {path}")

    _write("korean_audio_text_train_filelist.txt", train_lines)
    _write("korean_audio_text_val_filelist.txt", val_lines)
    _write("korean_audio_text_test_filelist.txt", test_lines)
    print("done.")


if __name__ == "__main__":
    main()
