"""Smoke test the data pipeline without needing CUDA.

Runs the same TextAudioLoader + TextAudioCollate that train.py uses, on the
cleaned KSS filelist. Validates: symbol coverage, korean cleaner output,
audio load, spectrogram, and collation. If this prints batch shapes without
an exception, the data side is fine and you can move training to a GPU box.

Usage:
    python test_pipeline.py -c configs/korean_base.json
"""

import argparse
import torch
from torch.utils.data import DataLoader

import utils
from data_utils import TextAudioLoader, TextAudioCollate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", required=True)
    p.add_argument("-n", "--num-batches", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()

    hps = utils.get_hparams_from_file(args.config)

    print(f"loading val filelist: {hps.data.validation_files}")
    ds = TextAudioLoader(hps.data.validation_files, hps.data)
    print(f"  {len(ds)} usable items after _filter()")

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=TextAudioCollate(),
    )

    for i, batch in enumerate(loader):
        x, x_lengths, spec, spec_lengths, wav, wav_lengths = batch
        print(
            f"batch {i}: text={tuple(x.shape)} (lens {x_lengths.tolist()}), "
            f"spec={tuple(spec.shape)} (lens {spec_lengths.tolist()}), "
            f"wav={tuple(wav.shape)}"
        )
        if i + 1 >= args.num_batches:
            break

    print("pipeline OK")


if __name__ == "__main__":
    main()
