from pathlib import Path
import csv

import numpy as np

from team_audio import clip_list, get_clip
from m3_features import features


TEAM = 22
FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
MFCC = 0

SOURCE = Path(
    "mission4_runs/clean_com9_corrected_raw.npz"
)

DATASET = Path("team_22_features.npz")

OUT = Path("mission5_runs/task1")


def main():

    OUT.mkdir(parents=True, exist_ok=False)

    # Generate original float32 audio.
    clips = list(clip_list(TEAM))

    audio = np.concatenate([
        get_clip(
            TEAM,
            clip_id,
            fs=FS,
            antialias=True,
        )
        for clip_id, label in clips
    ])

    assert audio.shape == (2304000,)
    assert audio.dtype == np.float32
    assert np.all(np.isfinite(audio))

    print("Original audio shape:", audio.shape)
    print("Original audio dtype:", audio.dtype)

    # Compute laptop features without quantisation.
    laptop = np.asarray(
        features(
            audio,
            fs=FS,
            win=WIN,
            hop=HOP,
            nfft=NFFT,
            mels=MELS,
            mfcc=MFCC,
        )
    )

    assert laptop.shape == (7199, 40)
    assert np.all(np.isfinite(laptop))

    print("Laptop feature shape:", laptop.shape)

    # Load board features.
    with np.load(SOURCE, allow_pickle=False) as data:

        board = data["features"].copy()
        starts = data["first_sample"].copy()

    assert board.shape == (7199, 40)
    assert np.all(np.isfinite(board))

    assert np.array_equal(
        starts,
        np.arange(7199) * HOP,
    )

    # Align using original sample positions.
    assert np.all(starts % HOP == 0)

    laptop = laptop[starts // HOP]

    diff = np.abs(
        board.astype(np.float64)
        - laptop.astype(np.float64)
    )

    assert np.all(np.isfinite(diff))

    print("\n--- Overall Difference ---")
    print("Paired frames:", len(diff))
    print("Compared values:", diff.size)
    print("Mean difference (dB):", diff.mean())
    print("Worst difference (dB):", diff.max())

    # Load verified labels.
    with np.load(DATASET, allow_pickle=False) as data:

        labelled_starts = data["first_sample"].copy()
        labels = data["label"].copy()
        clip_ids = data["clip_id"].copy()
        labelled_features = data["features"].copy()

    labelled_rows = labelled_starts // HOP

    assert len(labelled_rows) == 7056

    assert np.array_equal(
        starts[labelled_rows],
        labelled_starts,
    )

    assert np.array_equal(
        board[labelled_rows],
        labelled_features,
    )

    labelled_diff = diff[labelled_rows]

    # Per-band statistics.
    print("\n--- Per-Band Difference ---")

    with (OUT / "per_band.csv").open(
        "x", newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "band",
            "mean_abs_db",
            "max_abs_db",
        ])

        for band in range(MELS):

            mean = diff[:, band].mean()
            worst = diff[:, band].max()

            writer.writerow([band, mean, worst])

            print(
                f"Band {band:02d}: "
                f"mean={mean:.6f}, "
                f"max={worst:.6f} dB"
            )

    # Per-class statistics.
    print("\n--- Per-Class Difference ---")

    with (OUT / "per_class.csv").open(
        "x", newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "class",
            "frames",
            "mean_abs_db",
            "max_abs_db",
        ])

        for label in np.unique(labels):

            mask = labels == label
            values = labelled_diff[mask]

            assert len(values) == 1176

            writer.writerow([
                label,
                len(values),
                values.mean(),
                values.max(),
            ])

            print(
                f"{label}: "
                f"frames={len(values)}, "
                f"mean={values.mean():.6f}, "
                f"max={values.max():.6f} dB"
            )

    # Identify the worst difference.
    row, band = np.unravel_index(
        np.argmax(diff),
        diff.shape,
    )

    start = int(starts[row])

    print("\n--- Worst Difference Location ---")
    print("Frame:", row)
    print("Original sample:", start)
    print("Time (seconds):", start / FS)
    print("Mel band:", band)
    print("Laptop value:", laptop[row, band])
    print("Board value:", board[row, band])
    print("Difference (dB):", diff[row, band])

    matches = np.flatnonzero(
        labelled_starts == start
    )

    if len(matches) == 1:

        index = matches[0]

        print("Clip ID:", clip_ids[index])
        print("Class:", labels[index])

    else:

        print("Boundary-straddling frame")

    # Preserve results for subsequent comparisons.
    np.savez_compressed(
        OUT / "original_comparison.npz",
        laptop=laptop,
        board=board,
        abs_diff=diff,
        first_sample=starts,
        labelled_starts=labelled_starts,
        labels=labels,
        clip_ids=clip_ids,
        source=str(SOURCE),
        fs=FS,
        win=WIN,
        hop=HOP,
        nfft=NFFT,
        mels=MELS,
        mfcc=MFCC,
        antialias=True,
    )

    print("\nResults saved:", OUT)
    print("COMPARISON COMPLETED")


if __name__ == "__main__":
    main()