from pathlib import Path
from collections import Counter

import numpy as np
from team_audio import clip_list


TEAM = 22

ROOT = Path("mission5_runs/task3/B")

COMPARISON = ROOT / "comparison.npz"
RAW = ROOT / "raw.npz"

OUTPUT = Path("team_22_features_setting_b.npz")
BASELINE = Path("team_22_features.npz")

FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
BITS = 8
SCALE = 0.65

EXPECTED_CRC = 0x56785543


def main():

    # Protect existing datasets.

    assert BASELINE.exists(), "Baseline dataset missing"

    if OUTPUT.exists():
        raise FileExistsError(
            f"Dataset already exists: {OUTPUT}"
        )

    print("--- Setting B Dataset Export ---")

    with np.load(
        COMPARISON, allow_pickle=False
    ) as data:

        board = data["B"]

        starts = data["first_sample"]

        labelled_starts = data["labelled_starts"]

        labels = data["labels"].astype(str)

        clip_ids = data["clip_ids"].astype(str)

        fs = int(data["fs"].item())
        win = int(data["win"].item())
        hop = int(data["hop"].item())
        nfft = int(data["nfft"].item())
        mels = int(data["mels"].item())
        mfcc = int(data["mfcc"].item())
        bits = int(data["bits"].item())
        scale = float(data["scale"].item())
        antialias = bool(data["antialias"].item())

        crc_value = data["payload_crc"].item()

    # Handle integer or hexadecimal CRC metadata.

    if isinstance(crc_value, (str, bytes)):

        if isinstance(crc_value, bytes):
            crc_value = crc_value.decode("ascii")

        crc = int(crc_value, 16)

    else:

        crc = int(crc_value)

    # Verify acquisition parameters.

    assert fs == FS
    assert win == WIN
    assert hop == HOP
    assert nfft == NFFT
    assert mels == MELS
    assert mfcc == 0
    assert bits == BITS
    assert np.isclose(scale, SCALE)
    assert antialias
    assert crc == EXPECTED_CRC

    print("\nAcquisition parameters:")

    print("Sample rate:", fs)
    print("Bits:", bits)
    print("Scale:", scale)
    print("Antialias:", antialias)
    print("Window:", win)
    print("Hop:", hop)
    print("FFT:", nfft)
    print("Mel bands:", mels)
    print("MFCC:", mfcc)
    print(f"Source payload CRC32: {crc:08x}")

    print("Metadata verification: PASS")

    # Verify against actual raw board capture.

    with np.load(
        RAW, allow_pickle=False
    ) as raw:

        raw_features = raw["features"]
        raw_starts = raw["first_sample"]
        frame_numbers = raw["frame_numbers"]

    assert board.shape == (7199, 40)
    assert raw_features.shape == board.shape

    assert raw_features.dtype == np.float32

    assert np.isfinite(board).all()
    assert np.isfinite(raw_features).all()

    assert np.array_equal(
        board,
        raw_features
    )

    assert np.array_equal(
        starts,
        raw_starts
    )

    assert np.array_equal(
        frame_numbers,
        np.arange(7199)
    )

    expected_starts = np.arange(
        0,
        144 * FS - WIN + 1,
        HOP,
        dtype=np.int64
    )

    assert np.array_equal(
        starts,
        expected_starts
    )

    print("\nRaw board feature shape:", board.shape)
    print("Raw board equality: PASS")
    print("Original sample grid: PASS")

    # Remove boundary-straddling windows.

    first_clip = starts // FS

    last_clip = (
        starts + WIN - 1
    ) // FS

    keep = first_clip == last_clip

    excluded = int((~keep).sum())

    assert excluded == 143
    assert keep.sum() == 7056

    selected_starts = starts[keep]

    assert np.array_equal(
        selected_starts,
        labelled_starts
    )

    # Cross-check labels against Team 22 clip list.

    clips = list(clip_list(TEAM))

    assert len(clips) == 144

    source_ids = np.array([
        str(cid)
        for cid, _ in clips
    ])

    source_labels = np.array([
        str(label)
        for _, label in clips
    ])

    expected_ids = source_ids[
        first_clip[keep]
    ]

    expected_labels = source_labels[
        first_clip[keep]
    ]

    assert np.array_equal(
        clip_ids,
        expected_ids
    )

    assert np.array_equal(
        labels,
        expected_labels
    )

    # Export actual board features as float32.

    features = board[keep].astype(
        np.float32
    )

    assert features.shape == (7056, 40)

    assert np.array_equal(
        features,
        raw_features[keep]
    )

    assert labels.shape == (7056,)
    assert clip_ids.shape == (7056,)
    assert selected_starts.shape == (7056,)

    assert np.isfinite(features).all()

    clip_counts = Counter(clip_ids)
    class_counts = Counter(labels)

    assert len(clip_counts) == 144

    assert set(
        clip_counts.values()
    ) == {49}

    assert len(class_counts) == 6

    assert set(
        class_counts.values()
    ) == {1176}

    print("\nBoundary windows excluded:", excluded)
    print("Valid feature rows:", len(features))
    print("Total clips:", len(clip_counts))
    print("Windows per clip:", 49)

    print("\nFrames per class:")

    for label, count in sorted(
        class_counts.items()
    ):

        print(f"{label}: {count}")

    print("Label and clip verification: PASS")

    # Exclusive creation prevents overwriting.

    with OUTPUT.open("xb") as f:

        np.savez_compressed(
            f,
            features=features,
            label=labels,
            clip_id=clip_ids,
            first_sample=selected_starts
        )

    # Reload and verify the exported dataset.

    with np.load(
        OUTPUT, allow_pickle=False
    ) as saved:

        assert set(saved.files) == {
            "features",
            "label",
            "clip_id",
            "first_sample"
        }

        assert saved["features"].shape == (
            7056, 40
        )

        assert saved["features"].dtype == (
            np.float32
        )

        assert np.array_equal(
            saved["features"],
            raw_features[keep]
        )

        assert np.array_equal(
            saved["label"],
            expected_labels
        )

        assert np.array_equal(
            saved["clip_id"],
            expected_ids
        )

        assert np.array_equal(
            saved["first_sample"],
            labelled_starts
        )

        assert np.isfinite(
            saved["features"]
        ).all()

        assert set(
            Counter(saved["clip_id"]).values()
        ) == {49}

        assert set(
            Counter(saved["label"]).values()
        ) == {1176}

    print("\n--- Final Dataset ---")

    print("Output:", OUTPUT)
    print("Feature shape:", features.shape)
    print("Feature dtype:", features.dtype)
    print("Label shape:", labels.shape)
    print("Clip ID shape:", clip_ids.shape)
    print("Sample positions:", selected_starts.shape)

    print(
        "Dataset size (bytes):",
        OUTPUT.stat().st_size
    )

    print(
        "Dataset size (MiB):",
        OUTPUT.stat().st_size / (1024 ** 2)
    )

    print("Baseline dataset retained:", BASELINE)
    print("Reload verification: PASS")
    print("Exact board feature equality: PASS")
    print("OVERALL RESULT: PASS")


if __name__ == "__main__":

    main()