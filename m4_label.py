from pathlib import Path
from collections import Counter

import numpy as np

from m4_clean import FS, WIN, HOP, MELS
from team_audio import clip_list


TEAM = 22

SOURCE = Path(
    "mission4_runs/clean_com9_corrected_raw.npz"
)

OUTPUT = Path("team_22_features.npz")


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"Dataset already exists: {OUTPUT}"
        )

    print("Team:", TEAM)
    print("Source:", SOURCE)

    # Load corrected clean capture.
    with np.load(SOURCE, allow_pickle=False) as data:

        features = data["features"].copy()
        first_sample = data["first_sample"].copy()
        frame_numbers = data["frame_numbers"].copy()

    assert features.shape == (7199, MELS)
    assert np.all(np.isfinite(features))

    assert np.array_equal(
        first_sample,
        np.arange(7199) * HOP,
    )

    assert np.array_equal(
        frame_numbers,
        np.arange(7199),
    )

    print("\nSource verification: PASS")
    print("Original feature shape:", features.shape)

    # Retrieve the original clip order.
    clips = list(clip_list(TEAM))

    assert len(clips) == 144

    clip_ids = np.asarray(
        [str(clip_id) for clip_id, label in clips],
        dtype=str,
    )

    clip_labels = np.asarray(
        [str(label) for clip_id, label in clips],
        dtype=str,
    )

    assert len(np.unique(clip_ids)) == 144
    assert len(np.unique(clip_labels)) == 6

    # Determine the clip containing each window.
    first_clip = first_sample // FS

    last_clip = (
        first_sample + WIN - 1
    ) // FS

    assert np.all(first_clip >= 0)
    assert np.all(last_clip < len(clips))

    # Exclude windows crossing clip boundaries.
    keep = first_clip == last_clip

    excluded = int(np.count_nonzero(~keep))

    retained_features = features[keep]
    retained_starts = first_sample[keep]

    retained_ordinals = first_clip[keep]

    retained_ids = clip_ids[retained_ordinals]
    retained_labels = clip_labels[retained_ordinals]

    print("\n--- Labelling Results ---")

    print("Original frames:", len(features))
    print("Boundary exclusions:", excluded)
    print("Retained frames:", len(retained_features))
    print("Feature shape:", retained_features.shape)

    assert excluded == 143
    assert retained_features.shape == (7056, MELS)

    # Verify class and clip distributions.
    class_counts = Counter(retained_labels)
    clip_counts = Counter(retained_ids)

    print("\n--- Frames per Class ---")

    for label, count in sorted(class_counts.items()):
        print(f"{label}: {count}")

    assert len(class_counts) == 6

    assert all(
        count == 1176
        for count in class_counts.values()
    )

    assert len(clip_counts) == 144

    assert all(
        count == 49
        for count in clip_counts.values()
    )

    print("\nUnique clips:", len(clip_counts))
    print("Frames per clip: 49")

    # Save dataset without overwriting existing files.
    with OUTPUT.open("xb") as file:

        np.savez_compressed(
            file,
            features=retained_features,
            label=retained_labels,
            clip_id=retained_ids,
            first_sample=retained_starts,
        )

    print("\nDataset saved:", OUTPUT)

    # Reload and independently check exported arrays.
    with np.load(OUTPUT, allow_pickle=False) as data:

        assert set(data.files) == {
            "features",
            "label",
            "clip_id",
            "first_sample",
        }

        assert np.array_equal(
            data["features"],
            features[keep],
        )

        assert np.array_equal(
            data["first_sample"],
            first_sample[keep],
        )

        assert np.array_equal(
            data["label"],
            retained_labels,
        )

        assert np.array_equal(
            data["clip_id"],
            retained_ids,
        )

        assert np.all(
            np.isfinite(data["features"])
        )

        assert data["features"].shape == (7056, 40)

        assert len(data["label"]) == 7056
        assert len(data["clip_id"]) == 7056
        assert len(data["first_sample"]) == 7056

        assert Counter(data["label"]) == class_counts
        assert Counter(data["clip_id"]) == clip_counts

        starts = data["first_sample"]

        assert np.all(
            starts // FS
            == (starts + WIN - 1) // FS
        )

        ordinals = starts // FS

        assert np.array_equal(
            data["label"],
            clip_labels[ordinals],
        )

        assert np.array_equal(
            data["clip_id"],
            clip_ids[ordinals],
        )

    print("\nDataset reload verification: PASS")

    print(
        "Dataset file size:",
        OUTPUT.stat().st_size,
        "bytes",
    )

    print("Transport loss in source capture: 0")
    print("Deliberate boundary exclusions:", excluded)

    print("\nOVERALL RESULT: PASS")


if __name__ == "__main__":
    main()