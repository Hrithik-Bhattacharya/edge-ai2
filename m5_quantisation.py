from pathlib import Path
import csv
import zlib

import numpy as np

from team_audio import clip_list, get_clip
from m2_quant import quantise, pack, unpack, dequantise
from m3_features import features


TEAM = 22
FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
MFCC = 0
BITS = 16
SCALE = 1.0

SOURCE = Path(
    "mission5_runs/task1/original_comparison.npz"
)

OUT = Path("mission5_runs/task2")


def main():

    OUT.mkdir(parents=True, exist_ok=False)

    # Reconstruct the exact original audio.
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

    # Reproduce the original wire payload.
    q = quantise(audio, BITS, SCALE)
    payload = pack(q)

    crc = zlib.crc32(payload) & 0xFFFFFFFF

    print("--- Wire Input Verification ---")
    print("Payload bytes:", len(payload))
    print(f"CRC32: {crc:08x}")

    assert len(payload) == 4608000
    assert crc == 0xE722FBF2

    unpacked = unpack(payload, BITS)

    assert np.array_equal(q, unpacked)

    reconstructed = dequantise(
        unpacked, BITS, SCALE
    )

    assert reconstructed.shape == audio.shape
    assert np.all(np.isfinite(reconstructed))

    print("Exact wire input verification: PASS")

    # Load verified Task 1 matrices.
    with np.load(SOURCE, allow_pickle=False) as data:

        F = data["laptop"].astype(np.float64)
        B = data["board"].astype(np.float64)

        starts = data["first_sample"].copy()
        labelled_starts = data["labelled_starts"].copy()
        labels = data["labels"].copy()
        clip_ids = data["clip_ids"].copy()

        previous_diff = data["abs_diff"].copy()

    # Compute NumPy features from quantised input.
    Q = np.asarray(
        features(
            reconstructed,
            fs=FS,
            win=WIN,
            hop=HOP,
            nfft=NFFT,
            mels=MELS,
            mfcc=MFCC,
        ),
        dtype=np.float64,
    )

    assert np.array_equal(
        starts,
        np.arange(7199) * HOP,
    )

    Q = Q[starts // HOP]

    assert F.shape == Q.shape == B.shape == (7199, 40)

    for matrix in (F, Q, B):
        assert np.all(np.isfinite(matrix))

    print("Feature alignment: PASS")

    # Signed residuals.
    quantisation = Q - F
    implementation = B - Q
    total = B - F

    # Verify the signed decomposition.
    residual = total - (
        quantisation + implementation
    )

    decomposition_error = np.max(
        np.abs(residual)
    )

    assert np.allclose(
        total,
        quantisation + implementation,
        rtol=0,
        atol=1e-12,
    )

    assert np.array_equal(
        np.abs(total),
        previous_diff,
    )

    print("\n--- Decomposition Verification ---")
    print("Maximum residual:", decomposition_error)
    print("Task 1 reproduction: PASS")

    labelled_rows = labelled_starts // HOP

    assert len(labelled_rows) == 7056

    assert np.array_equal(
        starts[labelled_rows],
        labelled_starts,
    )

    comparisons = {
        "quantisation": quantisation,
        "implementation": implementation,
        "total": total,
    }

    summary = []

    for name, signed in comparisons.items():

        absolute = np.abs(signed)

        mean = float(absolute.mean())
        worst = float(absolute.max())

        row, band = np.unravel_index(
            np.argmax(absolute),
            absolute.shape,
        )

        start = int(starts[row])

        print(f"\n--- {name.upper()} ---")
        print("Mean absolute difference (dB):", mean)
        print("Worst absolute difference (dB):", worst)
        print("Worst frame:", row)
        print("Original sample:", start)
        print("Time (seconds):", start / FS)
        print("Mel band:", band)

        matches = np.flatnonzero(
            labelled_starts == start
        )

        if len(matches) == 1:

            idx = matches[0]
            worst_class = str(labels[idx])
            worst_clip = str(clip_ids[idx])

        else:

            worst_class = "boundary"
            worst_clip = "boundary"

        print("Worst class:", worst_class)
        print("Worst clip:", worst_clip)

        summary.append([
            name,
            mean,
            worst,
            row,
            start,
            band,
            worst_class,
            worst_clip,
        ])

        # Per-band statistics.
        with (OUT / f"{name}_per_band.csv").open(
            "x", newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "band",
                "mean_abs_db",
                "max_abs_db",
            ])

            for b in range(MELS):

                writer.writerow([
                    b,
                    absolute[:, b].mean(),
                    absolute[:, b].max(),
                ])

        # Per-class statistics.
        with (OUT / f"{name}_per_class.csv").open(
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

                rows = labelled_rows[
                    labels == label
                ]

                values = absolute[rows]

                assert len(rows) == 1176

                writer.writerow([
                    label,
                    len(rows),
                    values.mean(),
                    values.max(),
                ])

                print(
                    f"{label}: "
                    f"mean={values.mean():.8f}, "
                    f"max={values.max():.8f} dB"
                )

    # Same-quantised-input numerical parity.
    implementation_max = np.abs(
        implementation
    ).max()

    parity_pass = implementation_max <= 0.05

    print("\n--- Mission 3 Parity Check ---")
    print("Threshold: 0.05 dB")
    print("Implementation maximum:", implementation_max)
    print("Parity:", "PASS" if parity_pass else "FAIL")

    # Compare the magnitude of the two effects.
    quant_mean = np.abs(quantisation).mean()
    impl_mean = np.abs(implementation).mean()
    total_mean = np.abs(total).mean()

    print("\n--- Relative Magnitudes ---")

    if impl_mean > 0:

        print(
            "Quantisation / implementation MAE:",
            quant_mean / impl_mean,
        )

    print("Quantisation MAE:", quant_mean)
    print("Implementation MAE:", impl_mean)
    print("Total MAE:", total_mean)

    # Save summary.
    with (OUT / "summary.csv").open(
        "x", newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "comparison",
            "mean_abs_db",
            "max_abs_db",
            "worst_frame",
            "worst_sample",
            "worst_band",
            "worst_class",
            "worst_clip",
        ])

        writer.writerows(summary)

    # Save aligned matrices and residuals.
    np.savez_compressed(
        OUT / "decomposition.npz",
        F=F,
        Q=Q,
        B=B,
        quantisation=quantisation,
        implementation=implementation,
        total=total,
        first_sample=starts,
        labelled_starts=labelled_starts,
        labels=labels,
        clip_ids=clip_ids,
        payload_crc=np.uint32(crc),
        fs=FS,
        win=WIN,
        hop=HOP,
        nfft=NFFT,
        mels=MELS,
        mfcc=MFCC,
        bits=BITS,
        scale=SCALE,
        antialias=True,
        source=str(SOURCE),
    )

    print("\nResults saved:", OUT)
    print("DECOMPOSITION COMPLETED")


if __name__ == "__main__":
    main()