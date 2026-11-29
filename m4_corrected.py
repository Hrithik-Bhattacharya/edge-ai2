import argparse
import zlib
from pathlib import Path

import numpy as np
from board_link import Board

from m4_clean import (
    payload, host_crc, PORT, BAUD, FS, FMT,
    SCALE, WIN, HOP, NFFT, MELS, MFCC,
    SPEED, SAMPLES_PER_PACKET
)

from m4_skip import load_clean_reference

RUN_DIR = Path("mission4_runs")

ARRAY_KEYS = (
    "features",
    "first_sample",
    "frame_numbers",
    "compute_us",
    "lag_s"
)

def prepare_expected(skips):

    packet_bytes = SAMPLES_PER_PACKET * 2
    total_packets = len(payload) // packet_bytes
    total_samples = len(payload) // 2

    expected_payload = b"".join(
        payload[seq * packet_bytes:(seq + 1) * packet_bytes]
        for seq in range(total_packets)
        if seq not in skips
    )

    expected_crc = zlib.crc32(expected_payload)

    starts = np.arange(
        0,
        total_samples - WIN + 1,
        HOP,
        dtype=np.int64
    )

    valid = np.ones(len(starts), dtype=bool)

    for seq in skips:

        gap_start = seq * SAMPLES_PER_PACKET
        gap_end = gap_start + SAMPLES_PER_PACKET

        intersects_gap = (
            (starts < gap_end)
            & (starts + WIN > gap_start)
        )

        valid &= ~intersects_gap

    valid_starts = starts[valid]
    missing_starts = starts[~valid]

    expected = {
        "packets": total_packets - len(skips),
        "frames_ok": total_packets - len(skips) + 1,
        "seq_gaps": len(skips),
        "samples": len(expected_payload) // 2,
        "stored": len(expected_payload),
        "crc": expected_crc,
        "features": len(valid_starts),
        "full_features": len(starts),
        "lost_features": len(missing_starts),
        "valid_starts": valid_starts,
        "missing_starts": missing_starts
    }

    print("\n--- Expected Results ---")

    for key, value in expected.items():
        if key == "crc":
            print(f"CRC32: {value:08x}")
        elif key != "valid_starts":
            print(f"{key}: {value}")

    return expected

def preflight(mode, expected, clean):

    assert zlib.crc32(payload) == host_crc
    assert len(payload) == 4608000

    if mode == "skip":

        assert expected["packets"] == 7197
        assert expected["frames_ok"] == 7198
        assert expected["seq_gaps"] == 3
        assert expected["samples"] == 2303040
        assert expected["stored"] == 4606080
        assert expected["crc"] == 0xeae85756
        assert expected["features"] == 7194
        assert expected["lost_features"] == 5

        assert np.array_equal(
            expected["missing_starts"],
            [2880, 3200, 3520, 63680, 64000]
        )

    else:

        assert expected["packets"] == 7200
        assert expected["frames_ok"] == 7201
        assert expected["seq_gaps"] == 0
        assert expected["samples"] == 2304000
        assert expected["stored"] == 4608000
        assert expected["crc"] == 0xe722fbf2
        assert expected["features"] == 7199
        assert expected["lost_features"] == 0

    clean_rows = expected["valid_starts"] // HOP

    assert np.array_equal(
        clean["first_sample"][clean_rows],
        expected["valid_starts"]
    )

    print("\n--- Preflight Result ---")
    print("Expected payload and CRC: PASS")
    print("Expected window positions: PASS")
    print("Clean reference alignment: PASS")
    print("Laptop-only preflight: PASS")


def capture(mode, skips):

    RUN_DIR.mkdir(exist_ok=True)

    raw_path = RUN_DIR / f"{mode}_com9_corrected_raw.npz"

    if raw_path.exists():
        raise FileExistsError(
            f"{raw_path} already exists. Preserve it before retrying."
        )

    print("\n--- Stream Configuration ---")
    print("Mode:", mode)
    print("Port:", PORT)
    print("Baud:", BAUD)
    print("Sample rate:", FS)
    print("Format:", FMT)
    print("Scale:", SCALE)
    print("Window:", WIN)
    print("Hop:", HOP)
    print("FFT:", NFFT)
    print("Mel bands:", MELS)
    print("MFCC:", MFCC)
    print("Speed:", SPEED)
    print("Samples per packet:", SAMPLES_PER_PACKET)
    print("Skipped packets:", skips)
    print("Storage: PSRAM")

    b = Board(PORT, baud=BAUD)

    try:

        print("\n--- Board Information ---")
        print(b.info())

        print("\n--- Starting Corrected Stream ---")

        result = b.stream(
            payload,
            fs=FS,
            fmt=FMT,
            scale=SCALE,
            win=WIN,
            hop=HOP,
            nfft=NFFT,
            mels=MELS,
            mfcc=MFCC,
            feat=True,
            store="psram",
            speed=SPEED,
            samples_per_packet=SAMPLES_PER_PACKET,
            skip=skips
        )

        with raw_path.open("xb") as archive:

            np.savez_compressed(
                archive,
                **{
                    key: result[key]
                    for key in ARRAY_KEYS
                }
            )

        print("\nRaw capture saved:", raw_path)

        print("\n--- Board Summary ---")
        print(result.get("board"))

        print("\n--- Host Summary ---")

        for key in (
            "packets_sent",
            "bytes_sent",
            "send_seconds",
            "expected_features",
            "lost_features",
            "bad_crc_back"
        ):
            print(f"{key}: {result.get(key)}")

        print("Feature shape:", result["features"].shape)

        print("\n--- PSRAM CRC Response ---")

        try:
            crc_result = b.crc("psram")
            print(crc_result)

        except Exception as exc:
            print("CRC query failed:", exc)
            crc_result = {}

        return result, crc_result

    finally:
        b.close()


def verify_integrity(result, crc_result, expected):

    checks = {}

    def check(name, observed, target):

        passed = bool(observed == target)
        checks[name] = passed

        status = "PASS" if passed else "FAIL"

        print(
            f"{name}: observed={observed}, "
            f"expected={target} [{status}]"
        )

    print("\n--- Integrity Checks ---")

    board = result.get("board")
    received = len(result["features"])

    check(
        "Host packets sent",
        result.get("packets_sent"),
        expected["packets"]
    )

    check(
        "Host bytes_sent field",
        result.get("bytes_sent"),
        len(payload)
    )

    check(
        "Host expected features",
        result.get("expected_features"),
        expected["full_features"]
    )

    check(
        "Host feature deficit",
        result.get("lost_features"),
        expected["lost_features"]
    )

    check(
        "Received features",
        received,
        expected["features"]
    )

    check(
        "Feature shape",
        result["features"].shape,
        (expected["features"], MELS)
    )

    check(
        "Return CRC errors",
        result.get("bad_crc_back"),
        0
    )

    check(
        "Consecutive return frame IDs",
        np.array_equal(
            result["frame_numbers"],
            np.arange(expected["features"])
        ),
        True
    )

    check(
        "Correct original sample positions",
        np.array_equal(
            result["first_sample"],
            expected["valid_starts"]
        ),
        True
    )

    check(
        "All capture arrays finite",
        all(
            np.isfinite(result[key]).all()
            for key in ARRAY_KEYS
        ),
        True
    )

    check(
        "Capture array lengths consistent",
        all(
            result[key].shape == (received,)
            for key in ARRAY_KEYS[1:]
        ),
        True
    )

    check(
        "Board summary received",
        board is not None,
        True
    )

    if board is not None:

        for key in (
            "frames_ok",
            "seq_gaps",
            "samples",
            "stored",
            "features"
        ):
            check(
                f"Board {key}",
                board.get(key),
                expected[key]
            )

        check("Completion reason", board.get("why"), "end")
        check("Storage location", board.get("where"), "psram")

        for key in (
            "bad_crc",
            "bad_len",
            "dup",
            "uart_errors",
            "store_full"
        ):
            check(key, board.get(key), 0)

        emitted = board.get("features")

        return_loss = (
            emitted - received
            if emitted is not None
            else None
        )

        check("Return-path feature deficit", return_loss, 0)

    else:
        checks["Return-path feature deficit"] = False

    print("\n--- PSRAM CRC Verification ---")

    print(f"Expected CRC32: {expected['crc']:08x}")

    board_crc = crc_result.get("crc")

    if board_crc is not None:
        print(f"Board CRC32: {board_crc:08x}")

    check(
        "PSRAM byte length",
        crc_result.get("n"),
        expected["stored"]
    )

    check(
        "PSRAM CRC",
        board_crc,
        expected["crc"]
    )

    print("\n--- Missing Source Windows ---")

    full_starts = np.arange(
        expected["full_features"]
    ) * HOP

    observed_missing = np.setdiff1d(
        full_starts,
        result["first_sample"]
    )

    print("Observed missing starts:", observed_missing)
    print("Expected missing starts:", expected["missing_starts"])

    check(
        "Missing window positions",
        np.array_equal(
            observed_missing,
            expected["missing_starts"]
        ),
        True
    )

    return checks

def compare_with_clean(result, clean, expected):

    print("\n--- Feature Comparison ---")

    starts = result["first_sample"]

    if not np.array_equal(
        starts,
        expected["valid_starts"]
    ):
        print("Comparison failed: incorrect source positions.")
        return False

    if result["features"].shape != (
        expected["features"], MELS
    ):
        print("Comparison failed: incorrect feature shape.")
        return False

    clean_rows = starts // HOP

    paired_clean = clean["features"][clean_rows]
    paired_corrected = result["features"]

    differences = np.abs(
        paired_corrected.astype(np.float64)
        - paired_clean.astype(np.float64)
    )

    exact_match = np.array_equal(
        paired_corrected,
        paired_clean
    )

    print("Matched rows:", len(clean_rows))
    print("Exact feature equality:", exact_match)

    print(
        f"Mean absolute difference: "
        f"{differences.mean():.8f} dB"
    )

    print(
        f"Maximum absolute difference: "
        f"{differences.max():.8f} dB"
    )

    print(
        "Rows with nonzero differences:",
        np.sum(np.any(differences != 0, axis=1))
    )

    print("\n--- Compute Time ---")

    compute = result["compute_us"]

    print(f"Mean: {compute.mean():.3f} us")
    print(f"Median: {np.median(compute):.3f} us")
    print(f"95th percentile: {np.percentile(compute, 95):.3f} us")
    print(f"Maximum: {compute.max()} us")

    hop_budget_us = HOP / FS * 1e6

    print(f"Hop budget: {hop_budget_us:.3f} us")

    print(
        f"Worst-case compute utilisation: "
        f"{compute.max() / hop_budget_us * 100:.3f}%"
    )

    print("\n--- Lag Comparison ---")

    if result["lag_s"].shape != (len(starts),):
        print("Comparison failed: incorrect lag array shape.")
        return False

    corrected_lag = result["lag_s"]
    clean_lag = clean["lag_s"][clean_rows]

    lag_difference_ms = (
        corrected_lag - clean_lag
    ) * 1000

    print(
        f"Mean corrected lag: "
        f"{corrected_lag.mean() * 1000:.3f} ms"
    )

    print(
        f"Mean paired clean lag: "
        f"{clean_lag.mean() * 1000:.3f} ms"
    )

    print(
        f"Mean lag difference: "
        f"{lag_difference_ms.mean():.3f} ms"
    )

    print(
        f"Lag difference range: "
        f"{lag_difference_ms.min():.3f} to "
        f"{lag_difference_ms.max():.3f} ms"
    )

    # Examine the three regions separately.
    # Corrected timestamps require no manual adjustment.

    regions = (
        ("Before first gap", starts < 3200),
        (
            "Between gaps",
            (starts >= 3840) & (starts < 64000)
        ),
        ("After second gap", starts >= 64320)
    )

    for name, mask in regions:

        if np.any(mask):

            print(f"\n{name}")
            print("Rows:", np.sum(mask))

            print(
                f"Mean lag difference: "
                f"{lag_difference_ms[mask].mean():.3f} ms"
            )

    return bool(exact_match)

def main():

    parser = argparse.ArgumentParser(
        description="Mission 4 corrected firmware experiments"
    )

    parser.add_argument(
        "mode",
        choices=["skip", "clean"]
    )

    parser.add_argument(
        "--preflight",
        action="store_true"
    )

    args = parser.parse_args()

    skips = (
        (10, 11, 200)
        if args.mode == "skip"
        else ()
    )

    print("\n--- Corrected Firmware Experiment ---")
    print("Mode:", args.mode)
    print("Skip list:", skips)

    expected = prepare_expected(skips)

    clean = load_clean_reference()

    preflight(args.mode, expected, clean)

    if args.preflight:

        print("COM9 was not opened.")
        print("No hardware capture was written.")

        return

    result, crc_result = capture(args.mode, skips)

    checks = verify_integrity(
        result,
        crc_result,
        expected
    )

    comparison_pass = False

    if all(checks.values()):

        comparison_pass = compare_with_clean(
            result,
            clean,
            expected
        )

    else:
        print("\nFeature comparison skipped due to failed integrity checks.")

    print("\n--- Final Experiment Result ---")

    print(
        "Transport and timestamp integrity:",
        "PASS" if all(checks.values()) else "FAIL"
    )

    print(
        "Feature equality:",
        "PASS" if comparison_pass else "FAIL"
    )

    overall_pass = (
        all(checks.values())
        and comparison_pass
    )

    print(
        "\nOVERALL EXPERIMENT RESULT:",
        "PASS" if overall_pass else "FAIL"
    )

    if not overall_pass:

        print(
            "Failed checks:",
            [
                name
                for name, passed in checks.items()
                if not passed
            ]
        )

        raise SystemExit(1)


if __name__ == "__main__":
    main()