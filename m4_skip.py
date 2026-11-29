
import sys
import zlib
from pathlib import Path

import numpy as np
from board_link import Board

from m4_clean import (
    payload, host_crc, PORT, BAUD, FS, FMT,
    SCALE, WIN, HOP, NFFT, MELS, MFCC,
    SPEED, SAMPLES_PER_PACKET
)

SKIP = (10, 11, 200)

RUN_DIR = Path("mission4_runs")
CLEAN_PATH = RUN_DIR / "clean_com9_raw.npz"
SKIP_PATH = RUN_DIR / "skip_com9_original_raw.npz"

ARRAY_KEYS = (
    "features",
    "first_sample",
    "frame_numbers",
    "compute_us",
    "lag_s"
)


# SECTION 1 AND 2: Skip configuration and expected payload

def prepare_expected():
    packet_bytes = SAMPLES_PER_PACKET * 2

    assert len(payload) % packet_bytes == 0

    total_packets = len(payload) // packet_bytes

    assert total_packets == 7200
    assert len(SKIP) == len(set(SKIP)) == 3
    assert all(0 <= seq < total_packets for seq in SKIP)

    print("\n--- Intentional Packet Loss Configuration ---")
    print("Skip list:", SKIP)
    print("Total packets:", total_packets)

    for seq in SKIP:
        start = seq * SAMPLES_PER_PACKET
        end = start + SAMPLES_PER_PACKET
        print(f"Packet {seq}: [{start}, {end})")

    retained_bytes = []
    retained_indices = []

    for seq in range(total_packets):
        if seq not in SKIP:
            byte_start = seq * packet_bytes
            byte_end = byte_start + packet_bytes

            retained_bytes.append(
                payload[byte_start:byte_end]
            )

            sample_start = seq * SAMPLES_PER_PACKET
            sample_end = sample_start + SAMPLES_PER_PACKET

            retained_indices.append(
                np.arange(sample_start, sample_end)
            )

    expected_payload = b"".join(retained_bytes)
    source_mapping = np.concatenate(retained_indices)
    expected_crc = zlib.crc32(expected_payload)

    print("\n--- Expected Received Payload ---")
    print("Full payload bytes:", len(payload))
    print("Omitted bytes:", len(payload) - len(expected_payload))
    print("Expected stored bytes:", len(expected_payload))
    print("Expected samples:", len(source_mapping))
    print(f"Original CRC32: {host_crc:08x}")
    print(f"Expected PSRAM CRC32: {expected_crc:08x}")

    assert len(payload) == 4608000
    assert len(expected_payload) == 4606080
    assert len(source_mapping) == 2303040
    assert zlib.crc32(payload) == host_crc

    return expected_payload, expected_crc, source_mapping


# Load and verify the clean reference

def load_clean_reference():
    print("\n--- Clean Reference Verification ---")

    with np.load(CLEAN_PATH, allow_pickle=False) as archive:
        clean = {
            key: archive[key].copy()
            for key in ARRAY_KEYS
        }

    assert clean["features"].shape == (7199, MELS)

    for key in ARRAY_KEYS[1:]:
        assert clean[key].shape == (7199,)

    assert np.array_equal(
        clean["frame_numbers"],
        np.arange(7199)
    )

    assert np.array_equal(
        clean["first_sample"],
        np.arange(7199) * HOP
    )

    assert all(
        np.isfinite(clean[key]).all()
        for key in ARRAY_KEYS
    )

    print("Reference feature shape:", clean["features"].shape)
    print("Reference frame numbers: PASS")
    print("Reference sample indices: PASS")
    print("Reference finite values: PASS")

    return clean


# Calculate original sample positions

def map_windows(starts, source_mapping):
    starts = np.asarray(starts)

    if not np.issubdtype(starts.dtype, np.integer):
        raise ValueError("Sample indices must be integers")

    if starts.ndim != 1:
        raise ValueError("Sample indices must be one-dimensional")

    if np.any(starts < 0):
        raise ValueError("Negative sample index")

    if np.any(starts + WIN - 1 >= len(source_mapping)):
        raise ValueError("Window exceeds source mapping")

    original_starts = source_mapping[starts]
    original_ends = source_mapping[starts + WIN - 1]

    spliced = (
        original_ends - original_starts != WIN - 1
    )

    offsets = original_starts - starts

    return original_starts, original_ends, spliced, offsets


def predict_windows(source_mapping):
    expected_frames = 1 + (
        len(source_mapping) - WIN
    ) // HOP

    starts = np.arange(expected_frames) * HOP

    original_starts, original_ends, spliced, offsets = (
        map_windows(starts, source_mapping)
    )

    print("\n--- Predicted Window Behaviour ---")
    print("Expected returned features:", expected_frames)
    print("Expected spliced windows:", np.sum(spliced))
    print("Expected intact windows:", np.sum(~spliced))

    for row in np.flatnonzero(spliced):
        print(
            f"Spliced row {row}: "
            f"reported start={starts[row]}, "
            f"original endpoints="
            f"[{original_starts[row]}, {original_ends[row]}]"
        )

    groups, counts = np.unique(
        offsets[~spliced],
        return_counts=True
    )

    for offset, count in zip(groups, counts):
        print(
            f"Offset {offset} samples "
            f"({offset / FS * 1000:.2f} ms): "
            f"{count} intact rows"
        )

    assert expected_frames == 7196
    assert np.array_equal(
        starts[spliced],
        np.array([2880, 63040])
    )
    assert np.sum(~spliced) == 7194
    assert np.array_equal(groups, [0, 640, 960])
    assert np.array_equal(counts, [9, 187, 6998])


# SECTION 3: Serial streaming and raw capture

def capture_skip():
    RUN_DIR.mkdir(exist_ok=True)

    if SKIP_PATH.exists():
        raise FileExistsError(
            f"{SKIP_PATH} already exists. "
            "Preserve the previous capture before retrying."
        )

    print("\n--- Stream Configuration ---")
    print("Port:", PORT)
    print("Runtime baud rate:", BAUD)
    print("Sample rate:", FS)
    print("Format:", FMT)
    print("Scale:", SCALE)
    print("Window size:", WIN)
    print("Hop size:", HOP)
    print("FFT size:", NFFT)
    print("Mel bands:", MELS)
    print("MFCC:", MFCC)
    print("Streaming speed:", SPEED)
    print("Samples per packet:", SAMPLES_PER_PACKET)
    print("Storage: PSRAM")
    print("Full payload bytes:", len(payload))
    print("Skipped packets:", SKIP)

    b = Board(PORT, baud=BAUD)

    try:
        print("\n--- Board Information ---")
        print(b.info())

        print("\n--- Starting Intentional-Loss Stream ---")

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
            skip=SKIP
        )

        np.savez_compressed(
            SKIP_PATH,
            **{
                key: result[key]
                for key in ARRAY_KEYS
            }
        )

        print("\nRaw capture saved:", SKIP_PATH)

        print("\n--- Board Summary ---")
        print(result.get("board"))

        print("\n--- Host Summary ---")

        for key in [
            "packets_sent",
            "bytes_sent",
            "send_seconds",
            "expected_features",
            "lost_features",
            "bad_crc_back"
        ]:
            print(f"{key}: {result.get(key)}")

        print("Feature shape:", result["features"].shape)

        if result["compute_us"].size > 0:
            print(
                "Mean compute time:",
                result["compute_us"].mean(),
                "us/frame"
            )
            print(
                "Maximum compute time:",
                result["compute_us"].max(),
                "us/frame"
            )

        print("\n--- PSRAM CRC Response ---")

        try:
            crc_result = b.crc("psram")
            print(crc_result)

        except Exception as exc:
            print("PSRAM CRC query failed:", exc)
            crc_result = {}

        return result, crc_result

    finally:
        b.close()


# SECTION 4: Integrity checks

def verify_integrity(result, crc_result,
                     expected_payload, expected_crc):

    checks = {}

    def check(name, observed, expected):
        passed = bool(observed == expected)
        checks[name] = passed

        print(
            f"{name}: "
            f"observed={observed}, "
            f"expected={expected} "
            f"[{'PASS' if passed else 'FAIL'}]"
        )

    print("\n--- Integrity Checks ---")

    board = result.get("board")
    features = result["features"]
    received_rows = len(features)

    check(
        "Host packets sent",
        result.get("packets_sent"),
        7197
    )

    check(
        "Host bytes_sent field",
        result.get("bytes_sent"),
        4608000
    )

    check(
        "Host expected features",
        result.get("expected_features"),
        7199
    )

    check(
        "Host received features",
        received_rows,
        7196
    )

    check(
        "Feature shape",
        features.shape,
        (7196, MELS)
    )

    check(
        "Host feature deficit against full stream",
        result.get("lost_features"),
        3
    )

    check(
        "Return CRC errors",
        result.get("bad_crc_back"),
        0
    )

    check(
        "Complete frame number sequence",
        np.array_equal(
            result["frame_numbers"],
            np.arange(7196)
        ),
        True
    )

    check(
        "Complete reported sample grid",
        np.array_equal(
            result["first_sample"],
            np.arange(7196) * HOP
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
            result[key].shape == (received_rows,)
            for key in ARRAY_KEYS[1:]
        ),
        True
    )

    check("Board summary received", board is not None, True)

    if board is not None:
        check("Board frames including END",
              board.get("frames_ok"), 7198)

        check("Sequence gaps",
              board.get("seq_gaps"), 3)

        check("Board received samples",
              board.get("samples"), 2303040)

        check("Board stored bytes",
              board.get("stored"), 4606080)

        check("Board emitted features",
              board.get("features"), 7196)

        check("Completion reason",
              board.get("why"), "end")

        check("Storage location",
              board.get("where"), "psram")

        for key in [
            "bad_crc",
            "bad_len",
            "dup",
            "uart_errors",
            "store_full"
        ]:
            check(key, board.get(key), 0)

        emitted = board.get("features")

        return_loss = (
            emitted - received_rows
            if emitted is not None
            else None
        )

        check("Return-path feature deficit", return_loss, 0)

    else:
        print("Board summary missing.")
        print("Board-side checks unavailable.")
        checks["Return-path feature deficit"] = False

    print("\n--- PSRAM CRC Verification ---")

    board_bytes = crc_result.get("n")
    board_crc = crc_result.get("crc")

    print(f"Expected CRC32: {expected_crc:08x}")

    if board_crc is not None:
        print(f"Board CRC32: {board_crc:08x}")
    else:
        print("Board CRC32: unavailable")

    check(
        "PSRAM byte length",
        board_bytes,
        len(expected_payload)
    )

    check(
        "PSRAM CRC",
        board_crc,
        expected_crc
    )

    return checks


# SECTION 5: Compare against the clean baseline

def compare_with_clean(result, clean, source_mapping):
    print("\n--- Timestamp and Feature Comparison ---")

    starts = result["first_sample"]
    skip_features = result["features"]
    skip_lag = result["lag_s"]

    if (
        starts.size == 0
        or skip_features.ndim != 2
        or skip_features.shape[1] != MELS
        or len(starts) != len(skip_features)
        or len(skip_lag) != len(starts)
    ):
        print("Comparison unavailable: incomplete capture.")
        return False

    try:
        original_starts, original_ends, spliced, offsets = (
            map_windows(starts, source_mapping)
        )

    except ValueError as exc:
        print("Source mapping failed:", exc)
        return False

    print("\nSpliced windows:", np.sum(spliced))

    for row in np.flatnonzero(spliced):
        print(
            f"Return row {row}, "
            f"frame={result['frame_numbers'][row]}, "
            f"reported start={starts[row]}, "
            f"original endpoints="
            f"[{original_starts[row]}, {original_ends[row]}]"
        )

    intact_rows = np.flatnonzero(~spliced)

    if intact_rows.size == 0:
        print("No intact windows available.")
        return False

    intact_starts = original_starts[intact_rows]
    intact_offsets = offsets[intact_rows]

    print("\n--- Timestamp Offset Groups ---")

    groups, counts = np.unique(
        intact_offsets,
        return_counts=True
    )

    for offset, count in zip(groups, counts):
        print(
            f"Offset {offset} samples "
            f"({offset / FS * 1000:.2f} ms): "
            f"{count} rows"
        )

    for reported in [3200, 63360]:
        rows = np.flatnonzero(starts == reported)

        for row in rows:
            print(
                f"Reported start {reported} "
                f"maps to original start "
                f"{original_starts[row]}"
            )

    if np.any(intact_starts % HOP != 0):
        print("Comparison failed: invalid original hop grid.")
        return False

    clean_rows = intact_starts // HOP

    if np.any(clean_rows >= len(clean["features"])):
        print("Comparison failed: clean row out of bounds.")
        return False

    if not np.array_equal(
        clean["first_sample"][clean_rows],
        intact_starts
    ):
        print("Comparison failed: reference indices mismatch.")
        return False

    paired_skip = skip_features[intact_rows]
    paired_clean = clean["features"][clean_rows]

    differences = np.abs(
        paired_skip.astype(np.float64)
        - paired_clean.astype(np.float64)
    )

    print("\n--- Equivalent Feature Comparison ---")
    print("Matched intact rows:", len(intact_rows))
    print(
        "Exact feature equality:",
        np.array_equal(paired_skip, paired_clean)
    )

    print(
        f"Mean absolute difference: "
        f"{differences.mean():.8f} dB"
    )

    print(
        f"Maximum absolute difference: "
        f"{differences.max():.8f} dB"
    )

    differing_rows = np.flatnonzero(
        np.any(differences != 0, axis=1)
    )

    print("Rows with nonzero differences:", len(differing_rows))

    if differences.max() > 0:
        worst_row, worst_band = np.unravel_index(
            np.argmax(differences),
            differences.shape
        )

        print(
            "Worst difference location:",
            "skip row =", intact_rows[worst_row],
            "clean row =", clean_rows[worst_row],
            "mel band =", worst_band
        )

    print("\n--- Lag Comparison ---")

    paired_skip_lag = skip_lag[intact_rows]
    paired_clean_lag = clean["lag_s"][clean_rows]

    adjusted_lag = (
        paired_skip_lag
        - intact_offsets / (FS * SPEED)
    )

    raw_difference_ms = (
        paired_skip_lag - paired_clean_lag
    ) * 1000

    adjusted_difference_ms = (
        adjusted_lag - paired_clean_lag
    ) * 1000

    for offset in groups:
        mask = intact_offsets == offset

        print(f"\nOffset group: {offset} samples")
        print("Rows:", np.sum(mask))

        print(
            f"Mean raw lag difference: "
            f"{raw_difference_ms[mask].mean():.3f} ms"
        )

        print(
            f"Mean adjusted lag difference: "
            f"{adjusted_difference_ms[mask].mean():.3f} ms"
        )

        print(
            f"Adjusted difference range: "
            f"{adjusted_difference_ms[mask].min():.3f} to "
            f"{adjusted_difference_ms[mask].max():.3f} ms"
        )

    timestamp_pass = (
        len(starts) == 7196
        and np.array_equal(
            starts[spliced],
            [2880, 63040]
        )
        and len(intact_rows) == 7194
        and np.array_equal(groups, [0, 640, 960])
        and np.array_equal(counts, [9, 187, 6998])
    )

    print(
        "\nPredicted timestamp behaviour:",
        "CONFIRMED" if timestamp_pass else "NOT CONFIRMED"
    )

    return bool(timestamp_pass)


# SECTION 6: Main function and final verdict

def main():
    expected_payload, expected_crc, source_mapping = (
        prepare_expected()
    )

    clean = load_clean_reference()

    predict_windows(source_mapping)

    if "--preflight" in sys.argv:
        print("\n--- Preflight Result ---")
        print("Laptop-only preflight: PASS")
        print("COM9 was not opened.")
        print("No hardware capture was written.")
        return

    result, crc_result = capture_skip()

    checks = verify_integrity(
        result,
        crc_result,
        expected_payload,
        expected_crc
    )

    timestamp_pass = compare_with_clean(
        result,
        clean,
        source_mapping
    )

    input_loss_pass = all(
        checks.get(key, False)
        for key in [
            "Host packets sent",
            "Board frames including END",
            "Sequence gaps",
            "Board received samples",
            "Board stored bytes",
            "bad_crc",
            "bad_len",
            "dup",
            "uart_errors"
        ]
    )

    return_path_pass = all(
        checks.get(key, False)
        for key in [
            "Return-path feature deficit",
            "Complete frame number sequence",
            "Return CRC errors"
        ]
    )

    crc_pass = (
        checks.get("PSRAM byte length", False)
        and checks.get("PSRAM CRC", False)
    )

    print("\n--- Final Experiment Result ---")

    print(
        "Intentional input loss:",
        "PASS" if input_loss_pass else "FAIL"
    )

    print(
        "Return-path feature delivery:",
        "PASS" if return_path_pass else "FAIL"
    )

    print(
        "PSRAM CRC:",
        "PASS" if crc_pass else "FAIL"
    )

    print(
        "Original firmware timestamp behaviour:",
        "CONFIRMED" if timestamp_pass else "NOT CONFIRMED"
    )

    overall_pass = all(checks.values()) and timestamp_pass

    print(
        "\nOVERALL EXPERIMENT RESULT:",
        "PASS" if overall_pass else "FAIL"
    )

    if overall_pass:
        print(
            "The predicted intentional-loss behaviour "
            "was reproduced successfully."
        )

        print(
            "The original firmware still requires "
            "timestamp and window continuity correction."
        )

    else:
        print("Failed integrity checks:", [
            name
            for name, passed in checks.items()
            if not passed
        ])


if __name__ == "__main__":
    main()
