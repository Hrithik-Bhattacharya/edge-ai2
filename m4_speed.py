import argparse
import math
import zlib
from pathlib import Path

import numpy as np

from board_link import Board

from m4_clean import (
    payload,
    BAUD,
    FS,
    FMT,
    SCALE,
    SAMPLES_PER_PACKET,
    WIN,
    HOP,
    NFFT,
    MELS,
    MFCC,
)

from m4_skip import load_clean_reference


RUN_DIR = Path("mission4_runs")

ARRAY_KEYS = (
    "features",
    "frame_numbers",
    "first_sample",
    "compute_us",
    "lag_s",
)


def prepare_expected(mode):

    selected = payload[:320000] if mode == "probe" else payload

    samples = len(selected) // 2
    packet_bytes = SAMPLES_PER_PACKET * 2

    packets = (
        len(selected) + packet_bytes - 1
    ) // packet_bytes

    starts = np.arange(
        0,
        samples - WIN + 1,
        HOP,
        dtype=np.int64,
    )

    return {
        "payload": selected,
        "samples": samples,
        "stored": len(selected),
        "packets": packets,
        "frames_ok": packets + 1,
        "features": len(starts),
        "starts": starts,
        "crc": zlib.crc32(selected),
        "audio_seconds": samples / FS,
    }


def preflight(expected, clean, speed):

    starts = expected["starts"]
    indices = starts // HOP

    assert np.array_equal(
        clean["first_sample"][indices],
        starts,
    ), "Clean reference alignment failed"

    assert np.all(
        np.isfinite(clean["features"][indices])
    ), "Non-finite reference features"

    print("\n--- Expected Results ---")

    print("Audio seconds:", expected["audio_seconds"])
    print("Samples:", expected["samples"])
    print("Data packets:", expected["packets"])
    print("Accepted frames:", expected["frames_ok"])
    print("Expected features:", expected["features"])
    print("Stored bytes:", expected["stored"])
    print("Expected CRC32:", f'{expected["crc"]:08x}')
    print("First sample:", starts[0])
    print("Last sample:", starts[-1])

    print("Requested speed:", speed)

    print(
        "Planned duration:",
        expected["audio_seconds"] / speed,
        "seconds",
    )

    print("Laptop-only preflight: PASS")


def capture(port, speed, expected, raw_path):

    if raw_path.exists():
        raise FileExistsError(raw_path)

    board = Board(port, baud=BAUD)

    try:

        print("\n--- Board Information ---")
        print(board.info())

        print("\n--- Stream Configuration ---")

        print("Port:", port)
        print("Runtime baud setting:", board.ser.baudrate)
        print("Requested speed:", speed)
        print("Sample rate:", FS)
        print("Format:", FMT)
        print("Scale:", SCALE)
        print("Samples per packet:", SAMPLES_PER_PACKET)
        print("Window:", WIN)
        print("Hop:", HOP)
        print("FFT:", NFFT)
        print("Mel bands:", MELS)
        print("Storage: PSRAM")

        print("\n--- Starting Stream ---")

        result = board.stream(
            expected["payload"],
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
            speed=speed,
            samples_per_packet=SAMPLES_PER_PACKET,
            skip=(),
        )

        # Preserve raw evidence before further checks.
        with raw_path.open("xb") as file:

            np.savez_compressed(
                file,
                **{
                    key: result[key]
                    for key in ARRAY_KEYS
                },
            )

        print("Raw capture saved:", raw_path)

        print("\n--- Board Summary ---")
        print(result["board"])

        print("\n--- Host Summary ---")

        for key in (
            "packets_sent",
            "bytes_sent",
            "send_seconds",
            "expected_features",
            "lost_features",
            "bad_crc_back",
        ):
            print(f"{key}: {result[key]}")

        print("Feature shape:", result["features"].shape)

        try:
            crc_result = board.crc("psram")

        except Exception as error:
            print("PSRAM CRC query failed:", error)
            crc_result = {}

        print("\n--- PSRAM CRC Response ---")
        print(crc_result)

        return result, crc_result

    finally:
        board.close()


def verify(result, crc_result, expected, clean):

    checks = []

    def check(name, observed, target):

        passed = bool(observed == target)
        checks.append(passed)

        status = "PASS" if passed else "FAIL"

        print(
            f"{name}: observed={observed}, "
            f"expected={target} [{status}]"
        )

    print("\n--- Integrity Checks ---")

    summary = result.get("board") or {}

    features = result["features"]
    starts = result["first_sample"]
    numbers = result["frame_numbers"]

    count = len(features)

    check(
        "Board summary received",
        bool(summary),
        True,
    )

    check(
        "Completion reason",
        summary.get("why"),
        "end",
    )

    check(
        "Host packets sent",
        result["packets_sent"],
        expected["packets"],
    )

    check(
        "Host payload bytes",
        result["bytes_sent"],
        expected["stored"],
    )

    check(
        "Board frames_ok",
        summary.get("frames_ok"),
        expected["frames_ok"],
    )

    check(
        "Board samples",
        summary.get("samples"),
        expected["samples"],
    )

    check(
        "Board stored bytes",
        summary.get("stored"),
        expected["stored"],
    )

    check(
        "Storage location",
        summary.get("where"),
        "psram",
    )

    for key in (
        "seq_gaps",
        "bad_crc",
        "bad_len",
        "dup",
        "uart_errors",
        "store_full",
    ):
        check(key, summary.get(key), 0)

    check(
        "Return CRC errors",
        result["bad_crc_back"],
        0,
    )

    check(
        "Host expected features",
        result["expected_features"],
        expected["features"],
    )

    check(
        "Board emitted features",
        summary.get("features"),
        expected["features"],
    )

    check(
        "Host received features",
        count,
        expected["features"],
    )

    check(
        "Host feature deficit",
        result["lost_features"],
        0,
    )

    emitted = summary.get("features")

    return_deficit = (
        emitted - count
        if isinstance(emitted, int)
        else None
    )

    check(
        "Return-path feature deficit",
        return_deficit,
        0,
    )

    check(
        "Feature shape",
        features.shape,
        (expected["features"], MFCC or MELS),
    )

    check(
        "Consecutive return frame IDs",
        np.array_equal(
            numbers,
            np.arange(count),
        ),
        True,
    )

    check(
        "Correct original sample positions",
        np.array_equal(
            starts,
            expected["starts"],
        ),
        True,
    )

    check(
        "All arrays finite",
        all(
            np.all(np.isfinite(result[key]))
            for key in ARRAY_KEYS
        ),
        True,
    )

    check(
        "Array lengths consistent",
        all(
            len(result[key]) == count
            for key in ARRAY_KEYS
        ),
        True,
    )

    print("\n--- PSRAM Verification ---")

    check(
        "PSRAM byte length",
        crc_result.get("n"),
        expected["stored"],
    )

    check(
        "PSRAM CRC32",
        crc_result.get("crc"),
        expected["crc"],
    )

    print(
        "Expected CRC:",
        f'{expected["crc"]:08x}',
    )

    observed_crc = crc_result.get("crc")

    if isinstance(observed_crc, int):
        print("Observed CRC:", f"{observed_crc:08x}")

    print("\n--- Feature Comparison ---")

    aligned = (
        count > 0
        and np.array_equal(starts, expected["starts"])
        and features.shape == (
            expected["features"],
            MFCC or MELS,
        )
    )

    exact = False

    if aligned:

        reference = clean["features"][starts // HOP]

        exact = np.array_equal(
            features,
            reference,
        )

        difference = np.abs(
            features.astype(np.float64)
            - reference.astype(np.float64)
        )

        print("Matched rows:", count)

        print(
            "Mean absolute difference:",
            float(difference.mean()),
            "dB",
        )

        print(
            "Maximum absolute difference:",
            float(difference.max()),
            "dB",
        )

        print(
            "Rows with nonzero differences:",
            np.count_nonzero(
                np.any(difference != 0, axis=1)
            ),
        )

    else:
        print("Feature comparison unavailable: alignment failed")

    check("Exact feature equality", exact, True)

    return all(checks)


def report_performance(result, expected, speed):

    print("\n--- Streaming Performance ---")

    audio_seconds = expected["audio_seconds"]
    send_seconds = result["send_seconds"]

    print(f"Requested speed: {speed:.3f}x")

    print(
        f"Planned duration: "
        f"{audio_seconds / speed:.3f} s"
    )

    print(f"Actual host send time: {send_seconds:.3f} s")

    if send_seconds > 0:

        achieved = audio_seconds / send_seconds

        print(f"Host achieved speed: {achieved:.4f}x")

        print(
            f"Requested speed achieved: "
            f"{100 * achieved / speed:.2f}%"
        )

        if achieved < 0.98 * speed:
            print(
                "Requested speed not sustained "
                "(possible throughput saturation)"
            )

    summary = result.get("board") or {}

    board_ms = summary.get("ms", 0)
    received_samples = summary.get("samples", 0)

    if board_ms > 0:

        board_seconds = board_ms / 1000

        board_speed = (
            received_samples / FS
        ) / board_seconds

        print(f"Board elapsed time: {board_seconds:.3f} s")
        print(f"Board received-audio rate: {board_speed:.4f}x")

    compute = result["compute_us"]

    if len(compute):

        print("\n--- Compute Time ---")

        print(f"Mean: {np.mean(compute):.3f} us")
        print(f"Median: {np.median(compute):.3f} us")

        print(
            f"95th percentile: "
            f"{np.percentile(compute, 95):.3f} us"
        )

        print(f"Maximum: {np.max(compute)} us")

        accelerated_hop_us = (
            HOP / FS
        ) * 1e6 / speed

        print(
            f"Requested-speed hop budget: "
            f"{accelerated_hop_us:.3f} us"
        )

        print(
            f"Worst compute utilisation: "
            f"{100 * np.max(compute) / accelerated_hop_us:.3f}%"
        )

    lag = result["lag_s"] * 1000

    if len(lag):

        print("\n--- Host Lag ---")

        print(f"Mean: {np.mean(lag):.3f} ms")
        print(f"Minimum: {np.min(lag):.3f} ms")
        print(f"Maximum: {np.max(lag):.3f} ms")
        print(f"First: {lag[0]:.3f} ms")
        print(f"Last: {lag[-1]:.3f} ms")

        print(
            f"Lag growth: "
            f"{lag[-1] - lag[0]:.3f} ms"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--port", required=True)

    parser.add_argument(
        "--speed",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=("probe", "full"),
        required=True,
    )

    parser.add_argument(
        "--preflight",
        action="store_true",
    )

    args = parser.parse_args()

    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("Speed must be finite and positive")

    port = args.port.upper()

    speed_text = format(args.speed, ".12g")

    expected = prepare_expected(args.mode)

    clean = load_clean_reference()

    preflight(expected, clean, args.speed)

    if args.preflight:
        return 0

    RUN_DIR.mkdir(exist_ok=True)

    stem = f"speed_{port}_{args.mode}_{speed_text}x"

    raw_path = RUN_DIR / f"{stem}_raw.npz"

    if raw_path.exists():
        print("Evidence already exists:", raw_path)
        return 1

    try:

        result, crc_result = capture(
            port,
            args.speed,
            expected,
            raw_path,
        )

        passed = verify(
            result,
            crc_result,
            expected,
            clean,
        )

        report_performance(
            result,
            expected,
            args.speed,
        )

    except Exception as error:

        print(
            "\nExperiment error:",
            type(error).__name__,
            str(error),
        )

        print("OVERALL RESULT: FAIL")

        return 1

    print("\n--- Final Result ---")

    if passed:
        print("OVERALL RESULT: PASS")
        return 0

    print("OVERALL RESULT: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())