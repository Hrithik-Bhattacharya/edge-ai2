import numpy as np
import zlib
from pathlib import Path
from team_audio import clip_list, get_clip
from m2_quant import quantise, pack, unpack
from board_link import Board

# Audio settings
TEAM = 22
FS = 16000
ANTIALIAS = True

# Communication settings
PORT = "COM9"
BAUD = 921600
SPEED = 1.0

# Quantisation settings
FMT = "i16"
BITS = 16
SCALE = 1.0

# Packet settings
SAMPLES_PER_PACKET = 320

# Feature extraction settings
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
MFCC = 0

# SECTION 1: Generate audio

clips = clip_list(TEAM)
audio_clips = []

for clip_id, label in clips:
    clip = get_clip(
        TEAM,
        clip_id,
        fs=FS,
        antialias=ANTIALIAS
    )
    audio_clips.append(clip)

audio = np.concatenate(audio_clips)

print("Number of clips:", len(clips))
print("Individual clip lengths:", set(len(c) for c in audio_clips))
print("Audio shape:", audio.shape)
print("Audio dtype:", audio.dtype)

assert len(clips) == 144, "Incorrect number of clips"
assert all(len(c) == FS for c in audio_clips), "Incorrect clip length"
assert audio.shape == (2304000,), "Incorrect total sample count"
assert audio.dtype == np.float32, "Incorrect audio dtype"

print("Audio generation verification: PASSED")

# SECTION 2: Quantisation, packing and host CRC

q = quantise(audio, BITS, SCALE)

payload = pack(q)
decoded = unpack(payload, BITS)
host_crc = zlib.crc32(payload)

print("\n--- Quantisation and Packing ---")
print("Quantised array shape:", q.shape)
print("Quantised array dtype:", q.dtype)
print("Payload length:", len(payload), "bytes")
print("Packing verification:", np.array_equal(decoded, q))
print(f"Host CRC32: {host_crc:08x}")

assert q.shape == audio.shape, "Quantised shape mismatch"
assert q.dtype == np.int16, "Incorrect quantised dtype"
assert len(payload) == 4608000, "Incorrect payload length"
assert np.array_equal(decoded, q), "Packing mismatch"

print("Quantisation and packing verification: PASSED")

# SECTION 3: Serial streaming

def capture_stream(payload, host_crc):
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
    print("Payload bytes:", len(payload))

    b = Board(PORT, baud=BAUD)

    try:
        print("\n--- Board Information ---")
        print(b.info())

        print("\n--- Starting Stream ---")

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
            skip=()
        )

        # SECTION 4: Raw capture and loss verification

        Path("mission4_runs").mkdir(exist_ok=True)

        np.savez_compressed(
            "mission4_runs/clean_com9_raw.npz",
            features=result["features"],
            first_sample=result["first_sample"],
            frame_numbers=result["frame_numbers"],
            compute_us=result["compute_us"],
            lag_s=result["lag_s"]
        )

        print("\nRaw capture saved successfully.")

        board = result["board"]
        features = result["features"]
        first_sample = result["first_sample"]
        frame_numbers = result["frame_numbers"]
        compute_us = result["compute_us"]

        print("\n--- Board Summary ---")
        print(board)

        print("\n--- Host Summary ---")

        for key in [
            "packets_sent",
            "bytes_sent",
            "send_seconds",
            "expected_features",
            "lost_features",
            "bad_crc_back"
        ]:
            print(f"{key}: {result[key]}")

        print("Feature shape:", features.shape)

        if first_sample.size > 0:
            print("First sample index:", first_sample[0])
            print("Last sample index:", first_sample[-1])

        if compute_us.size > 0:
            print(f"Mean compute time: {compute_us.mean():.2f} us/frame")
            print(f"Maximum compute time: {compute_us.max():.2f} us/frame")
        else:
            print("No compute timing data received.")

        # Compare observed results with predictions

        checks = {
            "Host packets": result["packets_sent"] == 7200,
            "Host bytes": result["bytes_sent"] == 4608000,
            "Expected features": result["expected_features"] == 7199,
            "Feature shape": features.shape == (7199, 40),
            "Frame numbers": np.array_equal(
                frame_numbers, np.arange(7199)
            ),
            "Sample indices": np.array_equal(
                first_sample, np.arange(7199) * HOP
            ),
            "Lost features": result["lost_features"] == 0,
            "Return CRC errors": result["bad_crc_back"] == 0
        }

        if board is None:
            print("ERROR: Board summary is missing.")
            checks["Board summary received"] = False
        else:
            checks.update({
                "Board frames": board.get("frames_ok") == 7201,
                "Stored bytes": board.get("stored") == 4608000,
                "Received samples": board.get("samples") == 2304000,
                "Board features": board.get("features") == 7199,
                "Completion reason": board.get("why") == "end"
            })

            for key in [
                "seq_gaps",
                "bad_crc",
                "bad_len",
                "dup",
                "uart_errors",
                "store_full"
            ]:
                checks[key] = board.get(key) == 0

        print("\n--- Integrity Checks ---")

        for name, passed in checks.items():
            print(f"{name}: {'PASS' if passed else 'FAIL'}")

        failed_checks = [
            name for name, passed in checks.items()
            if not passed
        ]

        if failed_checks:
            print("\nFailed checks:", failed_checks)
        else:
            print("\nAll count and index checks PASSED.")

        # SECTION 5: PSRAM CRC verification

        print("\n--- PSRAM CRC Verification ---")

        crc_result = b.crc("psram")

        board_bytes = crc_result.get("n")
        board_crc = crc_result.get("crc")

        print("Host payload length:", len(payload), "bytes")
        print("Board stored length:", board_bytes, "bytes")
        print(f"Host CRC32: {host_crc:08x}")

        if board_crc is not None:
            print(f"Board CRC32: {board_crc:08x}")
        else:
            print("Board CRC32: Missing")

        if board_bytes is None or board_crc is None:
            print("Incomplete CRC response:", crc_result)

        length_match = board_bytes == len(payload)
        crc_match = board_crc == host_crc

        print(f"Byte length check: {'PASS' if length_match else 'FAIL'}")
        print(f"CRC check: {'PASS' if crc_match else 'FAIL'}")

        checks["PSRAM byte length"] = length_match
        checks["PSRAM CRC"] = crc_match

        print("\n--- Final Experiment Result ---")

        if all(checks.values()):
            print("OVERALL RESULT: PASS")
        else:
            print("OVERALL RESULT: FAIL")
            print("Failed checks:", [
                name for name, passed in checks.items()
                if not passed
            ])

        return result

    finally:
        b.close()

if __name__ == "__main__":
    capture_stream(payload, host_crc)