
from board_link import Board
from team_audio import get_clip
import numpy as np

TEAM = 22
CLIP_ID = 0
PORT = "/dev/cu.usbmodem1101"
BAUD = 921600

FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
MFCC = 0

x = get_clip(TEAM, CLIP_ID, fs=FS, antialias=True)
payload = np.round(x * 32767).astype("<i2").tobytes()

print("Clip:", CLIP_ID)
print("Samples:", len(x))
print("Payload bytes:", len(payload))

board = Board(PORT, baud=BAUD)

try:
    result = board.stream(
        payload,
        fs=FS,
        fmt="i16",
        scale=1.0,
        win=WIN,
        hop=HOP,
        nfft=NFFT,
        mels=MELS,
        mfcc=MFCC,
        feat=True,
        store="none",
        speed=1,
        samples_per_packet=320
    )

    features = result["features"]
    summary = result["board"]

    expected = result["expected_features"]
    received = len(features)

    # One F frame: 9-byte header + 168-byte payload + 4-byte CRC
    frame_bytes = 9 + 8 + 4 * MELS + 4
    feature_bytes = received * frame_bytes

    duration = result["audio_seconds"]
    rate = feature_bytes / duration if duration else 0

    print("\n========== FEATURE BENCHMARK ==========")
    print("Expected feature frames:", expected)
    print("Received feature frames:", received)
    print("Lost feature frames:", result["lost_features"])
    print("Feature dimensions:", features.shape)
    print("Estimated feature bytes:", feature_bytes)
    print("Feature return rate:", round(rate, 2), "B/s")

    print("\n========== RECEIVE DIAGNOSTICS ==========")
    print("Frame numbers:", result["frame_numbers"])
    print("Bad return CRC:", result["bad_crc_back"])
    print("READY response:", result["ready"])
    print("Board summary:", summary)

    if result["compute_us"].size:
        print("\n========== BOARD COMPUTATION ==========")
        print("Maximum compute time:", np.max(result["compute_us"]), "us")
        print("Average compute time:", round(np.mean(result["compute_us"]), 2), "us")
    else:
        print("\nNo computation timing data received.")

finally:
    board.close()
