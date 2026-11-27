
import numpy as np
from board_link import Board
from team_audio import clip_list, get_clip

TEAM = 22
PORT = "/dev/cu.usbmodem1101"
BAUD = 2000000

clips = clip_list(TEAM)
clip_id, label = clips[0]

x = get_clip(TEAM, clip_id, fs=16000, antialias=True)

# Convert float32 audio to int16
payload = np.round(x * 32767).astype("<i2").tobytes()

print("Clip:", clip_id)
print("Label:", label)
print("Samples:", len(x))
print("Payload bytes:", len(payload))

# Connect and stream
board = Board(PORT, baud=921600)


try:
    result = board.stream(
        payload,
        fs=16000,
        fmt="i16",
        scale=1.0,
        feat=False,
        store="none",
        speed=0,
        samples_per_packet=320
    )

    print("\n--- BENCHMARK RESULT ---")
    print("Bytes sent:", result["bytes_sent"])
    print("Packets sent:", result["packets_sent"])
    print("Send time:", result["send_seconds"], "seconds")

    if result["send_seconds"] > 0:
        throughput = result["bytes_sent"] / result["send_seconds"]
        print("Board rate:", round(result["bytes_sent"] / (result["board"]["ms"] / 1000), 2), "bytes/second")
        print("Throughput:", round(throughput, 2), "bytes/second")

    print("Board summary:", result["board"])

finally:
    board.close()
