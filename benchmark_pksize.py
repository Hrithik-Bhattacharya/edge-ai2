
import numpy as np
from board_link import Board
from team_audio import get_clip

# ---------------- CONFIGURATION ----------------
TEAM = 22
CLIP_ID = 0
PORT = "/dev/cu.usbmodem5C372780361"
BAUD = 921600
FS = 16000
FMT = "i16"

PACKET_SIZES = [8, 64, 320, 1024]

# ---------------- LOAD AUDIO ----------------
x = get_clip(TEAM, CLIP_ID, fs=FS, antialias=True)
payload = np.round(x * 32767).astype("<i2").tobytes()

print("Clip:", CLIP_ID)
print("Samples:", len(x))
print("Payload bytes:", len(payload))

# ---------------- BENCHMARK ----------------
board = Board(PORT, baud=BAUD)
results = []

try:
    for packet_size in PACKET_SIZES:

        print("\n" + "=" * 45)
        print(f"Testing samples_per_packet = {packet_size}")

        try:
            result = board.stream(
                payload,
                fs=FS,
                fmt=FMT,
                scale=1.0,
                feat=False,
                store="none",
                speed=0,
                samples_per_packet=packet_size
            )

            summary = result["board"]

            throughput = (
                result["bytes_sent"] / result["send_seconds"]
                if result["send_seconds"] > 0 else 0
            )

            row = {
                "packet_size": packet_size,
                "packets": result["packets_sent"],
                "send_time": round(result["send_seconds"], 4),
                "throughput": round(throughput, 2),
                "samples": summary.get("samples"),
                "crc": summary.get("bad_crc"),
                "gaps": summary.get("seq_gaps")
            }

            results.append(row)

            print("Packets sent:", row["packets"])
            print("Send time:", row["send_time"], "seconds")
            print("Throughput:", row["throughput"], "B/s")
            print("Board rate:", round(result["bytes_sent"] / (summary["ms"] / 1000), 2), "B/s   board ms:", summary["ms"])
            print("Samples received:", row["samples"])
            print("CRC errors:", row["crc"])
            print("Sequence gaps:", row["gaps"])

        except Exception as e:
            print("TEST FAILED:", e)

finally:
    board.close()


# ---------------- FINAL RESULTS ----------------
print("\n" + "=" * 85)
print(f"FINAL PACKET BENCHMARK RESULTS\tBAUD={BAUD} COM={PORT}")
print("=" * 85)

print(
    f"{'PACKET SIZE':<15}"
    f"{'PACKETS':<12}"
    f"{'TIME (s)':<14}"
    f"{'THROUGHPUT':<18}"
    f"{'SAMPLES':<12}"
    f"{'CRC':<8}"
    f"{'GAPS'}"
)

for r in results:
    print(
        f"{r['packet_size']:<15}"
        f"{r['packets']:<12}"
        f"{r['send_time']:<14}"
        f"{r['throughput']:<18}"
        f"{str(r['samples']):<12}"
        f"{str(r['crc']):<8}"
        f"{r['gaps']}"
    )
