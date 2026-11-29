
import numpy as np
from board_link import Board
from team_audio import get_clip

# ---------------- CONFIGURATION ----------------
TEAM = 22
CLIP_ID = 0
PORT = "/dev/cu.usbmodem1101"
BAUD = 2000000
SAMPLES_PER_PACKET = 320

# Format: (sampling rate, data format)
CONFIGS = [
    (16000, "f32"),
    (16000, "i16"),
    (16000, "i8"),
    (8000, "i16"),
    (8000, "i8"),
]

# ---------------- LOAD AUDIO ----------------
audio = {}

for fs in (16000, 8000):
    audio[fs] = get_clip(
        TEAM, CLIP_ID, fs=fs, antialias=True
    )

# ---------------- CONVERSIONS ----------------
def make_payload(x, fmt):
    if fmt == "f32":
        return x.astype("<f4").tobytes()

    if fmt == "i16":
        return np.round(x * 32767).astype("<i2").tobytes()

    if fmt == "i8":
        return np.round(x * 127).astype("i1").tobytes()

    raise ValueError(f"Unsupported format: {fmt}")


# ---------------- BENCHMARK ----------------
board = Board(PORT, baud=921600)

results = []

try:
    for fs, fmt in CONFIGS:
        x = audio[fs]
        payload = make_payload(x, fmt)

        print("\n" + "=" * 45)
        print(f"TEST: {fs} Hz | {fmt.upper()}")
        print("Samples:", len(x))
        print("Payload bytes:", len(payload))

        try:
            result = board.stream(
                payload,
                fs=fs,
                fmt=fmt,
                scale=1.0,
                feat=False,
                store="none",
                speed=1,
                samples_per_packet=SAMPLES_PER_PACKET
            )

            summary = result["board"]

            throughput = (
                result["bytes_sent"] / result["send_seconds"]
                if result["send_seconds"] > 0 else 0
            )

            required = fs * {
                "f32": 4,
                "i16": 2,
                "i8": 1
            }[fmt]

            passed = (
                summary.get("samples") == len(x)
                and summary.get("bad_crc", 0) == 0
                and summary.get("seq_gaps", 0) == 0
            )

            print("Required bandwidth:", required, "B/s")
            print("Measured throughput:", round(throughput, 2), "B/s")
            print("Board time:", summary.get("ms"), "ms  (real time = about 1000 ms)")
            print("Send time:", round(result["send_seconds"], 4), "s")
            print("Samples received:", summary.get("samples"))
            print("CRC errors:", summary.get("bad_crc"))
            print("Sequence gaps:", summary.get("seq_gaps"))
            print("Status:", "PASS" if passed else "CHECK")

            results.append({
                "fs": fs,
                "fmt": fmt,
                "required": required,
                "throughput": round(throughput, 2),
                "samples": summary.get("samples"),
                "crc": summary.get("bad_crc"),
                "gaps": summary.get("seq_gaps"),
                "status": "PASS" if passed else "CHECK"
            })

        except Exception as e:
            print("TEST FAILED:", e)
            results.append({
                "fs": fs,
                "fmt": fmt,
                "required": fs * {"f32": 4, "i16": 2, "i8": 1}[fmt],
                "throughput": 0,
                "samples": "-",
                "crc": "-",
                "gaps": "-",
                "status": "FAILED"
            })

finally:
    board.close()


# ---------------- FINAL TABLE ----------------
print("\n\n" + "=" * 85)
print(f"FINAL BENCHMARK RESULTS\t BAUD={BAUD} COM={PORT}")
print("=" * 85)

print(
    f"{'FS':<9}{'FORMAT':<10}{'REQUIRED':<15}"
    f"{'MEASURED':<17}{'SAMPLES':<12}{'CRC':<8}{'GAPS':<8}{'STATUS'}"
)

for r in results:
    print(
        f"{r['fs']:<9}{r['fmt']:<10}{r['required']:<15}"
        f"{r['throughput']:<17}{str(r['samples']):<12}"
        f"{str(r['crc']):<8}{str(r['gaps']):<8}{r['status']}"
    )
