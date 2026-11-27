import sys
import numpy as np
from board_link import Board
from team_audio import get_clip
from m3_features import features

# usage: python3 m3_check.py usb   or   python3 m3_check.py com
PORTS = {"usb": "/dev/cu.usbmodem1101", "com": "/dev/cu.usbmodem5C372780361"}
which = sys.argv[1] if len(sys.argv) > 1 else "usb"
TEAM, FS, WIN, HOP, NFFT, MELS = 22, 16000, 480, 320, 512, 40

x = np.concatenate([get_clip(TEAM, i, fs=FS, antialias=True) for i in range(10)])   # 10 s
q = np.round(x * 32767).astype("<i2")                 # int16, S = 1 (what we send)
xq = q.astype(np.float64) / 32767                     # the SAME quantised samples the board sees

b = Board(PORTS[which])
r = b.stream(q.tobytes(), fs=FS, fmt="i16", win=WIN, hop=HOP, nfft=NFFT, mels=MELS,
             feat=True, store="none", speed=1)
b.close()

ref = features(xq, FS, WIN, HOP, NFFT, MELS)           # NumPy on the same samples
idx = r["first_sample"] // HOP                         # line up each board frame with its NumPy frame
diff = np.abs(r["features"] - ref[idx])

us, lag = r["compute_us"], r["lag_s"]
print(f"port {which}: frames expected {r['expected_features']}, received {len(idx)}, lost {r['lost_features']}")
print(f"compute_us: mean {us.mean():,.0f}  max {us.max():,}   budget 20,000  ({us.mean() / 20000 * 100:.1f} % used)")
print(f"speed-up vs starter (1,860,000 us): {1860000 / us.mean():,.0f}x")
print(f"lag_s: first {lag[0]:.3f}  last {lag[-1]:.3f}  max {lag.max():.3f} s")
print(f"board vs NumPy: max diff {diff.max():.5f} dB   mean {diff.mean():.6f} dB   (limit 0.05)  ->",
      "PASS" if diff.max() <= 0.05 else "FAIL")
worst = np.unravel_index(diff.argmax(), diff.shape)
print(f"worst at frame {idx[worst[0]]}, band {worst[1]}: board {r['features'][worst]:.3f}  numpy {ref[idx][worst]:.3f} dB")
print("board summary:", r["board"])