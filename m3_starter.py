import sys
import numpy as np
from board_link import Board
from team_audio import get_clip

# usage: python3 m3_starter.py usb   or   python3 m3_starter.py com
PORTS = {"usb": "/dev/cu.usbmodem1101", "com": "/dev/cu.usbmodem5C372780361"}
which = sys.argv[1] if len(sys.argv) > 1 else "usb"
TEAM = 22

x = np.concatenate([get_clip(TEAM, i, fs=16000, antialias=True) for i in range(10)])   # 10 s
payload = np.round(x * 32767).astype("<i2").tobytes()

b = Board(PORTS[which])
r = b.stream(payload, fs=16000, fmt="i16", win=480, hop=320, nfft=512, mels=40,
             feat=True, store="none", speed=1)
b.close()

us, lag = r["compute_us"], r["lag_s"]
print(f"port: {which}")
print(f"frames expected: {r['expected_features']}   received: {len(r['features'])}   lost: {r['lost_features']}")
if len(us):
    print(f"compute_us: mean {us.mean():,.0f}   max {us.max():,}   (budget 20,000)  -> {us.mean() / 20000:.0f}x over")
    print("lag_s per frame:", np.round(lag, 2))
    if len(lag) > 1:
        print(f"lag grows by {np.mean(np.diff(lag)):.2f} s per frame")
print("board summary:", r["board"])