import sys
import numpy as np
from board_link import Board
from team_audio import get_clip
from m3_features import features

# usage: python3 m3_configs.py usb   or   python3 m3_configs.py com
PORTS = {"usb": "/dev/cu.usbmodem1101", "com": "/dev/cu.usbmodem5C372780361"}
which = sys.argv[1] if len(sys.argv) > 1 else "usb"
TEAM, FS, NFFT = 22, 16000, 512

CONFIGS = [   # name, win, hop, mels, mfcc
    ("A 30/20 ms, 40 mel ", 480, 320, 40, 0),
    ("B 25/10 ms, 40 mel ", 400, 160, 40, 0),
    ("C 30/20 ms, 13 MFCC", 480, 320, 40, 13),
    ("D 25/10 ms, 13 MFCC", 400, 160, 40, 13),
]

x = np.concatenate([get_clip(TEAM, i, fs=FS, antialias=True) for i in range(10)])   # 10 s
q = np.round(x * 32767).astype("<i2")
xq = q.astype(np.float64) / 32767                     # same quantised samples the board sees
secs = len(x) / FS

b = Board(PORTS[which])
print(f"port {which}, 10 s at speed=1\n")
print(f"{'setting':<21}{'frames':>9}{'compute us':>12}{'budget us':>11}{'used':>7}{'CPU/s':>7}"
      f"{'B/frame':>9}{'B/s back':>10}{'max diff dB':>13}{'max lag':>9}")
for name, win, hop, mels, mfcc in CONFIGS:
    r = b.stream(q.tobytes(), fs=FS, fmt="i16", win=win, hop=hop, nfft=NFFT, mels=mels, mfcc=mfcc,
                 feat=True, store="none", speed=1)
    F = r["features"]
    ref = features(xq, FS, win, hop, NFFT, mels, mfcc)[r["first_sample"] // hop]
    diff = np.abs(F - ref).max()
    us = r["compute_us"].mean()
    budget = hop / FS * 1e6                           # microseconds between frames
    per_frame = 13 + 8 + 4 * F.shape[1]               # framing + first_sample/compute_us + values
    fps = len(F) / secs
    print(f"{name:<21}{len(F):>4}/{r['expected_features']:<4}{us:>12,.0f}{budget:>11,.0f}"
          f"{us / budget * 100:>6.1f}%{us * fps / 1e4:>6.1f}%{per_frame:>9}{per_frame * fps:>10,.0f}"
          f"{diff:>13.5f}{r['lag_s'].max():>9.3f}")
b.close()
