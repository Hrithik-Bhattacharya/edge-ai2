import sys
import numpy as np
from board_link import Board
from team_audio import get_clip

# usage: python3 m3_speed.py usb   or   python3 m3_speed.py com
PORTS = {"usb": "/dev/cu.usbmodem1101", "com": "/dev/cu.usbmodem5C372780361"}
which = sys.argv[1] if len(sys.argv) > 1 else "usb"
SPEEDS = {"usb": [1, 2, 4, 5, 6, 7, 8, 10], "com": [1, 2, 2.5, 2.7, 2.9, 3.2, 4]}[which]
TEAM = 22

x = np.concatenate([get_clip(TEAM, i, fs=16000, antialias=True) for i in range(10)])   # 10 s
payload = np.round(x * 32767).astype("<i2").tobytes()
N = len(x)

b = Board(PORTS[which])
print(f"port {which}, 10 s of 16 kHz int16 ({len(payload):,} B)\n")
print(f"{'feat':<5}{'asked':>6}{'got':>7}{'samples':>9}{'frames_ok':>11}{'gaps':>6}{'crc':>5}"
      f"{'feats':>9}{'max lag':>9}  result")
for feat in (False, True):
    for sp in SPEEDS:
        try:
            r = b.stream(payload, fs=16000, fmt="i16", feat=feat, store="none", speed=sp)
        except Exception as e:
            print(f"{str(feat):<5}{sp:>6}   ERROR {e}  -> press RST and rerun")
            break
        s = r["board"] or {}
        got = 10 / (s.get("ms", 1) / 1000)                       # achieved speed from the board's clock
        feats = f"{len(r['features'])}/{r['expected_features']}" if feat else "-"
        lag = f"{r['lag_s'].max():.3f}" if feat and len(r["lag_s"]) else "-"
        ok = (s.get("samples") == N and s.get("frames_ok") == r["packets_sent"] + 1
              and s.get("seq_gaps") == 0 and s.get("bad_crc") == 0
              and (not feat or len(r["features"]) == r["expected_features"]))
        print(f"{str(feat):<5}{sp:>6}{got:>6.2f}x{s.get('samples', 0):>9}{s.get('frames_ok', 0):>11}"
              f"{s.get('seq_gaps', 0):>6}{s.get('bad_crc', 0):>5}{feats:>9}{lag:>9}  "
              f"{'OK' if ok else 'LOSS'}")
        if not ok:
            break                                                 # stop at the first loss
    print()
b.close()