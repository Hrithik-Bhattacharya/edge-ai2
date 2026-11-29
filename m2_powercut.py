"""Mission 2, Step 7: stream all 144 clips into PSRAM, SAVE to flash, check every CRC.
Run it, then unplug/replug the board and run:  python3 m2_powercut.py check
"""
import sys
import zlib
import numpy as np
from board_link import Board
from team_audio import clip_list, get_clip

PORT = "/dev/cu.usbmodem1101"     # USB. Use "/dev/cu.usbmodem5C372780361" if the cable is in COM.
TEAM = 22
SPEED = 1                         # README asks for real time (144 s). 4 = faster test; 0 overflows USB.


def as_int(c):
    """board_link may give the CRC as a number or as hex text; make both a number."""
    return c if isinstance(c, int) else int(str(c), 16)


def show(name, c, sent):
    c = as_int(c)
    print(f"{name:10s}: {c:08x}  {'OK' if c == sent else 'MISMATCH'}")


b = Board(PORT, timeout=30)       # long timeout: CRC of a 4.6 MB flash file takes a few seconds

# 1. all 144 clips, 16 kHz, anti-alias filter on, int16, S = 1
x = np.concatenate([get_clip(TEAM, cid, fs=16000, antialias=True) for cid, _ in clip_list(TEAM)])
payload = np.round(x * 32767).astype("<i2").tobytes()
sent_crc = zlib.crc32(payload)
print(f"payload: {len(payload):,} B ({len(x) / 16000:.0f} s), crc sent = {sent_crc:08x}")

if len(sys.argv) > 1 and sys.argv[1] == "check":
    # after unplug/replug: did the flash copy survive? did the PSRAM copy?
    cf, cp = b.crc("flash"), b.crc("psram")
    print(f"flash: n={cf['n']:,}")
    show("flash crc", cf["crc"], sent_crc)
    print(f"psram: n={cp['n']:,}")
    show("psram crc", cp["crc"], sent_crc)
    b.close()
    sys.exit()

# 2. stream into PSRAM
b.free()
print(f"streaming at speed={SPEED} ... (about {144 / SPEED:.0f} s)")
r = b.stream(payload, fs=16000, fmt="i16", feat=False, store="psram", speed=SPEED)
s = r["board"]
print("board:", {k: s[k] for k in ("why", "frames_ok", "seq_gaps", "bad_crc", "samples", "stored")})
print("packets sent:", r["packets_sent"], "+ 1 END  vs  frames_ok:", s["frames_ok"])

# 3. save to flash
sv = b.save()
print(f"SAVE: n={sv['n']:,}  time={int(sv['us']) / 1e6:.2f} s")

# 4. compare every CRC with what we sent
print()
print(f"sent crc  : {sent_crc:08x}")
show("SAVE crc", sv["crc"], sent_crc)
show("psram crc", b.crc("psram")["crc"], sent_crc)
show("flash crc", b.crc("flash")["crc"], sent_crc)
b.close()
print("\nNow UNPLUG the board, wait 5 s, plug it back in, then run:  python3 m2_powercut.py check")
