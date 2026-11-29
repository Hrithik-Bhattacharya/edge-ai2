import numpy as np
from team_audio import get_clip

TEAM = 22


def quantise(x, b, S):
    """float audio -> integers with b bits and scale S (README formula)."""
    qmax = 2 ** (b - 1) - 1                      # 32767 for int16, 127 for int8
    q = np.round(x / S * qmax)                   # scale and round to the nearest step
    q = np.clip(q, -2 ** (b - 1), qmax)          # anything louder than S is clipped
    return q.astype(np.int16 if b == 16 else np.int8)


def dequantise(q, b, S):
    """integers -> float audio again (what the board reconstructs)."""
    return q.astype(np.float32) * S / (2 ** (b - 1) - 1)


def pack(q):
    """integers -> little-endian bytes to send over the wire."""
    if q.dtype == np.int16:
        return q.astype("<i2").tobytes()
    return q.astype(np.int8).tobytes()


def unpack(data, b):
    """bytes -> integers again."""
    return np.frombuffer(data, dtype="<i2" if b == 16 else np.int8)


def sqnr(x, xhat):
    """signal power / quantisation error power, in dB."""
    err = x - xhat
    return 10 * np.log10(np.mean(x ** 2) / np.mean(err ** 2))


if __name__ == "__main__":
    clips = {0: "word 'on'", 120: "silence"}
    settings = [(16, 1.0), (8, 1.0), (8, 0.8), (8, 0.5), (8, 0.25), (8, 0.1)]

    print(f"{'clip':<12}{'bits':<6}{'S':<7}{'SQNR (dB)':<12}{'clipped':<9}{'peak |x|':<9}{'pack ok'}")
    for cid, name in clips.items():
        x = get_clip(TEAM, cid, fs=16000, antialias=True)
        for b, S in settings:
            q = quantise(x, b, S)
            ok = np.array_equal(unpack(pack(q), b), q)      # round-trip test
            xhat = dequantise(q, b, S)
            clipped = int(np.sum(np.abs(x) > S))
            print(f"{name:<12}{b:<6}{S:<7}{sqnr(x, xhat):<12.1f}{clipped:<9}{np.max(np.abs(x)):<9.3f}{ok}")
        print()