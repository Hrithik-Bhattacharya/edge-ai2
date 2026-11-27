import numpy as np


def mel_matrix(fs, nfft, mels):
    """HTK mel triangles, 20 Hz .. fs/2, built exactly like features.h."""
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    m0, m1 = hz2mel(20.0), hz2mel(fs / 2.0)
    edge = mel2hz(m0 + (m1 - m0) * np.arange(mels + 2) / (mels + 1))   # mels+2 edges in Hz
    nb = nfft // 2 + 1
    f = np.arange(nb) * fs / nfft                                       # frequency of each FFT bin
    W = np.zeros((mels, nb))
    for m in range(mels):
        lo, ce, hi = edge[m], edge[m + 1], edge[m + 2]
        up = (f > lo) & (f <= ce)                                       # rising side (same < and <= as the board)
        dn = (f > ce) & (f < hi)                                        # falling side
        W[m, up] = (f[up] - lo) / (ce - lo)
        W[m, dn] = (hi - f[dn]) / (hi - ce)
    return W


def dct_matrix(mfcc, mels):
    """Orthonormal DCT-II, first `mfcc` rows (same as features.h)."""
    q = np.arange(mfcc)[:, None]
    m = np.arange(mels)[None, :]
    D = np.cos(np.pi * q * (2 * m + 1) / (2.0 * mels))
    D[0] *= np.sqrt(1.0 / mels)
    D[1:] *= np.sqrt(2.0 / mels)
    return D


def features(x, fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0):
    """Log-mel (or MFCC) features of signal x. Returns (frames x mels) or (frames x mfcc)."""
    x = np.asarray(x, dtype=np.float64)
    n_frames = 1 + (len(x) - win) // hop                                # 1. whole frames only
    if n_frames < 1:
        return np.zeros((0, mfcc or mels))
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(win)                                   # 2. Hann window
    P = np.abs(np.fft.rfft(frames, nfft)) ** 2 / nfft                   # 3. zero-pad, |X|^2 / nfft
    bands = P @ mel_matrix(fs, nfft, mels).T                            # 4. mel triangles
    logmel = 10 * np.log10(np.maximum(bands, 1e-10))                    # 5. log
    if mfcc:
        return logmel @ dct_matrix(mfcc, mels).T                        # 6. MFCC (optional)
    return logmel


if __name__ == "__main__":
    from team_audio import get_clip
    x = get_clip(22, 0, fs=16000, antialias=True)
    F = features(x)
    print("log-mel shape:", F.shape, "(expect 49 x 40)")
    print("range:", round(F.min(), 1), "to", round(F.max(), 1), "dB")
    print("MFCC shape:", features(x, mfcc=13).shape, "(expect 49 x 13)")
    