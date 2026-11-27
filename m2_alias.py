import numpy as np
import matplotlib.pyplot as plt
from team_audio import get_clip

TEAM, CLIP = 22, 120        # clip 120 = silence: only room noise, 50 Hz hum and the whine
WHINE = 6527.3              # team 22's power-supply whine (from team_audio.py)


def spectrum(x, fs):
    f = np.fft.rfftfreq(len(x), 1 / fs)                 # frequency of each FFT bin
    dB = 20 * np.log10(np.abs(np.fft.rfft(x)) + 1e-12)  # magnitude in dB
    return f, dB


cases = [
    (48000, False, "48 kHz (true spectrum)"),
    (8000, False, "8 kHz, NO anti-alias filter"),
    (8000, True, "8 kHz, WITH anti-alias filter"),
]

fig, axes = plt.subplots(3, 1, figsize=(9, 8))
for ax, (fs, aa, title) in zip(axes, cases):
    x = get_clip(TEAM, CLIP, fs=fs, antialias=aa)
    f, dB = spectrum(x, fs)
    ax.plot(f, dB, lw=0.7)
    ax.set_title(title)
    ax.set_ylabel("dB")
    ax.set_xlim(0, fs / 2)

    # where does the whine show up? |f - nearest multiple of fs|
    alias = abs(WHINE - round(WHINE / fs) * fs)
    ax.axvline(alias, color="r", ls="--", lw=1)
    ax.text(alias, ax.get_ylim()[1] - 10, f" {alias:.0f} Hz", color="r")

    # report the biggest peak above 200 Hz (skips the 50 Hz hum)
    m = f > 200
    print(f"{title:32s} biggest peak at {f[m][np.argmax(dB[m])]:7.1f} Hz, {dB[m].max():.1f} dB")

axes[-1].set_xlabel("Frequency (Hz)")
plt.tight_layout()
plt.savefig("m2_alias.png", dpi=150)
plt.show()
