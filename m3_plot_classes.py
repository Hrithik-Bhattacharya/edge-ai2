import numpy as np
import matplotlib.pyplot as plt
from team_audio import CLASSES, get_clip
from m3_features import features

TEAM = 22
FS, WIN, HOP, NFFT, MELS = 16000, 480, 320, 512, 40

fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
for c, (ax, label) in enumerate(zip(axes.flat, CLASSES)):
    clip_id = c * 24                                   # first clip of each class
    x = get_clip(TEAM, clip_id, fs=FS, antialias=True)
    F = features(x, FS, WIN, HOP, NFFT, MELS)          # (49 frames, 40 bands)
    t = np.arange(F.shape[0]) * HOP / FS               # frame start time in seconds
    im = ax.imshow(F.T, origin="lower", aspect="auto", cmap="magma",
                   vmin=-70, vmax=5,                   # same colour scale for every class
                   extent=[t[0], t[-1] + WIN / FS, 0, MELS])
    ax.set_title(f"{label}  (clip {clip_id})")
    print(f"{label:9s} clip {clip_id:3d}: mean {F.mean():6.1f} dB, max {F.max():5.1f} dB")

for ax in axes[1]:
    ax.set_xlabel("Time (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("Mel band")
fig.colorbar(im, ax=axes, label="dB", shrink=0.8)
fig.suptitle("Log-mel features, one clip per class (16 kHz, win 30 ms, hop 20 ms, 40 mels)")
plt.savefig("m3_classes.png", dpi=150, bbox_inches="tight")
plt.show()