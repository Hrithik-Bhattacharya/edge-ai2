import matplotlib.pyplot as plt

# Measured on the board (Mission 1, 16 kHz int16, 32,000 bytes, speed=0)
bauds    = [115200, 921600, 2000000]        # COM baud rates we tested
com_rate = [11396, 90652, 194728]           # COM board rate, average of runs (B/s)
usb_rate = 219178                           # USB board rate (B/s); baud has no effect on USB
ceiling  = [b / 10 for b in bauds]          # UART theory: 10 bits per byte (start + 8 data + stop)
need     = 32000                            # 16 kHz int16 real-time need (16000 samples x 2 bytes)

plt.figure(figsize=(8, 5))

plt.plot(bauds, com_rate, "o-", color="tab:blue", label="COM (USB-UART bridge), measured")
plt.plot(bauds, ceiling, "k--", label="baud / 10 (UART ceiling)")
plt.axhline(usb_rate, color="tab:green", label="USB (native CDC), measured - same at any baud")
plt.axhline(need, color="tab:red", linestyle=":", label="16 kHz int16 real-time need (32,000 B/s)")

# write the value next to each COM point
for b, r in zip(bauds, com_rate):
    plt.annotate(f"{r:,} B/s", (b, r), textcoords="offset points", xytext=(8, -12))

plt.xscale("log")                           # bauds span 115k to 2M, so use log axes
plt.yscale("log")
plt.xlabel("Baud rate")
plt.ylabel("Bytes per second (timed by the board)")
plt.title("Mission 1: link speed vs baud, COM vs USB")
plt.grid(True, which="both", alpha=0.3)
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()

plt.savefig("m1_baud.png", dpi=150)
plt.show()