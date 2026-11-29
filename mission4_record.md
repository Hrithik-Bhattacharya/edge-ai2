# Mission 4 — Nothing lost

## Aim

Verify the complete real-time Team 22 stream, account for packet loss, and produce a labelled feature dataset with original sample positions.

## Background

Sequence numbers detect missing packets. CRCs detect damaged packets. The clean run establishes the expected input and feature counts with the original firmware.

## Prediction

144 one-second clips at 16 kHz contain 2,304,000 samples and 4,608,000 bytes as int16. At 320 samples per packet the host sends 7,200 data packets and one END. A 480-sample window and 320-sample hop yield 7,199 whole windows. Later dataset construction excludes 143 clip-boundary windows, leaving 7,056 rows, or 1,176 per class in a clean run.

At runtime, COM/UART at 921,600 baud with 8N1 can carry 92,160 bytes/s per direction in theory. The predicted upload during steady streaming is 32,650 bytes/s, including data framing, with one extra 13-byte END. Expected feature return traffic is approximately 9,050 bytes/s plus the summary. These are wire-budget predictions.

### Task 3 — Intentional skips on the original firmware

Under the clean baseline settings with `skip=(10, 11, 200)`, predict 7,197 data packets sent, 7,198 accepted including END, and three sequence gaps if the link adds no loss. The skipped packets remove 960 samples and 1,920 bytes. Predict 2,303,040 received samples and 4,606,080 stored bytes. The original firmware is expected to return 7,196 features from the compacted input. The laptop expects 7,199 from the full payload and will report a deficit of three. Two returned windows are predicted to splice samples across gaps, leaving 7,194 valid original-grid windows. After the first gap, intact windows are expected to be timestamped 640 samples early, and after the second, 960 samples early. The board's gap counter reports a total. The experiment will use the known skip list and comparison with the clean baseline to verify the locations.

The corrected-run prediction was 7,194 features for the skip run and 7,199 for the clean regression. For the skip run, five original-grid windows intersect the missing audio, at starts 2,880, 3,200, 3,520, 63,680 and 64,000. Packet counts and PSRAM CRC were expected to match the corresponding original runs.

## Method

For Task 4 the UART wire-budget prediction was 2.823× at 921,600 baud. UART 8N1 carries 92,160 wire bytes/s. At 1× the upstream uses 50 packets/s of 640 audio bytes plus 13 framing bytes, or 32,650 B/s, with another 13 bytes for END once per run.

Build from `mahek` at `c950615` with Espressif core 3.3.12. Arduino Tools settings reported by Mahek were ESP32S3 Dev Module, USB CDC On Boot Enabled, CPU Frequency 240 MHz, Flash Size 16 MB, Partition Scheme `16M Flash (2MB APP/12.5MB FATFS)`, OPI PSRAM, Upload Mode `UART0 / Hardware CDC`, USB Mode `Hardware CDC and JTAG`, and Upload Speed 921600. Compilation and upload succeeded via COM9.

For the clean baseline, use COM9 at the sketch's runtime UART default of 921,600 baud. Use Team 22, 16 kHz, anti-aliasing enabled, little-endian int16, scale 1, 320 samples per packet, 480-sample window, 320-sample hop, 512-point FFT, 40 mel bands, no MFCCs, PSRAM storage, features enabled, speed 1.0, and an empty skip list.

For Task 3, the team added `spp=<samples_per_packet>` to the host's STREAM text command. The receiver validates the packet size and derives each packet's original start as sequence ID times nominal samples per packet. It checks DATA and END before accepting them, uses a zero-based expected sequence to count leading and internal gaps, and uses a valid END to count trailing gaps. It rejects malformed lengths, data after a short final packet and out-of-range source positions or packet counts. At a discontinuity it discards the partial feature buffer and resumes on the original hop grid at the first eligible complete window. The binary frame layout, CRC coverage, optimized feature calculation, PSRAM append and SAVE behavior are unchanged. Return IDs count emitted frames independently of the original timestamps.

The team ran `python -B -u .\m4_corrected.py skip` and `python -B -u .\m4_corrected.py clean` separately on COM9 with the corrected build. It retained the original baseline settings and recorded both transcripts and raw captures separately.

## Observations

Mahek reported program storage of 392,444 bytes (18%) and global variables of 33,416 bytes (10%). Windows identified COM9 as USB-Enhanced-SERIAL CH343, the UART bridge. Native USB identification is pending.

Reported output of `python -B board_link.py --port COM9 info` before streaming:

```text
cpu_mhz               240
heap_free         296,044
heap_largest      241,652
psram_size      8,388,608
psram_free      8,350,688
psram_largest   8,257,524
flash_chip     16,777,216
fs_total       12,451,840
fs_used             8,192
stored                  0
where                none
```

### Task 2 — Clean real-time COM9 run

The team ran `python -B -u .\m4_clean.py 2>&1 | Tee-Object -FilePath .\mission4_runs\clean_com9.log` from the repository root. The original evidence is [the console transcript](mission4_runs/clean_com9.log) and [the raw NumPy archive](mission4_runs/clean_com9_raw.npz).

| Check | Predicted | Observed |
|---|---:|---:|
| Host data packets | 7,200 | 7,200 |
| Board accepted frames including END | 7,201 | 7,201 |
| Board samples received | 2,304,000 | 2,304,000 |
| Host audio bytes / PSRAM bytes | 4,608,000 / 4,608,000 | 4,608,000 / 4,608,000 |
| Host expected / board emitted / host received features | 7,199 / 7,199 / 7,199 | 7,199 / 7,199 / 7,199 |
| Sequence gaps, bad input CRC, bad length, duplicates, UART errors, storage-full events | 0 each | 0 each |
| Missing features / bad return CRC | 0 / 0 | 0 / 0 |
| Board completion reason | `end` | `end` |
| PSRAM CRC32 | `e722fbf2` (host payload) | `e722fbf2` (board) |
| Host send time | about 144 s | 144.007577 s |

The board reported 143.993 s from first observed input to acceptance of END. The host and board use different timing boundaries. The board summary reported integer mean compute time 765 µs and maximum 823 µs.

The archive was independently reopened with pickle loading disabled. It contains exactly the five expected arrays. Every value is finite.

| Array | Shape | Dtype | Verification |
|---|---|---|---|
| `features` | `(7199, 40)` | `float32` | Values span −70.6883 to 3.9963 dB |
| `frame_numbers` | `(7199,)` | `int64` | Exactly 0–7,198 in order |
| `first_sample` | `(7199,)` | `int64` | Exactly 0–2,303,360 in 320-sample steps |
| `compute_us` | `(7199,)` | `int64` | Min 759, mean 765.10, median 766, p95 768, max 823 µs |
| `lag_s` | `(7199,)` | `float64` | Min 20.211, mean 20.622, median 20.637, p95 20.889, max 23.047 ms |

The saved lag was 20.733 ms on the first frame and 21.002 ms on the last. Independent regeneration of the team payload reproduced the 4,608,000-byte length and CRC32 `e722fbf2`.

### Task 3 — Intentional skips on the original firmware

The team ran `python -B -u .\m4_skip.py` on COM9 with `skip=(10, 11, 200)` and all other baseline settings retained. Evidence is in [the original-firmware transcript](mission4_runs/skip_com9_original.log) and [the raw capture](mission4_runs/skip_com9_original_raw.npz).

The host sent 7,197 data packets in 144.007091 s. The board ended normally and accepted 7,198 frames including END, counted three sequence gaps, received 2,303,040 samples, and stored 4,606,080 bytes in PSRAM. The stored CRC32 was `eae85756`, matching the predicted compacted payload. Board bad CRC, bad length, duplicate, UART error, and storage-full counters were zero. The host received all 7,196 emitted features with no bad return CRC. The host's deficit of three is relative to its 7,199-window full-stream prediction. Mean computation was 765.08 µs/frame and the maximum was 824 µs.

Independent archive inspection found five finite arrays. `features` is `(7196, 40)` `float32`. `frame_numbers`, `first_sample`, and `compute_us` are `(7196,)` `int64`, and `lag_s` is `(7196,)` `float64`. Return IDs are exactly 0–7,195 and reported sample starts are 0–2,302,400 in steps of 320. Mapping these starts through the retained sample positions identified splices in return rows 9 and 197, reported at 2,880 and 63,040. Their original endpoints were 2,880–3,999 and 63,680–64,479 respectively. All 7,194 intact rows exactly matched the original-position clean reference, with mean and maximum absolute differences of 0 dB.

| Original start minus reported start | Intact rows | Mean skip minus clean lag | After timestamp adjustment |
|---|---:|---:|---:|
| 0 samples | 9 | 0.002 ms | 0.002 ms |
| 640 samples | 187 | 39.977 ms | −0.023 ms |
| 960 samples | 6,998 | 59.974 ms | −0.026 ms |

### Task 3 — Corrected skip and clean regression

Evidence is in the [corrected skip transcript](mission4_runs/skip_com9_corrected.log), [corrected skip archive](mission4_runs/skip_com9_corrected_raw.npz), [corrected clean transcript](mission4_runs/clean_com9_corrected.log), and [corrected clean archive](mission4_runs/clean_com9_corrected_raw.npz).

| Observed | Original clean | Original skip | Corrected skip | Corrected clean |
|---|---:|---:|---:|---:|
| Host data packets / board frames incl. END | 7,200 / 7,201 | 7,197 / 7,198 | 7,197 / 7,198 | 7,200 / 7,201 |
| Board sequence gaps | 0 | 3 | 3 | 0 |
| Received samples | 2,304,000 | 2,303,040 | 2,303,040 | 2,304,000 |
| Transmitted audio payload bytes / PSRAM bytes | 4,608,000 / 4,608,000 | 4,606,080 / 4,606,080 | 4,606,080 / 4,606,080 | 4,608,000 / 4,608,000 |
| PSRAM CRC32 | `e722fbf2` | `eae85756` | `eae85756` | `e722fbf2` |
| Board emitted / host received features | 7,199 / 7,199 | 7,196 / 7,196 | 7,194 / 7,194 | 7,199 / 7,199 |
| Host feature deficit against full stream | 0 | 3 | 5 | 0 |
| Return-path feature deficit | 0 | 0 | 0 | 0 |
| Host send time (s) | 144.007577 | 144.007091 | 144.007261 | 144.007213 |
| Compute min / mean / median / p95 / max (µs) | 759 / 765.098 / 766 / 768 / 823 | 759 / 765.078 / 766 / 768 / 824 | 759 / 765.129 / 766 / 768 / 823 | 759 / 765.091 / 766 / 768 / 821 |
| Raw lag min / mean / median / p95 / max (ms) | 20.211 / 20.622 / 20.637 / 20.889 / 23.047 | 20.334 / 79.999 / 80.576 / 80.904 / 83.346 | 20.229 / 20.628 / 20.619 / 20.949 / 22.023 | 20.241 / 20.625 / 20.622 / 21.008 / 22.360 |

All four runs ended on END, with zero input or return CRC errors, bad lengths, duplicates, UART errors and storage-full events. The host `bytes_sent` field reports 4,608,000 for all four runs because it records the input buffer length. The actual audio payload transmitted in each skip run was 7,197 × 640 = 4,606,080 bytes, excluding framing. PSRAM byte counts and CRCs corroborate those bytes.

Both corrected archives independently passed key, shape, dtype, finiteness and full index checks. Features are `float32` with shape `(7194, 40)` or `(7199, 40)`. Each archive has matching one-dimensional `int64` arrays for frame ID, first sample and compute time, plus a `float64` lag array. Return IDs span 0–7,193 and 0–7,198 respectively. Original sample starts span 0–2,303,360 on the 320-sample grid, with exactly the five predicted positions missing in the skip capture. All 7,194 corrected skip and 7,199 corrected clean rows exactly equal the original clean rows at their original starts. Both comparisons have 0 dB mean and maximum absolute error. The corrected skip rows also exactly equal the 7,194 intact rows from the original skip run after remapping.

The corrected compiler reported 393,204 bytes of program storage, 33,432 bytes of global variables and 294,248 bytes remaining for dynamic memory. Corrected pre-stream INFO reported CPU 240 MHz, free heap 296,136 bytes, largest heap block 241,652 bytes, total PSRAM 8,388,608 bytes, free PSRAM 8,350,688 bytes, largest PSRAM block 8,257,524 bytes, flash 16,777,216 bytes, filesystem capacity 12,451,840 bytes and filesystem used 8,192 bytes. The corrected clean run started with the prior skip recording still in PSRAM and ended with the full clean recording and matching CRC.

### Task 4 — Maximum confirmed loss-free speed

The team used `m4_speed.py` with the corrected firmware, no deliberate skips and the baseline settings, including PSRAM and feature extraction. COM9 was the CH343 UART bridge at 921,600 baud and COM10 was native USB. Probes used the first 10 seconds of the baseline payload and full runs used all 144 clips. Raw archives were independently checked read-only against the original clean reference.

| Port / run | Requested × | Host achieved × | Board received-audio × | Host s | Host data / board incl. END | Missing packets | Received / missing features | Input CRC errors | PSRAM bytes / CRC32 | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| COM9 probe | 2.5 | 2.4953 | 2.5000 | 4.0075 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM9 probe | 2.75 | 2.7444 | 2.7495 | 3.6438 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM9 probe | 3 | 2.8352 | 2.8401 | 3.5271 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM9 probe | 4 | 2.8366 | 2.8401 | 3.5253 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM9 probe | 8 | 2.8392 | 2.8401 | 3.5221 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM9 probe | 16 | 2.8399 | 2.8401 | 3.5212 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM9 full | 3 | 2.8404 | 2.8406 | 50.6970 | 7,200 / 7,201 | 0 | 7,199 / 0 | 0 | 4,608,000 / `e722fbf2` | Pass |
| COM10 probe | 2 | 1.9993 | 2.0024 | 5.0017 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM10 probe | 4 | 3.9972 | 4.0016 | 2.5018 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM10 probe | 5 | 4.9948 | 5.0000 | 2.0021 | 500 / 501 | 0 | 499 / 0 | 0 | 320,000 / `58440717` | Pass |
| COM10 probe | 6 | 5.9941 | 4.3376 | 1.6683 | 500 / 389 | 112 | 376 / 123 | 56 | 248,320 / `2fca0bb7` | Fail |
| COM10 probe | 8 | 7.9889 | 1.7172 | 1.2517 | 500 / 117 | 384 | 104 / 395 | 192 | 74,240 / `a197fbe3` | Fail |
| COM10 full | 5 | 4.9997 | 4.9998 | 28.8015 | 7,200 / 7,201 | 0 | 7,199 / 0 | 0 | 4,608,000 / `e722fbf2` | Pass |

Every run ended on END. Sequence gaps matched the input packet deficits. CRC rejection counts describe malformed input frames and overlap with the packet deficit. There were zero bad return CRCs, return-path feature deficits, UART errors, duplicates, bad lengths and storage-full events across all runs. Board-reported PSRAM lengths matched accepted sample counts × 2; the failed runs' CRCs differ from the full probe CRC. All 13 archives contained finite `float32` feature matrices with 40 columns, matching one-dimensional `int64` frame IDs, sample positions and compute times, and `float64` lag. Return IDs were consecutive from zero. Passing runs had the complete original grid. In the failed runs the surviving positions were strictly increasing on that grid. Every saved row, including the 376 and 104 surviving rows from failed runs, exactly matched its original clean reference row.

Compute utilisation below is feature compute time divided by the speed-adjusted 20 ms hop interval. Both requested and host-achieved speeds are shown. In lossy runs, host-achieved utilisation describes the offered pace and does not measure actual board duty cycle. Lag is relative to the requested source schedule.

| Port / run | Requested × | Compute mean / p95 / max (µs) | Lag mean / min / max (ms) | Lag last − first (ms) | Requested util. mean / max (%) | Achieved util. mean / max (%) |
|---|---:|---:|---:|---:|---:|---:|
| COM9 probe | 2.5 | 764.8 / 768 / 818 | 14.659 / 14.254 / 15.329 | 0.273 | 9.56 / 10.23 | 9.54 / 10.21 |
| COM9 probe | 2.75 | 765.2 / 768 / 822 | 14.408 / 13.911 / 15.456 | −0.021 | 10.52 / 11.30 | 10.50 / 11.28 |
| COM9 probe | 3 | 765.1 / 768 / 821 | 108.140 / 14.816 / 200.730 | 185.914 | 11.48 / 12.32 | 10.85 / 11.64 |
| COM9 probe | 4 | 765.2 / 768 / 820 | 523.811 / 15.530 / 1,031.250 | 1,015.720 | 15.30 / 16.40 | 10.85 / 11.63 |
| COM9 probe | 8 | 765.2 / 768 / 821 | 1,147.014 / 16.394 / 2,276.777 | 2,260.383 | 30.61 / 32.84 | 10.86 / 11.65 |
| COM9 probe | 16 | 765.2 / 768 / 822 | 1,459.179 / 17.344 / 2,900.374 | 2,883.030 | 61.21 / 65.76 | 10.86 / 11.67 |
| COM9 full | 3 | 765.1 / 768 / 823 | 1,360.360 / 14.732 / 2,704.446 | 2,689.100 | 11.48 / 12.35 | 10.87 / 11.69 |
| COM10 probe | 2 | 763.6 / 767 / 815 | 9.587 / 9.181 / 11.034 | −0.256 | 7.64 / 8.15 | 7.63 / 8.15 |
| COM10 probe | 4 | 763.9 / 766 / 820 | 7.088 / 6.590 / 7.895 | −0.276 | 15.28 / 16.40 | 15.27 / 16.39 |
| COM10 probe | 5 | 843.9 / 1,423.1 / 1,733 | 6.847 / 6.239 / 8.383 | 0.033 | 21.10 / 43.33 | 21.08 / 43.28 |
| COM10 probe | 6 | 1,047.1 / 1,736 / 1,793 | 125.649 / 7.399 / 201.225 | 121.357 | 31.41 / 53.79 | 31.38 / 53.74 |
| COM10 probe | 8 | 1,146.7 / 1,734.9 / 1,741 | 115.825 / 7.351 / 203.795 | 196.445 | 45.87 / 69.64 | 45.81 / 69.54 |
| COM10 full | 5 | 849.6 / 1,429 / 1,740 | 6.816 / 6.239 / 10.575 | −0.262 | 21.24 / 43.50 | 21.24 / 43.50 |

[Requested versus achieved speed](mission4_runs/task4_plots/requested_vs_achieved.png) · [Packet loss](mission4_runs/task4_plots/packet_loss.png) · [Feature deficit](mission4_runs/task4_plots/feature_loss.png)

### Task 5 — Labelled dataset and data card

The team ran `m4_label.py` offline on [the corrected clean capture](mission4_runs/clean_com9_corrected_raw.npz). It looked up clip ownership using the original sample timeline and `clip_list(22)`. The first and last samples of each retained window belonged to the same one-second clip. The [validation transcript](mission4_runs/label_validation.log) reports a successful reload and overall pass.

Independent verification reopened [the exported dataset](team_22_features.npz) with pickle loading disabled. The file is 996,542 bytes and contains exactly four arrays: `features` (7,056 × 40, float32), `label` (7,056, Unicode U8), `clip_id` (7,056, Unicode U3), and `first_sample` (7,056, int64). Every feature value is finite and exactly equals the corresponding source value. The label, clip ID, and sample position of each row agree with the ordered Team 22 clips. Each of the 144 clips has 49 frames. Each of the six classes (`_silence`, `_unknown`, `go`, `off`, `on`, and `stop`) has 1,176 frames. The [data card](data_card.md) records provenance, settings, counts, integrity evidence, and limitations.

## Analysis

- **Real-time compute.** The 320-sample hop at 16 kHz sets a 20,000 µs budget. Mean feature computation used 3.83% of that interval and the slowest measured frame used 4.12%, leaving 19,177 µs at the observed maximum. `compute_us` measures the feature calculation. Host-side `lag_s` is measured from when a window's last sample was due to when the host parsed the return frame, and includes packet pacing and communication. Lag stayed within 20.211–23.047 ms on this run.
- **Achieved speed.** 144 audio seconds divided by 144.007577 host send seconds gives 0.99995× real time. The measured interval corresponds to 31,998 B/s of audio payload and an estimated 32,648 B/s of framed upload including END. The 7,199 feature frames represent about 9,048 B/s over that interval, excluding the summary.
- **Loss and storage.** No packet or feature loss was detected. Board and host counts, complete index sequences, and CRC checks agreed. The recording occupied 4,608,000 bytes, or 54.93% of total PSRAM and 55.80% of the largest pre-stream block. The pre-stream block exceeded the payload by 3,649,524 bytes. This is allocation headroom calculated from the pre-stream reading. LittleFS had 12,443,648 bytes free before the stream, and this task stored the audio in PSRAM.
- **Labelling.** The raw capture includes all 7,199 windows. The 143 boundary exclusions and the 7,056-row labelled dataset belong to the later labelling task.
- **Original firmware under loss.** The sequence counter detected the expected three gaps, and the matching compacted CRC and feature comparisons corroborate the known skip locations. The firmware joined samples across the two interruptions and timestamped subsequent intact windows on a shortened timeline. Re-aligning those windows recovered exact feature equality. Subtracting the timestamp bias largely removed the apparent lag increase. Five original-grid windows touch missing audio, at starts 2,880, 3,200, 3,520, 63,680 and 64,000.

- **Corrected window accounting.** Three deliberately omitted packets removed 960 samples. The 480-sample windows overlap on a 320-sample hop, so five original windows touch missing audio. The original firmware returned 7,194 intact windows and two spliced windows, making its raw count 7,196. Resetting the buffer eliminated both splices. The corrected run therefore delivered all 7,194 valid windows, with no loss between board emission and host reception.
- **Corrected timestamps and lag.** The original skip run reported intact feature starts 640 and 960 samples early after the respective gaps. Since host lag is measured against the due time inferred from the reported start, those errors added 40 and 60 ms to apparent latency. With source timestamps, the corrected skip's mean paired lag differences before, between and after the gaps were +0.318, +0.021 and +0.006 ms. Its overall paired difference was +0.007 ms (range −2.612 to +1.355 ms). Corrected clean differed by +0.004 ms (range −2.262 to +1.829 ms). No cumulative steps remained, and individual lag varied between runs.
- **Resource cost.** The corrected build added 760 bytes of program storage and 16 bytes of static globals. Compared with the corresponding original runs, mean measured feature computation changed by +0.051 µs/frame for skip and −0.006 µs/frame for clean. Median and p95 were unchanged. Corrected maxima of 823 and 821 µs used 4.115% and 4.105% of the 20 ms hop budget. These measurements time feature computation. They do not isolate receiver bookkeeping overhead. Host send times stayed near 144.007 s in all runs.

- **Task 4 UART saturation.** The full COM9 run achieved 2.8404× with a 3× request, about 0.63% above the nominal 2.823× model. The nominal baud and 8N1 framing give the model, and the measured rate comes from host elapsed time. Timer boundaries and implementation or clock tolerances are possible contributors. No wire timing was measured, so the discrepancy has no established exact cause. COM9 probes plateaued near 2.84× while requested-schedule lag grew. The 16× request still lost zero packets. The README's requested COM loss condition was not observed within the tested range.
- **Task 4 native USB loss.** COM10 reached 4.9997× in the 5× full run. At the 6× and 8× probe requests, packet loss was 22.4% and 76.8%, and missing source-window fractions were 24.65% and 79.16%. The host continued offering close to the requested speed while received-audio rate fell to 4.3376× and 1.7172×. Sequence gaps, input CRC errors and incomplete stored payloads establish input transport loss. Lost source windows include windows overlapping unavailable samples. Every feature the board emitted reached the laptop. The underlying transport failure mechanism was not isolated.
- **Task 4 measurement limits.** Board and host rates use different timing boundaries. Requested-speed utilisation is useful as a budget comparison, while achieved-speed utilisation captures the observed throttled UART rate. The UART 16× probe had 65.76% peak utilisation at requested pace versus 11.67% at achieved pace. Compute timing covers individual feature calculations. It does not measure complete firmware CPU utilisation. The native USB threshold lies between the tested 5× pass and 6× failure for these settings. Only the 3× UART request and 5× native USB request were confirmed with full-length runs.

- **Task 5 loss and labelling.** Independent enumeration found exactly 143 excluded starts, each 320 samples before an internal clip boundary. The window extends 160 samples into the following clip, so it has no single clip owner. Acquisition lost zero packets and zero feature rows in the corrected clean run. The 143 exclusions apply during dataset construction.

## What we learnt

Both corrected hardware runs passed. With deliberate loss, the firmware preserves original positions, omits windows that touch missing audio, and preserves every feature value for intact windows. The clean regression reproduced the complete original feature matrix and payload CRC. Task 3 is complete.

The highest confirmed full-length loss-free host rates were 2.8404× on COM9 at a 3× request in 50.697 s, and 4.9997× on COM10 at a 5× request in 28.801 s. UART throttling and native USB data loss produced different outcomes. All usable feature rows retained correct source positions and exact values.

### Mission 4 README audit

| Requirement | Status and evidence |
|---|---|
| Predict packets, samples, and features | Verified predictions of 7,200 data packets plus END, 2,304,000 samples and 7,199 features |
| Stream all 144 clips at 1× and verify counts | Original clean and corrected clean runs passed |
| Skip packets 10, 11 and 200 and explain `first_sample` | Verified using the known skip list, gap count, compacted CRC and source alignment |
| Prevent downstream label shifts after packet loss | Corrected firmware preserves original positions and excludes all five windows touching missing audio |
| Find fastest confirmed loss-free settings and raise COM speed until data goes missing | Full runs verified on both ports. COM9 saturated without loss through a 16× request, so the specified COM loss condition remains unobserved. Native USB lost data at 6× and 8× probes. |
| Label frames and explain boundary handling | Retained 7,056 single-clip windows and documented the 143 exclusions |
| Save features, label, clip ID and first sample | Dataset exported and independently verified |
| Write the half-page data card | Saved as `data_card.md` |

## LLM log

Used the assistant for repository inspection, independent count predictions, UART throughput calculations, and step-by-step guidance and review of the team-authored `m4_clean.py`. Mahek supplied the board setup and compile observations and ran the ESP32-S3 capture. The assistant read the original log and archive, independently checked all saved arrays and timing statistics, regenerated the host payload CRC, calculated compute, storage and wire budgets, and updated this record from those results.

For Task 3, the assistant explained the receiver and rolling-window code, calculated skip predictions, guided and reviewed the team-authored `m4_skip.py`, and reran its laptop-only preflight. The assistant proposed the packet-size and indexing design, reviewed the team-authored host, firmware and corrected driver, and ran serial-free tests and both corrected preflights. Mahek authored the changes and performed compilation, upload and board experiments. For final verification, the assistant read the four run records, independently compared the feature matrices, recomputed the timing statistics and checked evidence hashes. No hardware measurements were generated by the assistant.

For Task 4, Mahek authored the speed driver and ran the hardware experiments. The assistant provided implementation guidance and the theoretical UART budget, read all 13 logs and archives, verified source alignment and feature values, calculated timing and loss statistics, created the three plots from the recorded data, and updated this record. Evidence hashes were checked before and after plot generation.

For Task 5, ChatGPT provided reference implementation assistance for `m4_label.py`, including the labelling and export workflow. Mahek ran the export and saved the validation transcript. The assistant independently reopened the archive, verified the source rows, labels, clip IDs and counts, and drafted the data card and README audit. The scope of reference implementation assistance is disclosed here for the instructor's authorship review.
