# Mission 5 — Laptop versus board

## Aim

Task 1 measures the difference between ESP32-S3 log-mel features from the baseline int16 stream and NumPy features from the original filtered float32 clips.

## Background

The comparison includes the input quantisation and differences in reconstruction and feature arithmetic. Log-mel features express band power on a logarithmic scale, so an equal absolute power change can produce a larger dB change in a quiet band.

## Prediction

For Task 4, the frozen split gives 48 test predictions per domain and setting, eight for each class. The 143 boundary windows remain excluded. The baseline's small feature discrepancy suggests few prediction changes, but feature error alone does not determine accuracy because a small shift can move a clip across a centroid decision boundary.

The continuous input should contain 2,304,000 samples and give 7,199 aligned windows with 40 bands, or 287,960 values. Per-class statistics should use 7,056 single-clip windows, with 1,176 per class. Float32-versus-board errors may be more visible in low-energy bands. No numerical error limit was specified for this comparison.

## Method

For Task 4, Mahek ran `m5_classifier.py` offline using the frozen 96/48 clip split. Each clip uses 49 single-clip windows. The 40 band means and 40 population standard deviations form an 80-dimensional vector. For each setting, standardisation statistics and six class centroids were fitted using only the 96 laptop training vectors. The same parameters and squared Euclidean decision rule were applied to the same 48 held-out clips on the laptop and board sides. For C, both domains use the 8 kHz mel grid and the laptop reference is filtered. No held-out or board vectors contributed to model fitting.

For Task 3, Mahek ran the three settings through `m5_settings.py` on COM10 native USB at 1×. All settings used the original Team 22 clip order, 30 ms Hann windows, 20 ms hops and packets, a 512-point FFT, and 40 log-mel bands. Setting C used filtered and unfiltered float32 references at the same 8 kHz rate to isolate the effect of switching the filter off before quantisation. The scale-selection grid used the frozen seed-22 split and only the 96 training clips.

Task 2 used `m5_quantisation.py` offline. The script reconstructed the exact baseline wire bytes using the Mission 2 helpers `quantise`, `pack`, and `unpack`, then ran the NumPy feature extractor on the dequantised integers to form Q. On the original sample grid, it compared Q with original NumPy features F, board features B with Q, and B with F.

Mahek ran `m5_original.py` with Team 22 clips in `clip_list(22)` order. The laptop input was the original 16 kHz float32 audio with anti-aliasing enabled. Both feature paths use a 480-sample Hann window, 320-sample hop, 512-point FFT, 40 log-mel bands and no MFCCs. Board features came from the corrected clean COM9 capture at 1× using int16 and scale 1. Rows were paired using original `first_sample`. Overall and per-band summaries include all paired windows. Per-class summaries use the verified dataset labels and exclude 143 boundary-straddling windows.

## Observations

The input contained 2,304,000 float32 samples. The comparison paired 7,199 frames and 287,960 feature values. Mean absolute difference was **0.006376704701453962 dB**, and the maximum was **0.16325919195786298 dB**.

The maximum occurred at zero-based frame 6,206, sample 1,985,920 (124.12 s), zero-based band 5, clip 124, class `_silence`. The laptop value was −66.64919058844224 dB and the board value was −66.48593139648438 dB, displayed as −66.48593 in the transcript.

| Class | Frames | Mean absolute dB | Maximum absolute dB |
|---|---:|---:|---:|
| `_silence` | 1,176 | 0.008161 | 0.163259 |
| `_unknown` | 1,176 | 0.005673 | 0.100386 |
| `go` | 1,176 | 0.005897 | 0.157024 |
| `off` | 1,176 | 0.006522 | 0.098163 |
| `on` | 1,176 | 0.006042 | 0.116659 |
| `stop` | 1,176 | 0.006019 | 0.156564 |

Independent verification regenerated the laptop matrix and reproduced the archived laptop, board, difference, sample-position and label arrays. It recomputed all 40 per-band and six per-class CSV rows and checked the transcript at its printed precision. Band 39 had the largest mean absolute difference (0.014211 dB). Band 5 had the largest individual difference.

[Transcript](mission5_runs/task1.log) · [Comparison archive](mission5_runs/task1/original_comparison.npz) · [Per-band CSV](mission5_runs/task1/per_band.csv) · [Per-class CSV](mission5_runs/task1/per_class.csv) · [Per-band plot](mission5_runs/task1/per_band_difference.png) · [Per-class plot](mission5_runs/task1/per_class_difference.png)

### Task 2 — Baseline decomposition

The regenerated payload was 4,608,000 bytes with CRC32 `e722fbf2`, matching the clean board capture. The decoded int16 values matched the quantiser output exactly. Independent verification matched all three finite float64 feature matrices and their signed residuals, each of shape (7,199, 40). It also matched the sample positions, labels, metadata, summary CSV, all six per-band and per-class CSVs, and the transcript. The maximum signed residual was 0.0 dB, and the total reproduced Task 1 exactly.

| Comparison | Mean absolute dB | Maximum absolute dB | Worst frame / source sample / band | Class / clip |
|---|---:|---:|---|---|
| Quantisation Q − F | 0.006376722316465492 | 0.1632498900446393 | 6,206 / 1,985,920 / 5 | `_silence` / 124 |
| Implementation B − Q | 0.000003209672774951565 | 0.0002122638882440242 | 4,427 / 1,416,640 / 39 | `go` / 88 |
| Total B − F | 0.006376704701453962 | 0.16325919195786298 | 6,206 / 1,985,920 / 5 | `_silence` / 124 |

The implementation comparison passed the Mission 3 tolerance of 0.05 dB. The quantisation-to-implementation MAE ratio was 1,986.7204.

[Transcript](mission5_runs/task2.log) · [Decomposition archive](mission5_runs/task2/decomposition.npz) · [Summary CSV](mission5_runs/task2/summary.csv) · [Log-scale comparison](mission5_runs/task2/decomposition_comparison.png)

### Task 3 — Alternative settings

| Setting | Input | Filter on | PSRAM bytes | Total MAE / max (dB) | Quantisation MAE / max (dB) | Implementation MAE / max (dB) | Filter-off MAE / max (dB) | Compute mean / max (µs) | Transport |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | 16 kHz int16, S=1 | Yes | 4,608,000 | 0.006377 / 0.163259 | 0.006377 / 0.163250 | 3.210e-6 / 0.000212 | — | 765.091 / 821 | COM9, zero loss, CRC `e722fbf2` |
| A | 16 kHz int8, S=1 | Yes | 2,304,000 | 2.033694 / 20.046271 | 2.033695 / 20.046270 | 2.557e-6 / 0.000107 | — | 763.816 / 819 | COM10, zero loss, CRC `20028f74` |
| B | 16 kHz int8, S=0.65 | Yes | 2,304,000 | 1.266071 / 22.085366 | 1.266072 / 22.085375 | 3.033e-6 / 0.000119 | — | 763.837 / 819 | COM10, zero loss, CRC `56785543` |
| C | 8 kHz int16, S=1 | No | 2,304,000 | 8.233589 / 52.924837 | 0.004501 / 0.121646 | 2.410e-6 / 0.000092 | 8.233626 / 52.924926 | 755.797 / 809 | COM10, zero loss, CRC `8e837b59` |

All three alternatives accepted 7,200 data packets plus END, with zero sequence gaps, bad input or return CRCs, and return-path feature loss. The 7,199 × 40 raw feature matrices and four corresponding metadata/timing arrays matched the expected dtypes, shapes, and complete original grids. Regenerated wire bytes matched the reported PSRAM CRCs. Independent NumPy calculations reproduced every comparison archive and signed component, with closure within 1e-12 dB. All summary, per-band, per-class CSVs and logged statistics matched. Each class summary used 1,176 single-clip frames. Same-input implementation maxima passed 0.05 dB for all three alternatives.

| Setting | Worst total frame | Original sample | Time (s) | Band | Clip / class |
|---|---:|---:|---:|---:|---|
| A | 137 | 43,840 | 2.74 | 39 | 2 / `on` |
| B | 5,667 | 1,813,440 | 113.34 | 39 | 113 / `_unknown` |
| C | 1,411 | 225,760 | 28.22 | 23 | 28 / `off` |

The [frozen split](mission5_runs/task3/clip_split.csv) has 144 unique correctly labelled IDs, 16 training and 8 test clips per class, for 96 and 48 total with no overlap. Independent training-only recomputation matched every [scale-selection row](mission5_runs/task3/scale_selection.csv) and confirmed the [frozen selection](mission5_runs/task3/selected_scale.json). S=0.65 achieved the highest eligible pooled SQNR, 33.282144797335945 dB. Pooled clipping was 0.005143%, and the largest class clipping rate was 0.010547% for `on`, below the 0.1% per-class cap.

All three existing heatmaps were pixel-identical to independent in-memory renderings using the common range 0–52.92483740133572 dB. [A heatmap](mission5_runs/task3/A/total_heatmap.png) · [B heatmap](mission5_runs/task3/B/total_heatmap.png) · [C heatmap](mission5_runs/task3/C/total_heatmap.png)

### Task 4 — Paired classifier results

| Setting | Laptop correct | Board correct | Board minus laptop (pp) | Changed predictions | Correct → wrong | Wrong → correct |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 35/48 (72.9167%) | 35/48 (72.9167%) | 0.0000 | 0 | 0 | 0 |
| A | 35/48 (72.9167%) | 29/48 (60.4167%) | −12.5000 | 16 | 9 | 3 |
| B | 35/48 (72.9167%) | 37/48 (77.0833%) | +4.1667 | 7 | 1 | 3 |
| C | 33/48 (68.7500%) | 10/48 (20.8333%) | −47.9167 | 37 | 24 | 1 |

| Class | Baseline laptop / board | A laptop / board | B laptop / board | C laptop / board |
|---|---:|---:|---:|---:|
| `_silence` | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 0 |
| `_unknown` | 6 / 6 | 6 / 6 | 6 / 6 | 7 / 8 |
| `go` | 2 / 2 | 2 / 2 | 2 / 3 | 2 / 0 |
| `off` | 7 / 7 | 7 / 2 | 7 / 7 | 7 / 0 |
| `on` | 5 / 5 | 5 / 3 | 5 / 5 | 5 / 0 |
| `stop` | 7 / 7 | 7 / 8 | 7 / 8 | 4 / 2 |

Class cells count correct predictions out of eight. Independent verification rebuilt the boundary-free sample grid, confirmed the 144 clip IDs and masks against the frozen manifest, and exactly reproduced both sets of clip vectors, fitted means and standard deviations, all centroids, distances, predictions, and confusion matrices in the four classifier archives. No zero-variance dimensions were found. All prediction, per-class, confusion and summary CSVs matched. The eight confusion images and the accuracy plot were pixel-identical to temporary rerenders from independently recomputed results. The transcript agreed with those results. The original Task 4 evidence hashes were unchanged.

[Classifier transcript](mission5_runs/task4.log) · [Consolidated results](mission5_runs/task4/summary.csv) · [Accuracy plot](mission5_runs/task4/accuracy_comparison.png)

### Task 5 — Engineering comparison

All four configurations produced 7,199 features with zero transport loss at 1×. The baseline was captured on COM9 and A, B and C on COM10. Errors shown are MAE / maximum in dB, and compute shows mean / maximum in µs per frame.

| Setting and acquisition | Stored bytes / CRC32 | Total error | Quantisation | Implementation | Filter-off | Compute | Laptop → board accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline, filtered 16 kHz int16, S=1 | 4,608,000 / `e722fbf2` | 0.006377 / 0.163259 | 0.006377 / 0.163250 | 3.210e-6 / 0.000212 | — | 765.091 / 821 | 72.9167% → 72.9167% |
| A, filtered 16 kHz int8, S=1 | 2,304,000 / `20028f74` | 2.033694 / 20.046271 | 2.033695 / 20.046270 | 2.557e-6 / 0.000107 | — | 763.816 / 819 | 72.9167% → 60.4167% |
| B, filtered 16 kHz int8, S=0.65 | 2,304,000 / `56785543` | 1.266071 / 22.085366 | 1.266072 / 22.085375 | 3.033e-6 / 0.000119 | — | 763.837 / 819 | 72.9167% → 77.0833% |
| C, unfiltered 8 kHz int16, S=1 | 2,304,000 / `8e837b59` | 8.233589 / 52.924837 | 0.004501 / 0.121646 | 2.410e-6 / 0.000092 | 8.233626 / 52.924926 | 755.797 / 809 | 68.7500% → 20.8333% |

### Final Setting B dataset export

Mahek exported [`team_22_features_setting_b.npz`](team_22_features_setting_b.npz) with `m5_export_b.py` from the verified Setting B COM10 capture. The archive contains 7,056 × 40 float32 board features, Unicode labels and clip IDs, and int64 original sample positions. It occupies 995,343 bytes (0.9492330551 MiB). Independent verification matched every value against [the raw capture](mission5_runs/task3/B/raw.npz), all sample positions against the complete source grid after excluding the 143 boundary windows, and all labels and IDs against `clip_list(22)`. The export has 49 windows per clip across 144 clips, and 1,176 windows per class across six classes. The Setting B source metadata and the [reload transcript](mission5_runs/task3/B/label_validation.log) agree, including source payload CRC32 `56785543`. The [data card](data_card.md) describes the final dataset. The original `team_22_features.npz` remains separate Mission 4 evidence.

## Analysis

Quantisation perturbs the input samples. In a low-power band, the resulting change can be a larger fraction of the original band power, which can amplify the change on the dB scale. The largest observed difference occurred at a low-energy silence bin, making this a plausible explanation. Task 1 measures the combined difference. Task 2 will isolate the effect of quantisation from the residual implementation difference. The Mission 3 numerical parity threshold was not applied.

In Task 2 the quantisation MAE was about 1,987 times the implementation MAE, and the quantisation maximum occurred in the same cell as the total maximum. The implementation residual includes finite-precision reconstruction and board-versus-NumPy feature arithmetic. The signed terms add cell by cell, and their opposite signs can partially cancel before absolute values are averaged. The MAE ratio compares magnitudes and does not give additive shares. The implementation maximum occurred in a different cell.

The smaller int8 scale lowered average error from A to B, but increased the worst error. B clipped 101 samples across the full corpus, including eight inside its worst window. At that cell, retaining the same rounding grid while removing saturation in an offline counterfactual reduced the absolute NumPy quantisation error from 22.085375 to 7.837222 dB. This isolates a 14.248153 dB clipping effect at that cell. C's filter-off component dominates its total discrepancy. The rate-matched comparison includes aliasing and any other differences attributable to switching off the filter.

Task 4 showed that baseline predictions were unchanged on all 48 clips. A lost five correct `off` decisions and two correct `on` decisions in net class counts, partly offset by a net gain of one on `stop`. B gained one correct `go` and one correct `stop` prediction in net class counts. Its `go` accuracy remained 3/8, with four of the eight examples labelled `on` by the board classifier. C's board predicted `_unknown` on 31/48 clips and `stop` on 15/48. It got only those two classes correct, consistent with its large measured filter-off shift.

For this assignment, prefer **B, filtered 16 kHz int8 with fixed S=0.65**. On the frozen split it delivered the highest board accuracy, 37/48, while halving storage and maintaining a complete 1× stream. Its worst implementation error was 0.000119 dB, below the 0.05 dB same-input criterion. Its measured peak compute time of 819 µs used 4.095% of the 20 ms hop budget. The fixed scale was chosen on training clips before running classification.

B's 37 correct decisions exceed the baseline by two on this split. This is a configuration-selection result from 48 examples with eight per class. It does not establish that quantisation generally improves accuracy. Occasional clipping and larger feature differences remain relevant, especially for a downstream model that relies on fine band-level agreement. The baseline is preferable when feature fidelity and preservation of laptop decisions outweigh the memory saving, or when independent validation does not reproduce B's performance. B needs a new, independent evaluation after selection, with particular attention to `go` and to real audio conditions beyond the supplied synthesized corpus. The 1× evidence establishes transport and compute feasibility for B under the measured settings.

## What we learnt

The full baseline can be aligned offline by original sample position. The average absolute difference is about 0.00638 dB, while individual quiet-band differences can be larger. Task 1 establishes the magnitude and location of the differences for the baseline comparison.

The measured quantisation effect dominates this baseline. The much smaller same-input implementation residual passes numerical parity. Other bit depths, scales, and sampling settings remain to be measured.

All three alternatives halved baseline payload size and delivered complete features at 1×. Their numerical implementation errors remained small. The narrower int8 scale improved average agreement and worsened an individual clipping-sensitive case. Disabling the filter changed features much more than int16 quantisation at 8 kHz. Deployment choice remains pending the paired classifier evaluation.

### Mission 5 README audit

| Requirement | Evidence |
|---|---|
| Original filtered 16 kHz float32 vs board, frame by frame, mean and worst per band and class | Task 1 archive, CSVs, plots and transcript verified |
| Same quantised samples to separate numerical implementation error | Task 2 wire CRC, decomposition and parity verified |
| Additional int8 S=1, int8 smaller S, and unfiltered 8 kHz against a filtered 8 kHz laptop reference, with heatmaps | Task 3 verified all three variants, training-only scale selection, and three common-scale heatmaps |
| Laptop nearest-centroid training on two thirds of clips and paired laptop/board testing on the remaining third | Task 4 verified all four settings, 80-dimensional clip vectors, frozen split, training-only fitting and exact paired outputs |
| Choose a setting and defend it with measurements | Task 5 selects B for the assignment with the measured accuracy, storage, transport, feature fidelity and compute trade-offs |

All five Mission 5 requirements are supported by the existing evidence. Independent post-selection testing remains a deployment limitation.

## LLM log

ChatGPT provided reference implementation assistance for `m5_original.py`. Mahek executed the comparison and saved the results. The assistant independently regenerated the reference, verified the archive, CSVs and transcript, prepared the plots and drafted this record. No new board data was collected.

For Task 2, ChatGPT provided implementation guidance for `m5_quantisation.py`, including payload reconstruction, the signed decomposition and the parity check. Mahek ran the script and retained its evidence. The assistant independently regenerated the wire input and both NumPy paths, verified the saved decomposition, CSVs and transcript, created the logarithmic comparison plot, and updated the record. This work was performed offline.

For Task 3, ChatGPT provided implementation guidance for `m5_settings.py`, including the split, training-only scale selection, common capture path, reference decomposition, and heatmaps. Mahek ran the three hardware captures. The assistant independently recomputed the split, scale sweep, payloads, errors and CSVs, checked the capture logs and heatmap pixels, and performed an offline clipping counterfactual and documentation. Existing Task 3 evidence hashes were unchanged.

For Task 4, ChatGPT provided implementation guidance for `m5_classifier.py`, including clip aggregation, training-only standardisation and paired nearest-centroid evaluation. Mahek ran the evaluation and retained the evidence. The assistant independently recomputed the models and predictions, checked the archives, tables, plots and transcript, and documented the class-specific effects. For Task 5, the assistant synthesized the measured engineering comparison and documented the team's requested recommendation for B and its limits. This work was offline and existing evidence was preserved.

ChatGPT provided reference implementation assistance for `m5_export_b.py`. Mahek ran the export and saved the validation transcript. The assistant independently reopened the dataset, verified it against the raw board capture and original clip order, and updated the data card and record. No additional hardware run was needed.
