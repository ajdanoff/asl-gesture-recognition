# ASL Gesture Recognition & Continual Domain-Shift Benchmark (YOLO11n)

Real-time American Sign Language (ASL) gesture detection (YOLO11n + MediaPipe hand-landmarker boxes) with reproducible domain-shift diagnostics and an exemplar-free continual learning ablation benchmark across sequential visual domains.

- **Pretrained models (Hugging Face):** [asl-unified-webcam-yolo11n-mp](https://huggingface.co/ajdanoff/asl-unified-webcam-yolo11n-mp), [asl-unified-digits-yolo11n-mp](https://huggingface.co/ajdanoff/asl-unified-digits-yolo11n-mp), [asl-unified-letters-yolo11n-mp](https://huggingface.co/ajdanoff/asl-unified-letters-yolo11n-mp)
- **Held-out webcam benchmarks:** [asl-webcam-benchmark-original](https://huggingface.co/datasets/ajdanoff/asl-webcam-benchmark-original), [asl-webcam-benchmark-augmented](https://huggingface.co/datasets/ajdanoff/asl-webcam-benchmark-augmented)
- **Failure-mode diagnostic report:** [Unified vs. Specialist YOLO11n Detectors: Failure-Mode Diagnostics](https://ajdanoff.github.io/mlops-portfolio/notes/asl-specialist-models-benchmark/)
- **ROS 2 swarm control integration:** [gesture-swarm-ros2](https://github.com/ajdanoff/gesture-swarm-ros2)

> **Status:** preliminary 5-seed benchmark (n = 5, sample standard deviation, ddof = 1). The benchmark is separate from the released Hugging Face models, which were trained earlier with different settings (512 px input, 36/10/26 classes, AdamW, random-split validation). Their validation metrics are not comparable with the cross-domain numbers below.

## Continual Learning Ablation Benchmark (Exemplar-Free, YOLO11n)

The benchmark evaluates catastrophic forgetting and representation drift when a compact detector (YOLO11n) is adapted sequentially across visual domains without storing images from earlier stages. All 22 classes are deduplicated with a perceptual dHash (Hamming distance >= 6 between train and val/test splits).

| Stage | Domain | Content | Train / Val |
|---|---|---|---|
| 1 | A (`domain_a_studio`) | Studio-style public ASL corpora, all 22 classes | 552 / 119 |
| 2 | B (`domain_b_webcam_s1`) | Webcam session 1, classes A-F + background | 272 / 45 |
| 3 | C (`domain_c_webcam_s2`) | Webcam session 2, 16 remaining classes (0-9, L, P, R, S, T, U) + background | 412 / 59 |
| eval | D (`domain_d_heldout_test`) | Independent external webcam test set, evaluation only | 231 frames |

Because Domains B and C contain disjoint class subsets, the sequence combines domain-incremental and class-incremental shifts. Forgetting of classes A-F after Stage 3 partly reflects the absence of their labels in Domain C. The cleanest indicator of pure domain forgetting is the accuracy drop on Domain A evaluated on the 16 classes shared with Domain C ("16 shared" below).

### Experimental setup and ablation arms

All adaptation stages use SGD (lr = 0.001, momentum = 0.9, weight_decay = 0.0, warmup_epochs = 1.0, gradient clipping max_norm = 2.0, imgsz = 416, batch = 32). Stage 1 trains for 20 epochs, each adaptation stage for 10.

- **Naive FT:** unconstrained sequential fine-tuning.
- **BN-stats only:** BatchNorm running statistics (`running_mean`, `running_var`) frozen via `eval()`; affine parameters trainable.
- **BN-full freeze:** running statistics and affine parameters (`weight`, `bias`) both frozen.
- **L2-SP anchor** (lambda in {1, 10, 100}, 3 seeds): L2 penalty towards the weights at the start of each stage.
- **GPM only:** layer-wise Gradient Projection Memory (Saha et al., ICLR 2021; svd-energy = 0.90) on the convolutions of layers 0-22 (the Detect head, layer 23, is left free), with trainable BatchNorm. Bases come from input activations of the stage's training images and are accumulated across stages.
- **GPM + BN freeze:** GPM combined with full BatchNorm freezing.
- **Joint A+B+C (upper bound):** offline training on all three domains at once.

GPM is an existing method; this repository adapts it to YOLO11n and studies it together with BatchNorm freezing.

### Main results (mean +- sample std over seeds)

Metrics are mAP@0.50 in %, and forgetting is the drop from the end of the stage where a domain was learned to the end of Stage 3 (in points). References on held-out Domain D: Stage 1 (A only) = 35.68 +- 3.69, joint A+B+C upper bound = 73.43 +- 2.95 (joint three-domain mAP@0.50 = 98.57 +- 0.48).

| Method | Final 3-domain mAP | Forgetting A (all 22) | Forgetting A (16 shared) | Forgetting B | Mean forgetting (A, B) | Domain C mAP | Held-out D mAP |
|---|---|---|---|---|---|---|---|
| Naive FT | 80.16 +- 5.36 | 24.86 +- 5.06 | 23.65 +- 6.12 | 4.09 +- 5.70 | 14.48 +- 5.01 | 85.76 +- 5.49 | 56.33 +- 7.55 |
| BN-stats only | 80.61 +- 3.84 | 17.75 +- 5.87 | 17.52 +- 6.82 | 19.14 +- 8.44 | 18.45 +- 7.08 | 87.57 +- 3.77 | 63.72 +- 4.94 |
| BN-full freeze | 79.67 +- 4.36 | 17.86 +- 7.16 | 16.60 +- 8.34 | 21.36 +- 9.19 | 19.61 +- 7.41 | 86.58 +- 4.00 | 63.63 +- 5.81 |
| GPM only | 70.97 +- 7.38 | 24.85 +- 7.88 | 24.43 +- 10.10 | 0.76 +- 5.79 | 12.80 +- 5.17 | 69.20 +- 13.46 | 46.99 +- 10.10 |
| GPM + BN freeze | 82.77 +- 4.06 | 4.99 +- 1.70 | 5.07 +- 1.39 | 6.81 +- 8.44 | 5.90 +- 4.75 | 73.94 +- 5.77 | 64.62 +- 6.03 |
| L2-SP (lambda = 1, n = 3) | 79.21 +- 7.12 | 25.60 +- 5.40 | 23.09 +- 8.45 | 7.02 +- 6.79 | 16.31 +- 6.10 | 85.38 +- 7.67 | 56.53 +- 6.51 |
| L2-SP (lambda = 10, n = 3) | 79.89 +- 7.29 | 23.66 +- 6.07 | 23.65 +- 7.33 | 7.71 +- 4.60 | 15.69 +- 5.26 | 85.25 +- 9.26 | 55.92 +- 6.41 |
| L2-SP (lambda = 100, n = 3) | 79.04 +- 8.09 | 24.36 +- 6.22 | 24.35 +- 7.62 | 7.51 +- 7.03 | 15.94 +- 6.63 | 84.12 +- 9.66 | 56.81 +- 6.65 |

L2-SP was run on three seeds only and is not distinguishable from naive fine-tuning at any lambda. Whether the anchor acts as intended has not been verified.

### Layer-wise representation stability (Domain A validation frames, Stage 1 vs. Stage 3)

CKA is computed on the same frames before and after adaptation. Subspace similarity is the mean cos^2 of the principal angles between top-10 PCA subspaces of the global-average-pooled features.

| Method | CKA L4 | CKA L6 | CKA L10 | Subspace L4 | Subspace L6 | Subspace L10 |
|---|---|---|---|---|---|---|
| Naive FT | 0.9256 +- 0.0212 | 0.9601 +- 0.0110 | 0.8628 +- 0.0631 | 0.7085 +- 0.0483 | 0.6768 +- 0.0585 | 0.3832 +- 0.0626 |
| BN-stats only | 0.9298 +- 0.0246 | 0.9397 +- 0.0352 | 0.8956 +- 0.0442 | 0.7508 +- 0.0214 | 0.7164 +- 0.0312 | 0.4039 +- 0.0418 |
| BN-full freeze | 0.9250 +- 0.0342 | 0.9435 +- 0.0390 | 0.8896 +- 0.0402 | 0.7436 +- 0.0218 | 0.7173 +- 0.0348 | 0.3958 +- 0.0303 |
| GPM only | 0.9359 +- 0.0204 | 0.9678 +- 0.0043 | 0.8749 +- 0.0380 | 0.7659 +- 0.0583 | 0.7397 +- 0.0463 | 0.4100 +- 0.0780 |
| GPM + BN freeze | 0.9933 +- 0.0030 | 0.9959 +- 0.0027 | 0.9903 +- 0.0049 | 0.9466 +- 0.0106 | 0.9509 +- 0.0191 | 0.8728 +- 0.0209 |

### Paired comparisons (n = 5 seeds, 95% confidence intervals, unadjusted p-values)

GPM + BN freeze vs. Naive FT:
- Forgetting on Domain A (16 shared classes): -18.6 points (95% CI -25.9 to -11.2, p = 0.002, Holm-adjusted p of about 0.009 across the four methods; lower on 5/5 seeds).
- Layer-10 subspace similarity +0.490 (p < 0.001, 5/5 seeds) and layer-10 CKA +0.127 (p = 0.012, 5/5 seeds).
- Domain C mAP: -11.8 points (95% CI -18.5 to -5.2, p = 0.008, lower on 5/5 seeds), so the stability gain comes with reduced plasticity.
- Final three-domain mAP: +2.6 points (95% CI -4.1 to +9.3, p = 0.34) and held-out D mAP: +8.3 points (95% CI -1.2 to +17.8, p = 0.073). Neither is distinguishable from Naive FT at n = 5.

GPM + BN freeze vs. its components:
- vs. BN-full freeze: forgetting on A (16 shared classes) is 11.5 points lower (95% CI -22.9 to -0.1, p = 0.049, 4/5 seeds); mean forgetting over A and B is 13.7 points lower (p = 0.005), mostly because BN-full freeze forgets Domain B more.
- vs. GPM only: forgetting on A is 19.4 points lower (p = 0.011), final three-domain mAP is 11.8 points higher (p = 0.014) and held-out D mAP is 17.6 points higher (p = 0.009).

The single components do not reproduce the effect: BN-stats only and BN-full freeze reduce forgetting on A (16 shared classes) by 5.8 and 7.1 points relative to Naive FT (p = 0.31 and 0.25), and GPM only does not reduce it at all (+0.8 points, p = 0.70) while lowering final mAP by 9.2 points (p = 0.020).

### Observations

- With lr = 0.001, naive fine-tuning forgets 14.5 points on average over Domains A and B. Forgetting depends strongly on the step size: in earlier runs with lr = 0.01 it was much larger and the BN-stats run was unstable, so step size is a confound.
- The combination of GPM and full BatchNorm freezing is the only arm that preserved Domain A and the layer-wise feature subspaces. This is consistent with projection protecting convolution weights while BatchNorm statistics and affine parameters would otherwise drift, but that mechanism has not been tested directly.
- GPM only has the lowest plasticity of all arms (Domain C mAP 69.20 vs. 85.76 for Naive FT) yet does not forget less, so lower plasticity alone does not explain the stability of GPM + BN. A plasticity-matched control (e.g. Naive FT at a smaller step size or fewer epochs) has not been run.
- The held-out D gain over Naive FT (56.33) appears for every BN-freezing arm (63.6-64.6) with or without GPM, so it should not be attributed to projection. All methods remain far below the joint upper bound on D (73.43).

### Limitations

- Five seeds (L2-SP: three), small validation sets (45 and 59 images in Domains B and C) and strongly correlated frames from short recordings; one signer per webcam domain.
- Domains B and C differ in their class subsets, not only in appearance.
- The gap between in-domain performance on C (86-88% for the non-projection arms) and the independent Domain D (56-65%) is large.
- GPM basis sizes are not logged, so growth of the stored bases across stages is not measured.
- The L2-SP anchor shows no effect even at lambda = 100 and has not been verified (e.g. by logging the distance to the stage-start weights).
- Forward transfer is not reported: the "train on C only" reference was trained with the short adaptation recipe and is under-trained.

### Reproduce

```bash
# 1. Build perceptual-dHash-deduplicated domain splits (Hamming distance >= 6)
python3 scripts/build_and_audit_splits.py

# 2. Run the 5-seed continual learning ablation
python3 scripts/run_continual_ablation.py \
  --seeds 0 1 2 3 4 \
  --methods naive_ft bn_stats_only bn_full_freeze gpm_only gpm_bn \
  --epochs-stage1 20 \
  --epochs-adapt 10 \
  --lr-adapt 0.001 \
  --warmup-epochs 1.0 \
  --clip-norm 2.0 \
  --svd-energy 0.90 \
  --batch 32 \
  --imgsz 416 \
  --work-dir runs/ablation_lr001 \
  --results-dir results/ablation_lr001

# 3. L2-SP sweep (repeat for lambda = 1, 10, 100; three seeds)
python3 scripts/run_continual_ablation.py \
  --seeds 0 1 2 \
  --methods l2sp \
  --l2sp-lambda 10 \
  --lr-adapt 0.001 \
  --no-joint --no-scratch \
  --work-dir runs/l2sp_sweep_lam_10.0 \
  --results-dir results/l2sp_sweep_lam_10.0
```

Results are written to the chosen `--results-dir` (`continual_ablation_results.json`, `ablation_summary_table.csv`). Use a separate `--work-dir` per configuration: with `--reuse`, existing weights of finished runs are reused.

## Standard Detector Setup & Quickstart

### Dataset

We use the [ASL Alphabet dataset](https://www.kaggle.com/datasets/dorukdemirci/asl-alphabet-dataset) (A-Y, no J/Z) together with unified digits/letters corpora and multi-session webcam recordings. Download and unzip it so that the root folder `asl-alphabet-dataset/` contains subfolders such as `A-samples/`, `B-samples/`, and so on.

### Convert to YOLO format (MediaPipe boxes)

```bash
pip install -r requirements.txt
make prepare-data
```

This creates `datasets/asl_yolo_mp/` with train/val splits and visualizations under `vis/`.

### Train, visualize, and run webcam inference

```bash
make train
make visualize
make infer
```

Weights and metrics are saved under `runs/detect/asl_yolo11n_mp/`.
