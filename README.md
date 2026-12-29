# ASL Gesture Recognition & Continual Domain-Shift Benchmark (YOLO11n)

Real-time American Sign Language (ASL) gesture detection (YOLO11n + MediaPipe hand-landmarker boxes) with reproducible domain-shift diagnostics and a small exemplar-free continual learning benchmark across sequential visual domains.

- **Pretrained models (Hugging Face):** [asl-unified-webcam-yolo11n-mp](https://huggingface.co/ajdanoff/asl-unified-webcam-yolo11n-mp), [asl-unified-digits-yolo11n-mp](https://huggingface.co/ajdanoff/asl-unified-digits-yolo11n-mp), [asl-unified-letters-yolo11n-mp](https://huggingface.co/ajdanoff/asl-unified-letters-yolo11n-mp)
- **Held-out webcam benchmarks:** [asl-webcam-benchmark-original](https://huggingface.co/datasets/ajdanoff/asl-webcam-benchmark-original), [asl-webcam-benchmark-augmented](https://huggingface.co/datasets/ajdanoff/asl-webcam-benchmark-augmented)
- **Failure-mode diagnostic report:** [Unified vs. Specialist YOLO11n Detectors: Failure-Mode Diagnostics](https://ajdanoff.github.io/mlops-portfolio/notes/asl-specialist-models-benchmark/)
- **ROS 2 swarm control integration:** [gesture-swarm-ros2](https://github.com/ajdanoff/gesture-swarm-ros2)

> **Status:** the continual learning benchmark below is a small pilot (3 seeds, small validation sets, one signer/setup per domain). Its results are preliminary and are reported together with their limitations.

## Continual Learning Benchmark (Exemplar-Free, YOLO11n)

The benchmark measures catastrophic forgetting and feature drift when a detector is adapted sequentially to new visual domains **without storing images from earlier stages**. The data are 22 classes, deduplicated with a perceptual dHash (Hamming distance >= 6 between train and val/test), in three training domains and one external test-only domain:

| Stage | Domain | Content | Train / Val |
|---|---|---|---|
| 1 | A (`domain_a_studio`) | Studio-style public ASL corpora, all 22 classes | 552 / 119 |
| 2 | B (`domain_b_webcam_s1`) | Webcam session 1, classes A-F + background | 272 / 45 |
| 3 | C (`domain_c_webcam_s2`) | Webcam session 2, the other 16 classes (0-9, L, P, R, S, T, U) + background | 412 / 59 |
| eval | D (`domain_d_heldout_test`) | Independent external webcam set, evaluation only | 231 frames |

Domain A is split by signer for one of its two sources (hand 5 held out) and by contiguous blocks for the other; webcam domains use temporal block splits with a guard buffer inside each recording.

Because B and C contain different classes, the scenario is **domain- plus class-incremental**: forgetting of classes A-F after Stage 3 is largely caused by the absence of their labels in Domain C. The cleanest signal of domain forgetting is the drop on Domain A for the 16 classes that are also present in Domain C.

### Methods

All methods use the same YOLO11n model and SGD (lr 0.01, momentum 0.9, no weight decay) during adaptation stages.

- **Naive FT:** unconstrained sequential fine-tuning.
- **BN-stats freeze:** BatchNorm running statistics are frozen, all weights remain trainable.
- **L2-SP anchor:** L2 penalty towards the weights at the start of each stage (lambda = 0.01).
- **GPM + BN freeze:** layer-wise Gradient Projection Memory (Saha et al., ICLR 2021) applied to the convolutions of layers 0-22 (Detect head left free), with frozen BatchNorm statistics and affine parameters. Bases are computed from input activations (unfolded patches) of the stage's training images and accumulated across stages; only the bases are stored.

GPM is an existing method; this repository adapts it to YOLO11n and combines it with BatchNorm freezing. The contribution of projection versus BN freezing has **not** been separated yet.

### Results (3 seeds, mean +- std)

Std is the population standard deviation over seeds (`np.std`). Metrics are mAP@0.50 (%); forgetting is the mAP drop from the end of the stage where the domain was learned to the end of Stage 3.

| Method | Final 3-domain mAP@0.50 | Forgetting A | Forgetting B | Mean forgetting (A, B) | Forgetting A, 16 shared classes | Domain D mAP@0.50 | Domain D recall |
|---|---|---|---|---|---|---|---|
| Naive FT | 44.02 +- 3.09 | 75.58 +- 6.49 | 87.06 +- 5.05 | 81.32 +- 5.08 | 67.53 +- 8.49 | 48.53 +- 5.61 | 45.38 +- 7.85 |
| BN-stats freeze (invalid, see note) | 56.30 +- 3.87 | 0.00 | 0.00 | 0.00 | 0.00 | 37.52 +- 1.32 | 26.68 +- 3.85 |
| L2-SP anchor (lambda = 0.01) | 43.03 +- 8.17 | 84.19 +- 3.29 | 78.62 +- 19.10 | 81.40 +- 11.19 | 78.87 +- 4.43 | 49.24 +- 11.11 | 36.41 +- 9.35 |
| GPM + BN freeze | 59.43 +- 4.03 | 51.26 +- 4.03 | 67.29 +- 10.24 | 59.28 +- 6.34 | 40.25 +- 5.20 | 52.90 +- 4.73 | 43.68 +- 4.82 |

| Method | mAP@0.50 on C after Stage 3 | Forward transfer on C (vs. training on C only) | Layer-10 CKA (Stage 1 vs. 3, Domain A frames) | Layer-10 subspace similarity (top-10 PCA) |
|---|---|---|---|---|
| Naive FT | 97.21 +- 1.97 | +0.98 +- 1.66 | 0.8149 +- 0.0111 | 0.2213 +- 0.0154 |
| BN-stats freeze (invalid) | 33.15 +- 3.99 | -63.08 +- 1.27 | 1.0000 | 1.0000 |
| L2-SP anchor | 94.38 +- 2.54 | -1.85 +- 3.71 | 0.7825 +- 0.0170 | 0.2242 +- 0.0145 |
| GPM + BN freeze | 99.52 +- 0.34 | +3.29 +- 2.47 | 0.8532 +- 0.0782 | 0.5823 +- 0.0133 |

[Continual Learning Summary](docs/continual_cl_summary.png)

**Note on the BN-stats freeze row.** Its features are identical to the Stage-1 model (CKA and subspace similarity exactly 1.0000 with zero variance) and adaptation to Domain C failed (33.15% mAP@0.50). The weights did not change during adaptation, so the 0% forgetting is an artifact of a failed run, not evidence of stability. The cause is under investigation.

### Observations

- Naive fine-tuning forgets heavily: on average 81.3 points of mAP@0.50 on Domains A and B.
- GPM + BN freeze reduces mean forgetting to 59.3 points and forgetting of Domain A on shared classes from 67.5 to 40.3 points, and retains more of the top-10 feature subspace at layer 10 (0.58 vs. 0.22). Layer-10 CKA differs little (0.85 vs. 0.81, with larger seed variance for GPM).
- The L2-SP anchor with lambda = 0.01 behaves like naive fine-tuning; the anchor is probably too weak and was not tuned.
- Forward transfer from Stage-1 pretraining is close to zero for all valid methods compared with fine-tuning on Domain C alone.
- On the independent Domain D all methods reach only 37-53% mAP@0.50, versus 94-99% in-domain on Domain C. Differences between methods on Domain D are within seed variance.

### Limitations

- Three seeds, small validation sets (45 and 59 images in Domains B and C) and highly correlated frames from short recordings; differences between methods should be treated as preliminary.
- One signer and one setup per webcam domain; B and C differ in classes, not only in appearance.
- No ablation yet that separates gradient projection from BatchNorm freezing, no tuned L2-SP strength, and no joint-training upper bound.
- CKA and principal-angle similarity are computed on global-average-pooled features of one layer (150 frames per domain), so they are coarse indicators of representation drift.
- The models released on Hugging Face were validated on random in-domain splits; the gap between in-domain validation and the independent Domain D above shows that those validation numbers overestimate cross-domain performance.

### Planned follow-ups

- Diagnose and fix the BN-stats freeze run.
- Add a GPM-only arm and a BN-freeze arm with frozen affine parameters.
- Tune the L2-SP strength.
- Report Stage-1 and train-on-C-only baselines on Domain D, plus a joint-training reference.
- Use more seeds and report paired differences.

### Reproduce

```bash
# 1. Build dHash-deduplicated domain splits (Hamming distance >= 6)
python3 scripts/build_and_audit_splits.py

# 2. Run the 3-seed sequential adaptation benchmark
python3 scripts/run_continual_experiment.py \
  --seeds 0 1 2 \
  --epochs-stage1 20 \
  --epochs-adapt 10 \
  --svd-energy 0.90 \
  --batch 32 \
  --imgsz 416
```

Outputs are written to `results/continual_exp/` (`continual_experiment_results.json`, `summary_table.csv`, `continual_cl_summary.png`).

## Standard Detector Setup & Quickstart

### Dataset

We use the [ASL Alphabet dataset](https://www.kaggle.com/datasets/dorukdemirci/asl-alphabet-dataset) (A-Y, no J/Z) together with unified digits/letters corpora and multi-session webcam recordings. Download and unzip it so that the root folder `asl-alphabet-dataset/` contains subfolders such as `A-samples/`, `B-samples/`, and so on.

### Convert to YOLO format (MediaPipe boxes)

```bash
pip install -r requirements.txt
make prepare-data
```

This creates `datasets/asl_yolo_mp/` with train/val splits and visualizations under `vis/`.

### Train

```bash
make train
```

Weights and metrics are saved under `runs/detect/asl_yolo11n_mp/`.

### Quick QA: visualize bounding boxes

```bash
make visualize
```

### Inference (webcam)

```bash
make infer
```
