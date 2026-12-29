from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

COMMON_22_CLASSES = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "L",
    "P",
    "R",
    "S",
    "T",
    "U",
]
SESSION_1_CLASSES = {"A", "B", "C", "D", "E", "F"}
SESSION_2_CLASSES = {
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "L",
    "P",
    "R",
    "S",
    "T",
    "U",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leak-free continual learning splits with strict dHash deduplication."
    )
    parser.add_argument(
        "--source-1", type=Path, default=Path("datasets/asl-alphabet-dataset")
    )
    parser.add_argument(
        "--source-2", type=Path, default=Path("datasets/asl_unified_dataset")
    )
    parser.add_argument(
        "--webcam-root", type=Path, default=Path("datasets/webcam_data")
    )
    parser.add_argument(
        "--heldout-root", type=Path, default=Path("datasets/webcam_test_shared")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("datasets/continual_domains")
    )
    parser.add_argument(
        "--hand-landmarker", type=Path, default=Path("models/hand_landmarker.task")
    )
    parser.add_argument("--guard-frames", type=int, default=25)
    parser.add_argument("--val-ratio", type=float, default=0.30)
    parser.add_argument("--max-studio-per-class", type=int, default=250)
    parser.add_argument(
        "--dhash-min-dist",
        type=int,
        default=6,
        help="Minimum Hamming distance between train and val/test dHashes.",
    )
    return parser.parse_args()


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def detect_hand_box(
    image_bgr: np.ndarray, landmarker
) -> tuple[float, float, float, float] | None:
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(mp_img)
    if not res.hand_landmarks:
        return None

    lms = res.hand_landmarks[0]
    xs = [lm.x * w for lm in lms]
    ys = [lm.y * h for lm in lms]
    x1, x2 = max(0.0, min(xs)), min(float(w - 1), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(h - 1), max(ys))
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1 = max(0.0, x1 - 0.12 * bw)
    y1 = max(0.0, y1 - 0.12 * bh)
    x2 = min(float(w - 1), x2 + 0.12 * bw)
    y2 = min(float(h - 1), y2 + 0.12 * bh)
    return (
        ((x1 + x2) / 2.0) / w,
        ((y1 + y2) / 2.0) / h,
        max(1.0, x2 - x1) / w,
        max(1.0, y2 - y1) / h,
    )


def collect_samples(args: argparse.Namespace) -> list[dict]:
    samples: list[dict] = []
    hand_re = re.compile(r"^hand(\d+)_", re.IGNORECASE)

    # 1. Domain A: Studio (subject-disjoint hand5 -> val for source_2; strided/block for source_1)
    for cls in COMMON_22_CLASSES:
        s2_dir = args.source_2 / cls.lower()
        if s2_dir.is_dir():
            for p in sorted(s2_dir.iterdir()):
                if p.suffix.lower() in IMAGE_SUFFIXES:
                    m = hand_re.match(p.stem)
                    split = "val" if (m and m.group(1) == "5") else "train"
                    samples.append(
                        {
                            "domain": "domain_a_studio",
                            "split": split,
                            "class_name": cls,
                            "path": p,
                        }
                    )

        s1_dir = args.source_1 / f"{cls}-samples"
        if s1_dir.is_dir():
            # Sample across the full 3000-image range (step=10) so val captures different studio lighting series
            s1_files = [
                p
                for p in sorted(s1_dir.iterdir())
                if p.suffix.lower() in IMAGE_SUFFIXES
            ][::10][: args.max_studio_per_class]
            cut = int(len(s1_files) * (1.0 - args.val_ratio))
            for idx, p in enumerate(s1_files):
                samples.append(
                    {
                        "domain": "domain_a_studio",
                        "split": "train" if idx < cut else "val",
                        "class_name": cls,
                        "path": p,
                    }
                )

    # 2. Domain B (Webcam S1: A-F) & Domain C (Webcam S2: 0-9, L, P, R, S, T, U)
    gestures_dir = args.webcam_root / "webcam_gestures"
    for cls in COMMON_22_CLASSES:
        cls_dir = gestures_dir / cls
        if not cls_dir.is_dir():
            continue

        domain_name = (
            "domain_b_webcam_s1" if cls in SESSION_1_CLASSES else "domain_c_webcam_s2"
        )
        files = [
            p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES
        ]
        n = len(files)
        val_len = max(15, int(n * args.val_ratio))
        train_end = n - val_len - args.guard_frames
        val_start = n - val_len

        for idx, p in enumerate(files):
            if idx < train_end:
                samples.append(
                    {
                        "domain": domain_name,
                        "split": "train",
                        "class_name": cls,
                        "path": p,
                    }
                )
            elif idx >= val_start:
                samples.append(
                    {
                        "domain": domain_name,
                        "split": "val",
                        "class_name": cls,
                        "path": p,
                    }
                )

    # Background frames split across Domains B & C
    bg_dir = args.webcam_root / "webcam_bg"
    if bg_dir.is_dir():
        bg_files = [
            p for p in sorted(bg_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES
        ]
        half = len(bg_files) // 2
        for domain_name, subset in [
            ("domain_b_webcam_s1", bg_files[:half]),
            ("domain_c_webcam_s2", bg_files[half:]),
        ]:
            n_bg = len(subset)
            val_len = max(8, int(n_bg * args.val_ratio))
            for idx, p in enumerate(subset):
                if idx < n_bg - val_len - 10:
                    samples.append(
                        {
                            "domain": domain_name,
                            "split": "train",
                            "class_name": None,
                            "path": p,
                        }
                    )
                elif idx >= n_bg - val_len:
                    samples.append(
                        {
                            "domain": domain_name,
                            "split": "val",
                            "class_name": None,
                            "path": p,
                        }
                    )

    # 3. Domain D: External held-out test-only benchmark (St. Petersburg, webcam_test_shared)
    if args.heldout_root.is_dir():
        ho_gest = args.heldout_root / "webcam_gestures"
        if ho_gest.is_dir():
            for cls in COMMON_22_CLASSES:
                cls_dir = ho_gest / cls
                if cls_dir.is_dir():
                    for p in sorted(cls_dir.iterdir()):
                        if p.suffix.lower() in IMAGE_SUFFIXES:
                            samples.append(
                                {
                                    "domain": "domain_d_heldout_test",
                                    "split": "val",
                                    "class_name": cls,
                                    "path": p,
                                }
                            )

        ho_bg = args.heldout_root / "webcam_bg"
        if ho_bg.is_dir():
            for p in sorted(ho_bg.iterdir()):
                if p.suffix.lower() in IMAGE_SUFFIXES:
                    samples.append(
                        {
                            "domain": "domain_d_heldout_test",
                            "split": "val",
                            "class_name": None,
                            "path": p,
                        }
                    )

    return samples


def write_domain_yaml(domain_dir: Path, has_train: bool = True) -> None:
    names_str = ", ".join(f"'{c}'" for c in COMMON_22_CLASSES)
    train_rel = "images/train" if has_train else "images/val"
    (domain_dir / "data.yaml").write_text(
        f"path: {domain_dir.resolve()}\n"
        f"train: {train_rel}\n"
        f"val: images/val\n"
        f"nc: {len(COMMON_22_CLASSES)}\n"
        f"names: [{names_str}]\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.output_root.exists():
        shutil.rmtree(args.output_root)

    train_domains = ["domain_a_studio", "domain_b_webcam_s1", "domain_c_webcam_s2"]
    all_domains = train_domains + ["domain_d_heldout_test"]

    for d in all_domains:
        has_tr = d in train_domains
        if has_tr:
            (args.output_root / d / "images" / "train").mkdir(
                parents=True, exist_ok=True
            )
            (args.output_root / d / "labels" / "train").mkdir(
                parents=True, exist_ok=True
            )
        (args.output_root / d / "images" / "val").mkdir(parents=True, exist_ok=True)
        (args.output_root / d / "labels" / "val").mkdir(parents=True, exist_ok=True)
        write_domain_yaml(args.output_root / d, has_train=has_tr)

    class_to_id = {c: i for i, c in enumerate(COMMON_22_CLASSES)}
    samples = collect_samples(args)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.hand_landmarker)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.45,
    )

    skipped_by_class: dict[str, Counter] = defaultdict(Counter)
    train_hashes_by_domain: dict[str, list[int]] = defaultdict(list)
    val_candidates: list[tuple[int, dict]] = []
    purged_val_dups: Counter = Counter()
    kept_val_hashes: dict[str, list[int]] = defaultdict(list)

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        # Pass 1: process all TRAIN samples first and collect their dHashes
        for idx, item in enumerate(samples):
            if item["split"] != "train":
                val_candidates.append((idx, item))
                continue

            domain, cls, src_path = item["domain"], item["class_name"], item["path"]
            img = cv2.imread(str(src_path))
            if img is None:
                continue

            dhash = compute_dhash(img)
            # Intra-train temporal deduplication (skip near-identical consecutive frames, dist <= 3)
            if any(
                hamming_distance(dhash, h_prev) <= 3
                for h_prev in train_hashes_by_domain[domain][-15:]
            ):
                continue

            out_stem = f"{domain}_{cls or 'BG'}_{idx:06d}"
            out_img = args.output_root / domain / "images" / "train" / f"{out_stem}.jpg"
            out_lbl = args.output_root / domain / "labels" / "train" / f"{out_stem}.txt"

            if cls is None:
                cv2.imwrite(str(out_img), img)
                out_lbl.write_text("", encoding="utf-8")
                train_hashes_by_domain[domain].append(dhash)
                continue

            box = detect_hand_box(img, landmarker)
            if box is None:
                if "cropped" in src_path.stem.lower():
                    box = (0.5, 0.5, 0.88, 0.88)
                else:
                    skipped_by_class[domain][cls] += 1
                    continue

            cv2.imwrite(str(out_img), img)
            xc, yc, nw, nh = box
            out_lbl.write_text(
                f"{class_to_id[cls]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n",
                encoding="utf-8",
            )
            train_hashes_by_domain[domain].append(dhash)

        # Pass 2: process VAL / HELD-OUT samples, purging any frame within dhash_min_dist of train samples
        all_train_hashes = [
            h for h_list in train_hashes_by_domain.values() for h in h_list
        ]

        for idx, item in val_candidates:
            domain, cls, src_path = item["domain"], item["class_name"], item["path"]
            img = cv2.imread(str(src_path))
            if img is None:
                continue

            dhash = compute_dhash(img)
            # Strict minimum Hamming distance against training frames (all domains for held-out test)
            ref_hashes = train_hashes_by_domain.get(domain, all_train_hashes)
            if any(
                hamming_distance(dhash, h_tr) < args.dhash_min_dist
                for h_tr in ref_hashes
            ):
                purged_val_dups[domain] += 1
                continue

            # Deduplicate within val itself (keep diverse validation frames)
            if domain != "domain_d_heldout_test" and any(
                hamming_distance(dhash, h_v) <= 3 for h_v in kept_val_hashes[domain]
            ):
                continue

            out_stem = f"{domain}_{cls or 'BG'}_{idx:06d}"
            out_img = args.output_root / domain / "images" / "val" / f"{out_stem}.jpg"
            out_lbl = args.output_root / domain / "labels" / "val" / f"{out_stem}.txt"

            if cls is None:
                cv2.imwrite(str(out_img), img)
                out_lbl.write_text("", encoding="utf-8")
                kept_val_hashes[domain].append(dhash)
                continue

            box = detect_hand_box(img, landmarker)
            if box is None:
                if "cropped" in src_path.stem.lower():
                    box = (0.5, 0.5, 0.88, 0.88)
                else:
                    skipped_by_class[domain][cls] += 1
                    continue

            cv2.imwrite(str(out_img), img)
            xc, yc, nw, nh = box
            out_lbl.write_text(
                f"{class_to_id[cls]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n",
                encoding="utf-8",
            )
            kept_val_hashes[domain].append(dhash)

    print("\n=== 1. Class Distribution per Domain & Split (including BG) ===")
    for d in all_domains:
        splits = ("train", "val") if d in train_domains else ("val",)
        for s in splits:
            c: Counter = Counter()
            for f in (args.output_root / d / "labels" / s).glob("*.txt"):
                t = f.read_text().split()
                lbl = COMMON_22_CLASSES[int(t[0])] if t else "BG"
                c[lbl] += 1
            print(f"{d} [{s}] (total={sum(c.values())}): {dict(sorted(c.items()))}")

    print("\n=== 2. Skipped (No MediaPipe Box) by Class ===")
    for d in all_domains:
        print(f"{d}: {dict(sorted(skipped_by_class[d].items()))}")

    print("\n=== 3. Perceptual dHash Duplicate Audit (Post-Purge) ===")
    for d in all_domains:
        ref = train_hashes_by_domain.get(d, all_train_hashes)
        va = kept_val_hashes[d]
        near = sum(
            1
            for hv in va
            if any(hamming_distance(hv, ht) < args.dhash_min_dist for ht in ref)
        )
        min_d = min((hamming_distance(hv, ht) for hv in va for ht in ref), default=64)
        print(
            f"{d}: val={len(va)}, purged_near_dups={purged_val_dups[d]}, "
            f"remaining_near_dups={near}, min_hamming_dist={min_d}"
        )


if __name__ == "__main__":
    main()
