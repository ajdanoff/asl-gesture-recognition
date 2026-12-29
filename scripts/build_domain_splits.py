from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ALL_CLASS_NAMES = [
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
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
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
        description="Build leak-free continual learning domain splits (Studio -> Webcam S1 -> Webcam S2)."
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
        "--output-root", type=Path, default=Path("datasets/continual_domains")
    )
    parser.add_argument(
        "--hand-landmarker", type=Path, default=Path("models/hand_landmarker.task")
    )
    parser.add_argument(
        "--guard-frames",
        type=int,
        default=20,
        help="Buffer frames skipped between train and val in video sequences.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.25)
    parser.add_argument(
        "--max-studio-per-class",
        type=int,
        default=150,
        help="Cap per-class studio samples for fast reproducible training.",
    )
    return parser.parse_args()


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
    xc = ((x1 + x2) / 2.0) / w
    yc = ((y1 + y2) / 2.0) / h
    nw = max(1.0, x2 - x1) / w
    nh = max(1.0, y2 - y1) / h
    return xc, yc, nw, nh


def collect_studio_domain(
    source_1: Path,
    source_2: Path,
    max_per_class: int,
) -> list[dict]:
    """
    Domain A (Studio):
      - source_2 ('hand1_...' .. 'hand5_...'): Subject-disjoint split! hand1..hand4 -> train, hand5 -> val.
      - source_1 ('A-samples'): deterministic block split (first 80% -> train, last 20% -> val).
    """
    samples: list[dict] = []
    hand_re = re.compile(r"^hand(\d+)_", re.IGNORECASE)

    for cls in ALL_CLASS_NAMES:
        cls_items: list[dict] = []
        # Source 2 (subject-disjoint)
        s2_dir = source_2 / cls.lower()
        if s2_dir.is_dir():
            for p in sorted(s2_dir.iterdir()):
                if p.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                m = hand_re.match(p.stem)
                split = "val" if (m and m.group(1) == "5") else "train"
                cls_items.append(
                    {
                        "domain": "domain_a_studio",
                        "split": split,
                        "class_name": cls,
                        "path": p,
                    }
                )

        # Source 1 (contiguous block split without shuffling)
        s1_dir = source_1 / f"{cls}-samples"
        if s1_dir.is_dir():
            s1_files = [
                p
                for p in sorted(s1_dir.iterdir())
                if p.suffix.lower() in IMAGE_SUFFIXES
            ]
            s1_files = s1_files[:max_per_class]
            cut = int(len(s1_files) * 0.8)
            for idx, p in enumerate(s1_files):
                split = "train" if idx < cut else "val"
                cls_items.append(
                    {
                        "domain": "domain_a_studio",
                        "split": split,
                        "class_name": cls,
                        "path": p,
                    }
                )

        samples.extend(cls_items)
    return samples


def collect_webcam_domains(
    webcam_root: Path,
    guard_frames: int,
    val_ratio: float,
) -> list[dict]:
    """
    Domain B (Webcam Session 1: A-F, Sep 21) & Domain C (Webcam Session 2: 0-9, L, P, R, S, T, U, Sep 28).
    Uses strict temporal block splitting with a guard buffer to eliminate adjacent-frame leakage.
    """
    samples: list[dict] = []
    gestures_dir = webcam_root / "webcam_gestures"

    for cls in ALL_CLASS_NAMES:
        cls_dir = gestures_dir / cls
        if not cls_dir.is_dir():
            continue

        if cls in SESSION_1_CLASSES:
            domain_name = "domain_b_webcam_s1"
        elif cls in SESSION_2_CLASSES:
            domain_name = "domain_c_webcam_s2"
        else:
            continue

        files = [
            p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES
        ]
        n = len(files)
        if n <= guard_frames + 10:
            continue

        val_len = max(10, int(n * val_ratio))
        train_end = n - val_len - guard_frames
        val_start = n - val_len

        for idx, p in enumerate(files):
            if idx < train_end:
                split = "train"
            elif idx >= val_start:
                split = "val"
            else:
                continue  # Guard buffer frames dropped to prevent temporal leakage
            samples.append(
                {"domain": domain_name, "split": split, "class_name": cls, "path": p}
            )

    # Add negative background frames split deterministically across domains B & C
    bg_dir = webcam_root / "webcam_bg"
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
            val_len = max(5, int(n_bg * val_ratio))
            for idx, p in enumerate(subset):
                if idx < n_bg - val_len - 5:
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

    return samples


def write_domain_yaml(domain_dir: Path) -> None:
    names_str = ", ".join(f"'{c}'" for c in ALL_CLASS_NAMES)
    (domain_dir / "data.yaml").write_text(
        f"path: {domain_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(ALL_CLASS_NAMES)}\n"
        f"names: [{names_str}]\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if not args.hand_landmarker.is_file():
        raise FileNotFoundError(f"Missing MediaPipe model: {args.hand_landmarker}")

    if args.output_root.exists():
        shutil.rmtree(args.output_root)

    all_samples = collect_studio_domain(
        args.source_1, args.source_2, args.max_studio_per_class
    )
    all_samples.extend(
        collect_webcam_domains(args.webcam_root, args.guard_frames, args.val_ratio)
    )

    class_to_id = {c: i for i, c in enumerate(ALL_CLASS_NAMES)}
    domains = ["domain_a_studio", "domain_b_webcam_s1", "domain_c_webcam_s2"]

    for d in domains:
        for s in ("train", "val"):
            (args.output_root / d / "images" / s).mkdir(parents=True, exist_ok=True)
            (args.output_root / d / "labels" / s).mkdir(parents=True, exist_ok=True)
        write_domain_yaml(args.output_root / d)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.hand_landmarker)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.45,
    )

    stats = {d: {"train": 0, "val": 0, "skipped_no_box": 0} for d in domains}

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        for idx, item in enumerate(all_samples):
            domain = item["domain"]
            split = item["split"]
            cls = item["class_name"]
            src_path: Path = item["path"]

            img = cv2.imread(str(src_path))
            if img is None:
                continue

            out_stem = f"{domain}_{cls or 'BG'}_{idx:06d}"
            out_img = args.output_root / domain / "images" / split / f"{out_stem}.jpg"
            out_lbl = args.output_root / domain / "labels" / split / f"{out_stem}.txt"

            if cls is None:
                cv2.imwrite(str(out_img), img)
                out_lbl.write_text("", encoding="utf-8")
                stats[domain][split] += 1
                continue

            box = detect_hand_box(img, landmarker)
            if box is None:
                # For cropped studio datasets (source_2), fallback to full-frame centered box
                if "cropped" in src_path.stem.lower():
                    box = (0.5, 0.5, 0.88, 0.88)
                else:
                    stats[domain]["skipped_no_box"] += 1
                    continue

            cv2.imwrite(str(out_img), img)
            xc, yc, nw, nh = box
            out_lbl.write_text(
                f"{class_to_id[cls]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n",
                encoding="utf-8",
            )
            stats[domain][split] += 1

    manifest_path = args.output_root / "splits_summary.json"
    manifest_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Leak-free continual domain splits generated:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
