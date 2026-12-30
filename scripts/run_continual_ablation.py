"""Exemplar-free continual learning benchmark and ablation on ASL domains with YOLO11n.

Stages: A (studio) -> B (webcam S1) -> C (webcam S2); D (held-out) is evaluation only.
Arms:   naive_ft | bn_stats_only | bn_full_freeze | l2sp | gpm_only | gpm_bn
Refs:   stage1 (A only) | scratch_c (C only) | joint_abc (A+B+C upper bound)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

DOM_A, DOM_B, DOM_C, DOM_D = (
    "domain_a_studio",
    "domain_b_webcam_s1",
    "domain_c_webcam_s2",
    "domain_d_heldout_test",
)
TRAIN_DOMAINS = [DOM_A, DOM_B, DOM_C]
EVAL_DOMAINS = TRAIN_DOMAINS + [DOM_D]
SESSION_1 = {"A", "B", "C", "D", "E", "F"}
SESSION_2 = {
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "L", "P", "R", "S", "T", "U",
}
COMMON_22_CLASSES = sorted(SESSION_1 | SESSION_2)
FEATURE_LAYERS = (4, 6, 10)  # P3, P4, P5 backbone features feeding the neck
MAX_PROJ_LAYER = 22  # project convs of layers 0..22 (Detect head = 23 is left free)

METHODS = (
    "naive_ft",
    "bn_stats_only",
    "bn_full_freeze",
    "l2sp",
    "gpm_only",
    "gpm_bn",
)
LABELS = {
    "naive_ft": "Naive FT",
    "bn_stats_only": "BN-stats only",
    "bn_full_freeze": "BN-full freeze",
    "l2sp": "L2-SP anchor",
    "gpm_only": "GPM only",
    "gpm_bn": "GPM + BN freeze",
}
COLORS = {
    "naive_ft": "#d9534f",
    "bn_stats_only": "#f0ad4e",
    "bn_full_freeze": "#9b59b6",
    "l2sp": "#5cb85c",
    "gpm_only": "#17a2b8",
    "gpm_bn": "#0275d8",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exemplar-free continual learning ablation (YOLO11n, ASL domains)."
    )
    p.add_argument("--data-root", type=Path, default=Path("datasets/continual_domains"))
    p.add_argument("--base-model", type=str, default="yolo11n.pt")
    p.add_argument("--work-dir", type=Path, default=Path("runs/continual_exp"))
    p.add_argument("--results-dir", type=Path, default=Path("results/continual_exp"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--methods", type=str, nargs="+", default=list(METHODS), choices=list(METHODS)
    )
    p.add_argument("--epochs-stage1", type=int, default=20)
    p.add_argument("--epochs-adapt", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--lr-adapt", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--clip-norm", type=float, default=2.0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--l2sp-lambda", type=float, default=1.0)
    p.add_argument("--svd-energy", type=float, default=0.90)
    p.add_argument("--n-basis-images", type=int, default=128)
    p.add_argument("--n-embed-images", type=int, default=150)
    p.add_argument("--subspace-rank", type=int, default=10)
    p.add_argument("--no-scratch", action="store_true")
    p.add_argument("--no-joint", action="store_true")
    p.add_argument("--reuse", action="store_true")
    return p.parse_args()


# ----------------------------------------------------------------------------- data helpers
def class_token(path: Path) -> str:
    parts = path.stem.rsplit("_", 2)
    return parts[-2] if len(parts) >= 2 else "NA"


def stratified_sample(paths: list[Path], n: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(paths):
        groups[class_token(p)].append(p)
    for g in groups.values():
        rng.shuffle(g)
    keys = sorted(groups)
    out: list[Path] = []
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return sorted(out)


def list_images(data_root: Path, domain: str, split: str) -> list[Path]:
    d = data_root / domain / "images" / split
    return [p for p in sorted(d.glob("*")) if p.suffix.lower() in IMAGE_SUFFIXES]


def load_tensor(paths: list[Path], imgsz: int) -> torch.Tensor | None:
    arrs = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(img, (imgsz, imgsz)), cv2.COLOR_BGR2RGB)
        arrs.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0))
    return torch.stack(arrs) if arrs else None


def iter_batches(paths: list[Path], imgsz: int, bs: int = 16):
    for i in range(0, len(paths), bs):
        t = load_tensor(paths[i : i + bs], imgsz)
        if t is not None:
            yield t


def build_joint_yaml(data_root: Path) -> Path:
    """Create a joint A+B+C training YAML without duplicating image files."""
    joint_dir = data_root / "_joint_abc"
    joint_dir.mkdir(parents=True, exist_ok=True)
    train_txt = joint_dir / "train_all.txt"
    val_txt = joint_dir / "val_all.txt"

    train_lines = [
        str(p.resolve()) for d in TRAIN_DOMAINS for p in list_images(data_root, d, "train")
    ]
    val_lines = [
        str(p.resolve()) for d in TRAIN_DOMAINS for p in list_images(data_root, d, "val")
    ]
    train_txt.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    names_str = ", ".join(f"'{c}'" for c in COMMON_22_CLASSES)
    yaml_path = joint_dir / "data.yaml"
    yaml_path.write_text(
        f"train: {train_txt.resolve()}\n"
        f"val: {val_txt.resolve()}\n"
        f"nc: {len(COMMON_22_CLASSES)}\n"
        f"names: [{names_str}]\n",
        encoding="utf-8",
    )
    return yaml_path


# ----------------------------------------------------------------------------- representation metrics
def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X.astype(np.float64) - X.mean(0, keepdims=True)
    Y = Y.astype(np.float64) - Y.mean(0, keepdims=True)
    hxy = np.linalg.norm(X.T @ Y, ord="fro") ** 2
    hxx = np.linalg.norm(X.T @ X, ord="fro")
    hyy = np.linalg.norm(Y.T @ Y, ord="fro")
    return float(hxy / max(hxx * hyy, 1e-12))


def top_subspace(X: np.ndarray, r: int) -> np.ndarray:
    Xc = X.astype(np.float64) - X.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return vt[: min(r, vt.shape[0])].T


def subspace_similarity(Xa: np.ndarray, Xb: np.ndarray, r: int) -> float:
    Ua, Ub = top_subspace(Xa, r), top_subspace(Xb, r)
    k = min(Ua.shape[1], Ub.shape[1])
    s = np.linalg.svd(Ua[:, :k].T @ Ub[:, :k], compute_uv=False)
    return float(np.mean(np.clip(s, 0.0, 1.0) ** 2))


@torch.inference_mode()
def extract_features(
    weights: Path, paths: list[Path], imgsz: int, device: str
) -> dict[int, np.ndarray]:
    net = YOLO(str(weights)).model.to(device).float().eval()
    store: dict[int, list[torch.Tensor]] = {layer: [] for layer in FEATURE_LAYERS}
    hooks = [
        net.model[layer].register_forward_hook(
            lambda _m, _i, out, layer=layer: store[layer].append(
                out.float().mean(dim=(2, 3)).cpu()
            )
        )
        for layer in FEATURE_LAYERS
    ]
    try:
        for batch in iter_batches(paths, imgsz):
            net(batch.to(device))
    finally:
        for h in hooks:
            h.remove()
    return {layer: torch.cat(v).numpy() for layer, v in store.items()}


# ----------------------------------------------------------------------------- GPM bases
def target_convs(model: nn.Module) -> dict[str, nn.Conv2d]:
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and m.groups == 1 and name.startswith("model."):
            idx = name.split(".")[1]
            if idx.isdigit() and int(idx) <= MAX_PROJ_LAYER:
                out[name] = m
    return out


@torch.inference_mode()
def collect_bases(
    weights: Path,
    paths: list[Path],
    imgsz: int,
    device: str,
    old: dict[str, torch.Tensor] | None,
    energy: float,
    rows_per_batch: int = 2000,
) -> dict[str, torch.Tensor]:
    net = YOLO(str(weights)).model.to(device).float().eval()
    convs = target_convs(net)
    feats: dict[str, list[torch.Tensor]] = {n: [] for n in convs}

    def make_hook(name: str):
        def hook(mod: nn.Conv2d, inp, _out):
            cols = F.unfold(
                inp[0].float(),
                kernel_size=mod.kernel_size,
                dilation=mod.dilation,
                padding=mod.padding,
                stride=mod.stride,
            )
            cols = cols.permute(0, 2, 1).reshape(-1, cols.shape[1])
            sel = torch.randperm(cols.shape[0], device=cols.device)[:rows_per_batch]
            feats[name].append(cols[sel].cpu())

        return hook

    hooks = [m.register_forward_hook(make_hook(n)) for n, m in convs.items()]
    try:
        for batch in iter_batches(paths, imgsz):
            net(batch.to(device))
    finally:
        for h in hooks:
            h.remove()

    bases: dict[str, torch.Tensor] = {}
    for name, chunks in feats.items():
        X = torch.cat(chunks).T.double()
        total = X.pow(2).sum()
        if old is not None and name in old:
            U_old = old[name].double()
            proj = U_old.T @ X
            acc0 = proj.pow(2).sum()
            X = X - U_old @ proj
        else:
            U_old, acc0 = None, torch.zeros((), dtype=torch.float64)
        cov = X @ X.T
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals, evecs = evals[order].clamp_min(0), evecs[:, order]
        cum = acc0 + evals.cumsum(0)
        k = min(int((cum < energy * total).sum().item()) + 1, evals.numel())
        U_new = evecs[:, :k]
        U = torch.cat([U_old, U_new], dim=1) if U_old is not None else U_new
        bases[name] = U.float().cpu()
    return bases


# ----------------------------------------------------------------------------- trainers
def bn_eval_callback(trainer) -> None:
    for m in trainer.model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def make_trainer(method: str, bases=None, ref=None, lam: float = 0.0, clip_norm: float = 2.0):
    class CLTrainer(DetectionTrainer):
        _checked = False
        _U: dict[str, torch.Tensor] = {}

        def optimizer_step(self):
            self.scaler.unscale_(self.optimizer)
            self.cl_modify_grads()
            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=clip_norm)
            if not torch.isfinite(total_norm):
                self.optimizer.zero_grad()
                self.scaler.update()
                return
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.ema:
                self.ema.update(self.model)

        def cl_modify_grads(self):
            params = dict(self.model.named_parameters())

            if method in ("bn_full_freeze", "gpm_bn"):
                for m in self.model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        for p in m.parameters():
                            if p.grad is not None:
                                p.grad.zero_()

            if method == "l2sp" and ref is not None:
                for n, p in params.items():
                    r = ref.get(n)
                    if p.grad is not None and r is not None and r.shape == p.shape:
                        p.grad.add_(lam * (p.data - r.to(p.device)))

            if method in ("gpm_only", "gpm_bn") and bases is not None:
                worst = 0.0
                for n, U in bases.items():
                    w = params.get(n + ".weight")
                    if w is None or w.grad is None:
                        continue
                    if n not in self._U:
                        self._U[n] = U.to(w.device)
                    Ud = self._U[n]
                    g = w.grad.reshape(w.shape[0], -1)
                    g_new = g - (g @ Ud) @ Ud.T
                    if not self._checked:
                        worst = max(
                            worst, float((g_new @ Ud).norm() / (g.norm() + 1e-12))
                        )
                    w.grad.copy_(g_new.view_as(w))
                if not self._checked:
                    print(
                        f"[{method}] max ||g_proj U|| / ||g|| after projection: {worst:.2e}"
                    )
                    type(self)._checked = True

    return CLTrainer


def run_train(
    init: Path | str,
    data_yaml: Path,
    run_dir: Path,
    epochs: int,
    args: argparse.Namespace,
    seed: int,
    method: str = "naive_ft",
    bases=None,
    adapt: bool = True,
) -> Path:
    run_dir = run_dir.resolve()
    best = run_dir / "weights" / "best.pt"
    if args.reuse and best.exists():
        return best

    yolo_device = (
        args.device.replace("cuda:", "") if args.device.startswith("cuda:") else args.device
    )
    yolo = YOLO(str(init))
    ref = None
    if method == "l2sp":
        ref = {n: p.detach().cpu().clone() for n, p in yolo.model.named_parameters()}
    if method in ("bn_stats_only", "bn_full_freeze", "gpm_bn"):
        yolo.add_callback("on_train_batch_start", bn_eval_callback)

    kwargs = {
        "data": str(data_yaml),
        "epochs": epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": yolo_device,
        "workers": args.workers,
        "project": str(run_dir.parent),
        "name": run_dir.name,
        "exist_ok": True,
        "seed": seed,
        "verbose": False,
        "plots": False,
    }
    if adapt:
        kwargs.update(
            optimizer="SGD",
            lr0=args.lr_adapt,
            momentum=0.9,
            weight_decay=0.0,
            lrf=0.1,
            warmup_epochs=args.warmup_epochs,
        )
        if args.no_amp:
            kwargs["amp"] = False
        kwargs["trainer"] = make_trainer(
            method, bases=bases, ref=ref, lam=args.l2sp_lambda, clip_norm=args.clip_norm
        )
    yolo.train(**kwargs)

    out = Path(yolo.trainer.best)
    return out if out.exists() else Path(yolo.trainer.last)


# ----------------------------------------------------------------------------- evaluation
def evaluate(weights: Path, args: argparse.Namespace) -> dict[str, dict]:
    yolo_device = (
        args.device.replace("cuda:", "") if args.device.startswith("cuda:") else args.device
    )
    yolo = YOLO(str(weights))
    out: dict[str, dict] = {}
    for d in EVAL_DOMAINS:
        res = yolo.val(
            data=str(args.data_root / d / "data.yaml"),
            imgsz=args.imgsz,
            batch=args.batch,
            device=yolo_device,
            verbose=False,
            plots=False,
        )
        names = res.names
        per_class = {
            names[int(i)]: float(a)
            for i, a in zip(res.box.ap_class_index, res.box.ap50)
        }
        out[d] = {
            "map50": float(res.box.map50),
            "map50_95": float(res.box.map),
            "precision": float(res.box.mp),
            "recall": float(res.box.mr),
            "per_class": per_class,
        }
    return out


def sub_map(ev: dict, classes: set[str]) -> float:
    vals = [v for k, v in ev["per_class"].items() if k in classes]
    return float(np.mean(vals)) if vals else float("nan")


# ----------------------------------------------------------------------------- one seed
def run_seed(seed: int, args: argparse.Namespace, joint_yaml: Path | None) -> dict:
    sd = args.work_dir / f"seed{seed}"
    yaml = {d: args.data_root / d / "data.yaml" for d in EVAL_DOMAINS}
    embed_paths = {
        d: stratified_sample(
            list_images(args.data_root, d, "val"), args.n_embed_images, seed=0
        )
        for d in TRAIN_DOMAINS
    }

    print(f"\n##### seed {seed}: Stage 1 (Domain A) #####")
    s1 = run_train(
        args.base_model,
        yaml[DOM_A],
        sd / "stage1_a",
        args.epochs_stage1,
        args,
        seed,
        adapt=False,
    )
    s1_eval = evaluate(s1, args)
    feats_s1 = {
        d: extract_features(s1, embed_paths[d], args.imgsz, args.device)
        for d in TRAIN_DOMAINS
    }

    need_gpm = any(m in ("gpm_only", "gpm_bn") for m in args.methods)
    bases_a = None
    if need_gpm:
        a_train = stratified_sample(
            list_images(args.data_root, DOM_A, "train"), args.n_basis_images, seed
        )
        bases_a = collect_bases(
            s1, a_train, args.imgsz, args.device, None, args.svd_energy
        )

    scratch_eval = None
    if not args.no_scratch:
        print(f"\n##### seed {seed}: reference, Domain C from scratch #####")
        sc = run_train(
            args.base_model,
            yaml[DOM_C],
            sd / "scratch_c",
            args.epochs_adapt,
            args,
            seed,
            method="naive_ft",
        )
        scratch_eval = evaluate(sc, args)

    joint_eval = None
    if not args.no_joint and joint_yaml is not None:
        print(f"\n##### seed {seed}: upper bound, joint A+B+C #####")
        jt = run_train(
            args.base_model,
            joint_yaml,
            sd / "joint_abc",
            args.epochs_stage1,
            args,
            seed,
            adapt=False,
        )
        joint_eval = evaluate(jt, args)

    runs: dict[str, dict] = {}
    for method in args.methods:
        print(f"\n##### seed {seed}: method {method} #####")
        run_tag = f"l2sp_lam{args.l2sp_lambda:g}" if method == "l2sp" else method
        s2 = run_train(
            s1,
            yaml[DOM_B],
            sd / f"{run_tag}_s2_b",
            args.epochs_adapt,
            args,
            seed,
            method,
            bases_a,
        )
        s2_eval = evaluate(s2, args)

        bases_ab = None
        if method in ("gpm_only", "gpm_bn"):
            b_train = stratified_sample(
                list_images(args.data_root, DOM_B, "train"), args.n_basis_images, seed
            )
            bases_ab = collect_bases(
                s2, b_train, args.imgsz, args.device, bases_a, args.svd_energy
            )

        s3 = run_train(
            s2,
            yaml[DOM_C],
            sd / f"{run_tag}_s3_c",
            args.epochs_adapt,
            args,
            seed,
            method,
            bases_ab,
        )
        s3_eval = evaluate(s3, args)

        feats_s3 = {
            d: extract_features(s3, embed_paths[d], args.imgsz, args.device)
            for d in TRAIN_DOMAINS
        }
        cka_13 = {
            d: {
                str(layer): linear_cka(feats_s1[d][layer], feats_s3[d][layer])
                for layer in FEATURE_LAYERS
            }
            for d in TRAIN_DOMAINS
        }
        sub_drift = {
            d: {
                str(layer): subspace_similarity(
                    feats_s1[d][layer], feats_s3[d][layer], args.subspace_rank
                )
                for layer in FEATURE_LAYERS
            }
            for d in TRAIN_DOMAINS
        }

        summary = {
            "final_avg_map50": float(
                np.mean([s3_eval[d]["map50"] for d in TRAIN_DOMAINS])
            ),
            "forgetting_A": s1_eval[DOM_A]["map50"] - s3_eval[DOM_A]["map50"],
            "forgetting_B": s2_eval[DOM_B]["map50"] - s3_eval[DOM_B]["map50"],
            "forgetting_A_sess1_classes": sub_map(s1_eval[DOM_A], SESSION_1)
            - sub_map(s3_eval[DOM_A], SESSION_1),
            "forgetting_A_sess2_classes": sub_map(s1_eval[DOM_A], SESSION_2)
            - sub_map(s3_eval[DOM_A], SESSION_2),
            "map50_C_final": s3_eval[DOM_C]["map50"],
            "map50_D_stage1": s1_eval[DOM_D]["map50"],
            "map50_D_final": s3_eval[DOM_D]["map50"],
            "recall_D_final": s3_eval[DOM_D]["recall"],
            "cka_A_layer4_s1_s3": cka_13[DOM_A]["4"],
            "cka_A_layer6_s1_s3": cka_13[DOM_A]["6"],
            "cka_A_layer10_s1_s3": cka_13[DOM_A]["10"],
            "subspace_sim_A_layer4": sub_drift[DOM_A]["4"],
            "subspace_sim_A_layer6": sub_drift[DOM_A]["6"],
            "subspace_sim_A_layer10": sub_drift[DOM_A]["10"],
        }
        summary["mean_forgetting"] = 0.5 * (
            summary["forgetting_A"] + summary["forgetting_B"]
        )
        if scratch_eval is not None:
            summary["map50_D_scratch_c"] = scratch_eval[DOM_D]["map50"]
            summary["forward_transfer_C"] = (
                s3_eval[DOM_C]["map50"] - scratch_eval[DOM_C]["map50"]
            )
        if joint_eval is not None:
            summary["joint_avg_map50"] = float(
                np.mean([joint_eval[d]["map50"] for d in TRAIN_DOMAINS])
            )
            summary["map50_D_joint"] = joint_eval[DOM_D]["map50"]

        runs[method] = {
            "stage2_eval": s2_eval,
            "stage3_eval": s3_eval,
            "cka_s1_s3": cka_13,
            "subspace_sim_s1_s3": sub_drift,
            "summary": summary,
        }

    # Paired differences vs naive_ft within the same seed
    if "naive_ft" in runs:
        naive_sum = runs["naive_ft"]["summary"]
        for rdata in runs.values():
            s = rdata["summary"]
            s["paired_gain_avg_map50_vs_naive"] = (
                s["final_avg_map50"] - naive_sum["final_avg_map50"]
            )
            s["paired_reduction_forgetting_A_shared_vs_naive"] = (
                naive_sum["forgetting_A_sess2_classes"] - s["forgetting_A_sess2_classes"]
            )

    return {
        "stage1_eval": s1_eval,
        "scratch_c_eval": scratch_eval,
        "joint_abc_eval": joint_eval,
        "runs": runs,
    }


# ----------------------------------------------------------------------------- aggregation
def aggregate(
    results: dict, methods: list[str]
) -> dict[str, dict[str, tuple[float, float, int]]]:
    table: dict[str, dict[str, tuple[float, float, int]]] = {}
    for m in methods:
        keys: set[str] = set()
        for s in results["seeds"].values():
            keys |= set(s["runs"][m]["summary"].keys())
        table[m] = {}
        for k in sorted(keys):
            vals = [
                s["runs"][m]["summary"][k]
                for s in results["seeds"].values()
                if k in s["runs"][m]["summary"]
            ]
            vals = [v for v in vals if not np.isnan(v)]
            if vals:
                ddof = 1 if len(vals) > 1 else 0
                table[m][k] = (
                    float(np.mean(vals)),
                    float(np.std(vals, ddof=ddof)),
                    len(vals),
                )
    return table


def save_table(table: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "metric", "mean", "std_ddof1", "n_seeds"])
        for m, metrics in table.items():
            for k, (mu, sd, n) in metrics.items():
                w.writerow([m, k, f"{mu:.4f}", f"{sd:.4f}", n])


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    joint_yaml = None if args.no_joint else build_joint_yaml(args.data_root)

    results: dict = {
        "config": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "seeds": {},
    }
    out_json = args.results_dir / "continual_ablation_results.json"

    for seed in args.seeds:
        results["seeds"][str(seed)] = run_seed(seed, args, joint_yaml)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    table = aggregate(results, list(args.methods))
    save_table(table, args.results_dir / "ablation_summary_table.csv")
    results["aggregate"] = {
        m: {k: list(v) for k, v in d.items()} for m, d in table.items()
    }
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Ablation Summary (mean +- sample std [ddof=1] over seeds) ===")
    for m, metrics in table.items():
        print(f"\n[{LABELS[m]}]")
        for k, (mu, sd, n) in metrics.items():
            print(f"  {k:44s} {mu:8.4f} +- {sd:.4f}  (n={n})")


if __name__ == "__main__":
    main()
