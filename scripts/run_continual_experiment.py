"""Exemplar-free continual learning benchmark on ASL domains with YOLO11n.

Stages: A (studio) -> B (webcam S1) -> C (webcam S2); D (held-out) is evaluation only.
Arms:   naive_ft | bn_freeze | l2sp | gpm_bn (gradient projection + frozen BatchNorm).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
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
FEATURE_LAYERS = (4, 6, 10)  # P3, P4, P5 backbone features feeding the neck
MAX_PROJ_LAYER = 22  # project convs of layers 0..22 (Detect head = 23 is left free)
METHODS = ("naive_ft", "bn_freeze", "l2sp", "gpm_bn")
LABELS = {
    "naive_ft": "Naive FT",
    "bn_freeze": "BN-stats freeze",
    "l2sp": "L2-SP anchor",
    "gpm_bn": "GPM + BN freeze",
}
COLORS = {
    "naive_ft": "#d9534f",
    "bn_freeze": "#f0ad4e",
    "l2sp": "#5cb85c",
    "gpm_bn": "#0275d8",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exemplar-free continual learning benchmark (YOLO11n, ASL domains)."
    )
    p.add_argument("--data-root", type=Path, default=Path("datasets/continual_domains"))
    p.add_argument("--base-model", type=str, default="yolo11n.pt")
    p.add_argument("--work-dir", type=Path, default=Path("runs/continual_exp"))
    p.add_argument("--results-dir", type=Path, default=Path("results/continual_exp"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument(
        "--methods", type=str, nargs="+", default=list(METHODS), choices=list(METHODS)
    )
    p.add_argument("--epochs-stage1", type=int, default=15)
    p.add_argument("--epochs-adapt", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--device", type=str, default="0" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument(
        "--lr-adapt", type=float, default=0.01, help="SGD lr for adaptation stages."
    )
    p.add_argument(
        "--l2sp-lambda", type=float, default=0.01, help="L2-SP anchor strength."
    )
    p.add_argument(
        "--svd-energy",
        type=float,
        default=0.95,
        help="Energy kept per layer in the GPM basis.",
    )
    p.add_argument(
        "--n-basis-images",
        type=int,
        default=128,
        help="Train images per stage for GPM bases.",
    )
    p.add_argument(
        "--n-embed-images",
        type=int,
        default=150,
        help="Val images per domain for CKA/subspaces.",
    )
    p.add_argument("--subspace-rank", type=int, default=10)
    p.add_argument(
        "--no-scratch",
        action="store_true",
        help="Skip the from-scratch reference on Domain C.",
    )
    p.add_argument(
        "--reuse", action="store_true", help="Reuse existing weights of finished runs."
    )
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


# ----------------------------------------------------------------------------- representation metrics
def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between paired feature matrices [N, D] (rows must be the same images)."""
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
    """Mean cos^2 of principal angles between top-r PCA subspaces (1 = identical)."""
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
    """Layer-wise input-activation subspaces (unfolded patches), accumulated across stages."""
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
        X = torch.cat(chunks).T.double()  # [D, N]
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


def make_trainer(method: str, bases=None, ref=None, lam: float = 0.0):
    class CLTrainer(DetectionTrainer):
        _checked = False
        _U: dict[str, torch.Tensor] = {}

        def optimizer_step(self):
            self.scaler.unscale_(self.optimizer)
            self._cl_modify_grads()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.ema:
                self.ema.update(self.model)

        def _cl_modify_grads(self):
            params = dict(self.model.named_parameters())
            if method == "gpm_bn":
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
            if method == "gpm_bn" and bases is not None:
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
                        f"[gpm] max ||g_proj U|| / ||g|| after projection: {worst:.2e}"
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

    yolo = YOLO(str(init))
    ref = None
    if method == "l2sp":
        ref = {n: p.detach().cpu().clone() for n, p in yolo.model.named_parameters()}
    if method in ("bn_freeze", "gpm_bn"):
        yolo.add_callback("on_train_batch_start", bn_eval_callback)

    kwargs = {
        "data": str(data_yaml),
        "epochs": epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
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
            warmup_epochs=0.0,
        )
        kwargs["trainer"] = make_trainer(
            method, bases=bases, ref=ref, lam=args.l2sp_lambda
        )
    yolo.train(**kwargs)

    out = Path(yolo.trainer.best)
    return out if out.exists() else Path(yolo.trainer.last)


# ----------------------------------------------------------------------------- evaluation
def evaluate(weights: Path, args: argparse.Namespace) -> dict[str, dict]:
    yolo = YOLO(str(weights))
    out: dict[str, dict] = {}
    for d in EVAL_DOMAINS:
        res = yolo.val(
            data=str(args.data_root / d / "data.yaml"),
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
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
def run_seed(seed: int, args: argparse.Namespace) -> dict:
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
    a_train = stratified_sample(
        list_images(args.data_root, DOM_A, "train"), args.n_basis_images, seed
    )
    bases_a = None
    if "gpm_bn" in args.methods:
        bases_a = collect_bases(
            s1, a_train, args.imgsz, args.device, None, args.svd_energy
        )

    gap = {}
    for x, y in [(DOM_A, DOM_B), (DOM_A, DOM_C), (DOM_B, DOM_C)]:
        gap[f"{x}|{y}"] = subspace_similarity(
            feats_s1[x][10], feats_s1[y][10], args.subspace_rank
        )

    scratch_eval = None
    if not args.no_scratch:
        print(
            f"\n##### seed {seed}: reference, training on Domain C from scratch #####"
        )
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

    runs: dict[str, dict] = {}
    for method in args.methods:
        print(f"\n##### seed {seed}: method {method} #####")
        s2 = run_train(
            s1,
            yaml[DOM_B],
            sd / f"{method}_s2_b",
            args.epochs_adapt,
            args,
            seed,
            method,
            bases_a,
        )
        s2_eval = evaluate(s2, args)

        bases_ab = None
        if method == "gpm_bn":
            b_train = stratified_sample(
                list_images(args.data_root, DOM_B, "train"), args.n_basis_images, seed
            )
            bases_ab = collect_bases(
                s2, b_train, args.imgsz, args.device, bases_a, args.svd_energy
            )

        s3 = run_train(
            s2,
            yaml[DOM_C],
            sd / f"{method}_s3_c",
            args.epochs_adapt,
            args,
            seed,
            method,
            bases_ab,
        )
        s3_eval = evaluate(s3, args)

        feats_s2 = {
            d: extract_features(s2, embed_paths[d], args.imgsz, args.device)
            for d in (DOM_A, DOM_B)
        }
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
        cka_12 = {
            d: {
                str(layer): linear_cka(feats_s1[d][layer], feats_s2[d][layer])
                for layer in FEATURE_LAYERS
            }
            for d in (DOM_A, DOM_B)
        }
        sub_drift = {
            d: subspace_similarity(feats_s1[d][10], feats_s3[d][10], args.subspace_rank)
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
            "map50_D_final": s3_eval[DOM_D]["map50"],
            "recall_D_final": s3_eval[DOM_D]["recall"],
            "cka_A_layer10_s1_s3": cka_13[DOM_A]["10"],
            "subspace_sim_A_s1_s3": sub_drift[DOM_A],
        }
        summary["mean_forgetting"] = 0.5 * (
            summary["forgetting_A"] + summary["forgetting_B"]
        )
        if scratch_eval is not None:
            summary["forward_transfer_C"] = (
                s3_eval[DOM_C]["map50"] - scratch_eval[DOM_C]["map50"]
            )

        runs[method] = {
            "stage2_eval": s2_eval,
            "stage3_eval": s3_eval,
            "cka_s1_s3": cka_13,
            "cka_s1_s2": cka_12,
            "subspace_sim_s1_s3": sub_drift,
            "summary": summary,
        }

    return {
        "stage1_eval": s1_eval,
        "scratch_c_eval": scratch_eval,
        "domain_gap_subspace_sim": gap,
        "runs": runs,
    }


# ----------------------------------------------------------------------------- aggregation and plots
def aggregate(
    results: dict, methods: list[str]
) -> dict[str, dict[str, tuple[float, float, int]]]:
    table: dict[str, dict[str, tuple[float, float, int]]] = {}
    for m in methods:
        keys = set()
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
                table[m][k] = (float(np.mean(vals)), float(np.std(vals)), len(vals))
    return table


def save_table(table: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "metric", "mean", "std", "n_seeds"])
        for m, metrics in table.items():
            for k, (mu, sd, n) in metrics.items():
                w.writerow([m, k, f"{mu:.4f}", f"{sd:.4f}", n])


def plot_summary(results: dict, methods: list[str], out_path: Path) -> None:
    seeds = list(results["seeds"].values())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    stages = ["Stage 1\n(A)", "Stage 2\n(+B)", "Stage 3\n(+C)"]
    x = np.arange(3)
    for m in methods:
        a = (
            np.array(
                [
                    [
                        s["stage1_eval"][DOM_A]["map50"],
                        s["runs"][m]["stage2_eval"][DOM_A]["map50"],
                        s["runs"][m]["stage3_eval"][DOM_A]["map50"],
                    ]
                    for s in seeds
                ]
            )
            * 100
        )
        ax1.errorbar(
            x,
            a.mean(0),
            yerr=a.std(0),
            marker="o",
            lw=2,
            color=COLORS[m],
            label=f"{LABELS[m]} - A",
            capsize=3,
        )
        b = (
            np.array(
                [
                    [
                        s["runs"][m]["stage2_eval"][DOM_B]["map50"],
                        s["runs"][m]["stage3_eval"][DOM_B]["map50"],
                    ]
                    for s in seeds
                ]
            )
            * 100
        )
        ax1.errorbar(
            x[1:],
            b.mean(0),
            yerr=b.std(0),
            marker="s",
            ls="--",
            lw=1.5,
            color=COLORS[m],
            capsize=3,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylabel("mAP@0.50 (%)")
    ax1.set_title("Retention: Domain A (solid), Domain B (dashed)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    doms = TRAIN_DOMAINS
    mat = np.array(
        [
            [np.mean([s["runs"][m]["cka_s1_s3"][d]["10"] for s in seeds]) for d in doms]
            for m in methods
        ]
    )
    im = ax2.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["A frames", "B frames", "C frames"])
    ax2.set_yticks(range(len(methods)))
    ax2.set_yticklabels([LABELS[m] for m in methods])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax2.text(
                j,
                i,
                f"{mat[i, j]:.2f}",
                ha="center",
                va="center",
                color="w" if mat[i, j] < 0.6 else "k",
            )
    ax2.set_title("CKA(stage-1 vs stage-3 features), layer 10")
    fig.colorbar(im, ax=ax2, fraction=0.046)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "config": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "seeds": {},
    }
    out_json = args.results_dir / "continual_experiment_results.json"

    for seed in args.seeds:
        results["seeds"][str(seed)] = run_seed(seed, args)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    table = aggregate(results, list(args.methods))
    save_table(table, args.results_dir / "summary_table.csv")
    results["aggregate"] = {
        m: {k: list(v) for k, v in d.items()} for m, d in table.items()
    }
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_summary(
        results, list(args.methods), args.results_dir / "continual_cl_summary.png"
    )

    print("\n=== Summary (mean +- std over seeds) ===")
    for m, metrics in table.items():
        print(f"\n[{LABELS[m]}]")
        for k, (mu, sd, n) in metrics.items():
            print(f"  {k:32s} {mu:8.4f} +- {sd:.4f}  (n={n})")


if __name__ == "__main__":
    main()
