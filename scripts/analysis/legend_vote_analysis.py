#!/usr/bin/env python3
"""Offline vote analyses for legend ensembling: hard vote, soft vote, adaptive stopping.

All three work on a finished multi-pass semantic segmentation run and need no GPU.

    votes     Cumulative majority vote from RUN/resume_cache (any semseg evaluator).
    soft      Hard and soft vote of a grouped_semseg.py run, rebuilt from its raw
              predictions (RUN directory or its artifacts.tar). The soft vote turns the
              colour distances of every pass into class probabilities with a Gaussian
              kernel (one per --sigmas value) and sums them over the passes.
    stopping  Adaptive stopping on the statistics written by `votes` or `soft`: an
              image stops once its vote is stable, so easy images use fewer passes.

    python scripts/analysis/legend_vote_analysis.py votes --run RUN --dataset cityscapes \\
        --data_root DATA --out votes.npz
    python scripts/analysis/legend_vote_analysis.py soft --run RUN/artifacts.tar --out soft.npz
    python scripts/analysis/legend_vote_analysis.py stopping votes.npz --targets 5 10 20

`votes` and `soft` store, per image and per number of passes, the intersection,
prediction and ground-truth pixel counts of each class, the share of pixels whose
voted label changed with the latest pass, and the share of pixels whose winning
class holds less than 1/2, 2/3 or 4/5 of the votes.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
SHARE_THRESHOLDS = (0.5, 2 / 3, 0.8)
STATE: dict = {}


def miou(parts) -> float:
    inter, pred, gt = parts[0].astype(np.float64), parts[1], parts[2]
    union = pred + gt - inter
    return float(100 * np.mean(inter[union > 0] / union[union > 0]))


def score_parts(pred, gt, num_classes):
    valid = gt < num_classes
    p, g = pred[valid].astype(np.int64), gt[valid].astype(np.int64)
    return np.stack([np.bincount(g[p == g], minlength=num_classes)[:num_classes],
                     np.bincount(p[p < num_classes], minlength=num_classes)[:num_classes],
                     np.bincount(g, minlength=num_classes)[:num_classes]]).astype(np.int64)


# ---------------------------------------------------------------- votes (resume_cache)
def votes_one(stem):
    num_classes, gt = STATE["num_classes"], STATE["load_gt"](stem).reshape(-1)
    passes = np.load(STATE["cache"] / f"{stem}.npz")["repeat_trainids"][: STATE["passes"]]
    valid = gt < num_classes
    num_valid = max(int(valid.sum()), 1)
    count, pixels = passes.shape[0], gt.size
    index = np.arange(pixels)
    votes = np.zeros((num_classes, pixels), np.uint16)
    total = np.zeros(pixels, np.uint16)
    out = {"parts_single": np.zeros((count, 3, num_classes), np.int64),
           "parts_hard": np.zeros((count, 3, num_classes), np.int64),
           "chg_hard": np.zeros(count, np.float32),
           "share_hard": np.zeros((count, len(SHARE_THRESHOLDS)), np.float32)}
    previous = None
    for n in range(1, count + 1):
        label = passes[n - 1].reshape(-1)
        out["parts_single"][n - 1] = score_parts(label, gt, num_classes)
        ok = label < num_classes
        votes[label[ok], index[ok]] += 1
        total[ok] += 1
        top = votes.max(0)
        hard = votes.argmax(0).astype(np.uint8)
        hard[top == 0] = 255
        out["parts_hard"][n - 1] = score_parts(hard, gt, num_classes)
        share = top[valid] / np.maximum(total[valid], 1)
        out["share_hard"][n - 1] = [(share < t).mean() for t in SHARE_THRESHOLDS]
        if previous is not None:
            out["chg_hard"][n - 1] = (hard != previous)[valid].sum() / num_valid
        previous = hard
    return stem, out


def run_votes(a):
    sys.path[:0] = [str(REPO / "evaluation" / "semseg"), str(REPO)]
    import inference_partial_flux2_klein_img2img as base

    layout = base.DATASETS[a.dataset]
    semantic = layout.semantic
    cmap = (base.load_coco_category_map(a.data_root, semantic.coco_mask_type, a.split)
            if semantic.coco_mask_type is not None else None)
    samples = base.build_samples(
        layout=layout, data_root=a.data_root, split=a.split, condition=None, image_root=None,
        gt_root=None, image_suffixes=layout.image_suffixes, image_glob=None, limit=None,
    )
    gt_path = {sample.output_stem: sample.gt_path for sample in samples}
    cache = a.run / "resume_cache"
    stems = sorted(path.stem for path in cache.glob("*.npz"))[: a.limit]
    STATE.update(num_classes=len(semantic.classes), cache=cache, passes=a.passes,
                 load_gt=lambda stem: base.load_gt_mask(gt_path[stem], semantic, cmap))
    with Pool(a.workers) as pool:
        results = pool.map(votes_one, stems, chunksize=2)
    save_and_print(a.out, results, {}, str(cache))


# ---------------------------------------------------------------- soft vote (grouped raw predictions)
def build_index(source: Path, out: Path):
    """Name -> (offset, size) for a tar, or name -> path for a run directory."""
    if source.is_dir():
        return None
    cached = Path(str(out) + ".index.pkl")
    if cached.exists():
        return pickle.loads(cached.read_bytes())
    index = {}
    with tarfile.open(source, "r:") as tar:
        for member in tar:
            if member.isfile() and member.name.split("/")[0] in ("pred_rgb_raw", "legends", "ground_truth_trainids"):
                index[member.name] = (member.offset_data, member.size)
    cached.write_bytes(pickle.dumps(index))
    return index


def soft_init(source, index, sigmas, num_classes, background):
    STATE.update(source=source, index=index, sigmas=sigmas, num_classes=num_classes, background=background,
                 fd=None if index is None else os.open(source, os.O_RDONLY))


def read(name):
    if STATE["index"] is None:
        return open(STATE["source"] / name, "rb")
    offset, size = STATE["index"][name]
    return io.BytesIO(os.pread(STATE["fd"], size, offset))


def nearest_index(src_hw, dst_hw):
    h, w = src_hw
    grid = Image.fromarray(np.arange(h * w, dtype=np.int32).reshape(h, w), mode="I")
    return np.array(grid.resize((dst_hw[1], dst_hw[0]), Image.NEAREST), dtype=np.int64).reshape(-1)


def soft_one(stem):
    """Rebuild every pass like grouped_semseg.py: snap each group at generation resolution, nearest-resize
    to the ground-truth size, merge the groups by least distance, all-void pixels become background."""
    num_classes, background, sigmas = STATE["num_classes"], STATE["background"], STATE["sigmas"]
    legend = json.load(read(f"legends/{stem}.json"))["repeats"]
    gt_map = np.array(Image.open(read(f"ground_truth_trainids/{stem}.png")))
    gt = gt_map.reshape(-1)
    pixels = gt.size
    index = np.arange(pixels)
    valid = gt < num_classes
    num_valid = max(int(valid.sum()), 1)
    count, kernels = len(legend), len(sigmas)
    hard_votes = np.zeros((num_classes, pixels), np.int16)
    soft_votes = np.zeros((kernels, num_classes, pixels), np.float32)
    out = {
        "parts_single": np.zeros((count, 3, num_classes), np.int64),
        "parts_hard": np.zeros((count, 3, num_classes), np.int64),
        "parts_soft": np.zeros((kernels, count, 3, num_classes), np.int64),
        "chg_hard": np.zeros(count, np.float32), "chg_soft": np.zeros((kernels, count), np.float32),
        "share_hard": np.zeros((count, len(SHARE_THRESHOLDS)), np.float32),
    }
    resize, previous_hard, previous_soft = None, None, [None] * kernels
    for n in range(1, count + 1):
        ids, dists = [], []
        d2_all = np.full((num_classes, pixels), np.inf, np.float32)
        d_black = np.zeros(pixels, np.float32)
        for gi, group in enumerate(legend[n - 1]["groups"]):
            name = f"pred_rgb_raw/repeat{n:02d}/g{gi}/{stem}.png" if count > 1 else f"pred_rgb_raw/g{gi}/{stem}.png"
            raw = np.asarray(Image.open(read(name)).convert("RGB"))
            if resize is None:
                resize = nearest_index(raw.shape[:2], gt_map.shape)
            x = raw.reshape(-1, 3).astype(np.float32)
            palette = np.array(group["colors"] + [[0, 0, 0]], np.float32)
            d2 = np.maximum((x * x).sum(1, keepdims=True) - 2 * x @ palette.T + (palette * palette).sum(1)[None], 0)[resize]
            nearest = d2.argmin(1)
            class_ids = np.array(group["class_ids"] + [255])
            ids.append(class_ids[nearest])
            dists.append(d2[index, nearest])
            d2_all[class_ids[:-1]] = d2[:, :-1].T
            d_black = np.maximum(d_black, d2[:, -1])  # background needs every group black
        ids, dists = np.stack(ids), np.stack(dists)
        winner = np.where(ids == 255, np.inf, dists).argmin(0)
        label = ids[winner, index]
        label = np.where(label == 255, background, label).astype(np.uint8)
        out["parts_single"][n - 1] = score_parts(label, gt, num_classes)
        hard_votes[label, index] += 1
        hard = hard_votes.argmax(0).astype(np.uint8)
        out["parts_hard"][n - 1] = score_parts(hard, gt, num_classes)
        share = hard_votes.max(0)[valid] / n
        out["share_hard"][n - 1] = [(share < t).mean() for t in SHARE_THRESHOLDS]
        if previous_hard is not None:
            out["chg_hard"][n - 1] = (hard != previous_hard)[valid].sum() / num_valid
        previous_hard = hard
        d2_all[background] = d_black
        for si, sigma in enumerate(sigmas):
            logit = d2_all / (-2 * sigma * sigma)
            logit -= logit.max(0, keepdims=True)
            np.exp(logit, out=logit)
            logit /= logit.sum(0, keepdims=True)
            soft_votes[si] += logit
            soft = soft_votes[si].argmax(0).astype(np.uint8)
            out["parts_soft"][si, n - 1] = score_parts(soft, gt, num_classes)
            if previous_soft[si] is not None:
                out["chg_soft"][si, n - 1] = (soft != previous_soft[si])[valid].sum() / num_valid
            previous_soft[si] = soft
    return stem, out


def run_soft(a):
    index = build_index(a.run, a.out)
    names = index if index is not None else [str(p.relative_to(a.run)) for p in (a.run / "legends").glob("*.json")]
    stems = sorted(name.split("/")[1][:-5] for name in names if name.startswith("legends/"))[: a.limit]
    sigmas = tuple(a.sigmas)
    with Pool(a.workers, initializer=soft_init, initargs=(a.run, index, sigmas, a.num_classes, a.background_id)) as pool:
        results = pool.map(soft_one, stems, chunksize=4)
    save_and_print(a.out, results, {"sigmas": np.array(sigmas)}, str(a.run))


def save_and_print(out, results, extra, source):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    keys = results[0][1].keys()
    np.savez(out, stems=np.array([stem for stem, _ in results]), share_thresholds=np.array(SHARE_THRESHOLDS),
             **extra, **{key: np.stack([r[key] for _, r in results]) for key in keys})
    hard = np.stack([r["parts_hard"] for _, r in results]).sum(0)
    single = np.stack([r["parts_single"] for _, r in results]).sum(0)
    count = hard.shape[0]
    print(f"{source}: {len(results)} images, {count} passes; single pass mean "
          f"{np.mean([miou(single[r]) for r in range(count)]):.2f}, first pass {miou(single[0]):.2f}")
    soft = np.stack([r["parts_soft"] for _, r in results]).sum(0) if "parts_soft" in keys else None
    for n in sorted({1, 5, 10, 20, 30, 60, count} & set(range(1, count + 1))):
        line = f"N={n:3d} hard {miou(hard[n - 1]):.2f}"
        if soft is not None:
            line += " | " + " ".join(f"soft s{s:g} {miou(soft[si, n - 1]):.2f}" for si, s in enumerate(extra["sigmas"]))
        print(line, flush=True)


# ---------------------------------------------------------------- adaptive stopping
def curve(parts):
    total = parts.sum(0, dtype=np.int64)
    return np.array([miou(total[r]) for r in range(total.shape[0])])


def stop_at(signal, tau, min_passes, patience):
    """First pass count n >= min_passes whose last `patience` values of `signal` are all <= tau; else all passes."""
    ok = signal <= tau
    ok[:, 0] = False  # no previous vote to compare with after one pass
    run = ok.copy()
    for k in range(1, patience):
        run[:, k:] &= ok[:, :-k]
        run[:, :k] = False
    run[:, : min_passes - 1] = False
    return np.where(run.any(1), run.argmax(1) + 1, signal.shape[1])


def stopping_table(name, parts, signals, targets, min_passes):
    fixed = curve(parts)
    count, images = len(fixed), parts.shape[0]
    rows = np.arange(images)
    even, odd = rows % 2 == 0, rows % 2 == 1
    fixed_odd = curve(parts[odd])
    print(f"\n{name}: {images} images, up to {count} passes")
    print("fixed passes: " + ", ".join(f"x{n} {fixed[n - 1]:.2f}" for n in targets if n <= count))
    candidates = []
    for signal_name, signal in signals.items():
        positive = signal[:, 1:][signal[:, 1:] > 0]
        lo, hi = (np.quantile(positive, 0.01), np.quantile(positive, 0.99)) if positive.size else (1e-4, 1e-1)
        for patience in (1, 2):
            for tau in np.geomspace(max(lo, 1e-6), max(hi, 2e-6), 40):
                n = stop_at(signal, tau, min_passes, patience)
                picked = parts[rows, n - 1]
                candidates.append({
                    "rule": f"{signal_name} <= {tau:.4f}, patience {patience}",
                    "mean": float(n.mean()), "score": miou(picked.sum(0, dtype=np.int64)),
                    "mean_even": float(n[even].mean()), "score_even": miou(picked[even].sum(0, dtype=np.int64)),
                    "mean_odd": float(n[odd].mean()), "score_odd": miou(picked[odd].sum(0, dtype=np.int64)),
                })
    print("cheapest rule that reaches the fixed-pass score (thresholds picked on these images):")
    for n in targets:
        if n > count:
            continue
        good = [c for c in candidates if c["score"] >= fixed[n - 1] - 0.05]
        if not good:
            print(f"  x{n} {fixed[n - 1]:.2f}: none")
            continue
        best = min(good, key=lambda c: c["mean"])
        print(f"  x{n} {fixed[n - 1]:.2f}: {best['rule']} -> {best['mean']:.1f} passes on average, "
              f"{best['score']:.2f} mIoU, {100 * (1 - best['mean'] / n):.0f}% of the passes saved")
    print("at equal average cost, rule picked on even-indexed images and scored on odd-indexed images:")
    for n in targets:
        good = [c for c in candidates if c["mean_even"] <= n]
        if n >= count or not good:
            continue
        held = max(good, key=lambda c: c["score_even"])
        fixed_at = float(np.interp(held["mean_odd"], np.arange(1, count + 1), fixed_odd))
        print(f"  budget {n}: {held['mean_odd']:.1f} passes, fixed {fixed_at:.2f}, adaptive {held['score_odd']:.2f} "
              f"({held['score_odd'] - fixed_at:+.2f})")


def run_stopping(a):
    with np.load(a.stats) as z:
        data = {key: z[key] for key in z.files}
    stopping_table("hard vote", data["parts_hard"],
                   {"change": data["chg_hard"], "contested": data["share_hard"][:, :, 1]}, a.targets, a.min_passes)
    if "parts_soft" in data:
        for si, sigma in enumerate(data["sigmas"]):
            stopping_table(f"soft vote, sigma {sigma:g}", data["parts_soft"][:, si],
                           {"change": data["chg_soft"][:, si]}, a.targets, a.min_passes)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    votes = sub.add_parser("votes", help="majority vote from RUN/resume_cache")
    votes.add_argument("--run", type=Path, required=True)
    votes.add_argument("--dataset", required=True)
    votes.add_argument("--data_root", type=Path, required=True)
    votes.add_argument("--split", default="val")
    votes.add_argument("--passes", type=int, default=None, help="Use the first N passes (default: all).")
    soft = sub.add_parser("soft", help="hard and soft vote of a grouped run from its raw predictions")
    soft.add_argument("--run", type=Path, required=True, help="Run directory or its artifacts.tar.")
    soft.add_argument("--sigmas", type=float, nargs="+", default=[25.0, 60.0, 120.0],
                      help="Kernel widths of the soft vote in RGB units.")
    soft.add_argument("--num_classes", type=int, default=81, help="Scored classes (COCO-Object-80: 81).")
    soft.add_argument("--background_id", type=int, default=0)
    for command in (votes, soft):
        command.add_argument("--out", required=True, help="Statistics .npz to write.")
        command.add_argument("--workers", type=int, default=16)
        command.add_argument("--limit", type=int, default=None)
    stopping = sub.add_parser("stopping", help="adaptive stopping on a statistics file")
    stopping.add_argument("stats")
    stopping.add_argument("--targets", type=int, nargs="+", default=[5, 10, 20, 30, 60])
    stopping.add_argument("--min_passes", type=int, default=3)
    return parser.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    {"votes": run_votes, "soft": run_soft, "stopping": run_stopping}[a.command](a)


if __name__ == "__main__":
    main()
