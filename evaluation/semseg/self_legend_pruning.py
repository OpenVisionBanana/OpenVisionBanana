#!/usr/bin/env python3
"""Legend pruning from the model's own cheap passes (no external VLM).

``legend_pruning.py`` asks a VLM which classes an image contains. Here the list
comes from the segmentation model itself: a few unpruned few-step passes of
``grouped_semseg.py`` are run first, and every class that one of them paints is
kept. The result is a legend pruning cache in the same format, so the later
passes use it through ``grouped_semseg.py --legend_pruning_json``:

    # 1. three unpruned passes with 2 steps and no guidance
    python evaluation/semseg/grouped_semseg.py --dataset coco-object-80 ... \\
        --steps 2 --guidance_scale 1.0 --randomdraw_repeats 3 --out_dir CHEAP
    # 2. shortlist: classes painted in any of the three passes, at most one legend
    python evaluation/semseg/self_legend_pruning.py --run_dir CHEAP --out SHORTLIST.json \\
        --dataset coco-object-80 --passes 3 --max_classes 27
    # 3. ensemble over a single legend per pass
    python evaluation/semseg/grouped_semseg.py --dataset coco-object-80 ... \\
        --group_size 27 --legend_pruning_json SHORTLIST.json --out_dir FINAL

Only ``CHEAP/resume_cache/<image>.npz`` (the decoded passes) is read. With
``--max_classes`` the classes with the largest painted area are kept, so the
shortlist fits into one legend of that size. ``--data_root`` adds recall and
precision against the ground truth to the cache summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import legend_pruning  # noqa: E402

RULES = ("anypass", "vote")


def painted_support(repeat_trainids: np.ndarray, num_classes: int, passes: int, rule: str) -> np.ndarray:
    """Share of the image each class covers: the largest over the passes, or in their majority vote."""
    predictions = repeat_trainids[:passes]
    if len(predictions) < passes:
        raise ValueError(f"run holds {len(predictions)} passes, --passes {passes} requested")
    flat = predictions.reshape(passes, -1)
    pixels = flat.shape[1]
    if rule == "anypass":
        areas = np.stack([np.bincount(row, minlength=256)[:num_classes] for row in flat])
        return areas.max(0) / pixels
    votes = np.zeros((num_classes, pixels), np.int16)
    index = np.arange(pixels)
    for row in flat:
        valid = row < num_classes
        votes[row[valid], index[valid]] += 1
    return np.bincount(votes.argmax(0), minlength=num_classes)[:num_classes] / pixels


def select(support: np.ndarray, candidates: list[int], min_area: float, max_classes: int | None) -> tuple[list[int], bool]:
    ids = np.array(candidates)
    share = support[ids]
    ids = ids[share > 0] if min_area == 0 else ids[share >= min_area]
    capped = max_classes is not None and len(ids) > max_classes
    if capped:
        ids = ids[np.argsort(-support[ids])[:max_classes]]
    return sorted(int(c) for c in ids), capped


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", type=Path, required=True, help="Unpruned grouped_semseg.py run (reads resume_cache/).")
    p.add_argument("--out", type=Path, required=True, help="Legend pruning cache JSON to write.")
    p.add_argument("--dataset", default="coco-object-80")
    p.add_argument("--split", default="val")
    p.add_argument("--passes", type=int, default=3, help="Use the first N passes of the run.")
    p.add_argument("--rule", choices=RULES, default="anypass",
                   help="anypass: keep a class painted in any pass. vote: keep a class of the majority vote.")
    p.add_argument("--min_area", type=float, default=0.0,
                   help="Smallest image share a class must cover (0: any painted pixel).")
    p.add_argument("--max_classes", type=int, default=None,
                   help="Keep at most this many classes per image, largest painted area first.")
    p.add_argument("--data_root", type=Path, default=None,
                   help="Dataset root; if given, the summary reports recall and precision against the ground truth.")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    import inference_partial_flux2_klein_img2img as base

    layout = base.DATASETS[a.dataset]
    semantic = layout.semantic
    classes = list(semantic.classes)
    candidates = [c for c in range(len(classes)) if c != semantic.implicit_background_id]
    paths = sorted((a.run_dir / "resume_cache").glob("*.npz"))[: a.limit]
    if not paths:
        raise SystemExit(f"No resume_cache/*.npz under {a.run_dir}")

    gt_by_stem = None
    if a.data_root is not None:
        cmap = (base.load_coco_category_map(a.data_root, semantic.coco_mask_type, a.split)
                if semantic.coco_mask_type is not None else None)
        samples = base.build_samples(
            layout=layout, data_root=a.data_root, split=a.split, condition=None, image_root=None,
            gt_root=None, image_suffixes=layout.image_suffixes, image_glob=None, limit=None,
        )
        gt_path = {sample.output_stem: sample.gt_path for sample in samples}
        gt_by_stem = lambda stem: set(np.unique(base.load_gt_mask(gt_path[stem], semantic, cmap)).tolist())  # noqa: E731

    images, capped_images, tp, fp, fn, complete = {}, 0, 0, 0, 0, 0
    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            support = painted_support(payload["repeat_trainids"], len(classes), a.passes, a.rule)
        kept, capped = select(support, candidates, a.min_area, a.max_classes)
        capped_images += capped
        images[path.stem] = {"present": kept}
        if gt_by_stem is not None:
            gt = gt_by_stem(path.stem) & set(candidates)
            tp += len(gt & set(kept)); fp += len(set(kept) - gt); fn += len(gt - set(kept))
            complete += gt <= set(kept)
    n = len(images)
    summary = {
        "num_images": n,
        "mean_kept": sum(len(r["present"]) for r in images.values()) / n,
        "images_capped": capped_images,
        "images_with_nothing_kept": sum(not r["present"] for r in images.values()),
    }
    if gt_by_stem is not None:
        summary.update(recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                       images_with_every_gt_class_kept=complete / n)
    meta = {
        "dataset": a.dataset, "split": a.split, "vlm": f"self-{a.rule}-k{a.passes}-a{a.min_area:g}",
        "source_run": str(a.run_dir), "rule": a.rule, "passes": a.passes, "min_area": a.min_area,
        "max_classes": a.max_classes, "classes": classes, "summary": summary,
    }
    legend_pruning.write_cache(a.out, meta, images)
    print(f"Self legend pruning cache {a.out}: " + ", ".join(
        f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items()), flush=True)


if __name__ == "__main__":
    main()
