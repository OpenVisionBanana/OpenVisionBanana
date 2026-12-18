#!/usr/bin/env python3
"""Evaluate FLUX.2-Klein semantic segmentation with the paper protocol.

By default every image gets one colour draw (``--repeats 1``): a random-draw
legend with the best-64 colour pool (Cityscapes), and grouped RGB legends of 27
classes, three groups per FLUX call (COCO-Object-80). ``--mode`` adds one of three
evaluations; seeds, colour draws and grouping stay the same:

  legend-ensembling  Test-time scaling: N independent colour draws per image scored
                     by cumulative majority vote (``--repeats N``, default 5 for
                     Cityscapes and 10 for COCO-Object-80). Every prefix 1..N is
                     written as ``*_results_1toK.json``.
  legend-pruning     COCO-Object-80 only. A VLM (``--vlm-model``) first names the
                     classes present in each image and the grouped legends cover only
                     those. Add ``--repeats N`` to also ensemble N draws of the pruned
                     legends. The VLM answers are cached per model as
                     evaluation/assets/coco_object_80_val_legend_pruning_<vlm>.json
                     (bundled for qwen3vl8binstruct and gemma4_31b); a missing cache
                     is created first with the given model. Several models keep the
                     union of their classes.
  class-shortlist    COCO-Object-80 only. The classes come from the model itself:
                     ``--shortlist-passes`` unpruned passes with ``--shortlist-steps``
                     unguided steps are run first, and every class painted in one of
                     them is kept, at most one legend (``--group-size`` classes, largest
                     painted area first). Add ``--repeats N`` to ensemble N draws of
                     this single legend. The passes and the shortlist are written
                     next to the run in ``--output-dir`` and reused if present.

``--repeats`` without ``--mode`` keeps its earlier meaning (legend-ensembling).

Two sampler options lower the cost of a pass and combine with every mode:

  --guidance-steps LO,HI    Classifier-free guidance on denoising steps LO <= step < HI
                            only; ``0,1`` guides the first step.
  --input-token-cache SPEC  Reuse the attention keys and values of the input-image
                            tokens: ``image`` records them in the first pass of an image
                            and reuses them in all later passes, ``pass:STRIDE`` records
                            them every STRIDE steps inside each pass.

The fast setting of the paper is ``--steps 4 --guidance-steps 0,1
--input-token-cache image``, with ``--mode class-shortlist`` on COCO-Object-80.
"""
import argparse, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation" / "semseg")]
from common.release_eval import add_common_arguments, add_node_arguments, add_sampler_arguments, sampler_options, append_if, evaluator_python, forward_extra, launch_sharded, locate_dataset, node_group, selected_datasets, prepare_outputs, finish_outputs
import legend_pruning

# release name -> (evaluator --dataset, extra data directory names)
DATASETS = {
    "cityscapes": ("cityscapes", ()),
    "coco_object_80": ("coco-object-80", ("coco",)),
    "acdc": ("acdc", ()),
    "dark_zurich": ("darkzurich", ("darkzurich",)),
    "bdd": ("bdd", ("bdd100k",)),
    "coco_stuff": ("coco-stuff", ("coco",)),
    "coco_thing": ("coco-thing", ("coco",)),
}
PAPER_DATASETS = "cityscapes,coco_object_80"
GROUPED = {"coco_object_80"}
DEFAULT_REPEATS = {"cityscapes": 5, "coco_object_80": 10}
MODES = ("legend-ensembling", "legend-pruning", "class-shortlist")


def grouped_arguments(args):
    return ["--subset_seed", "0", "--group_size", str(args.group_size), "--group_batch_size", str(args.group_batch_size),
            "--notation", args.group_notation, "--color_min_delta_e", "25.0", "--farthest_colors"]


def class_shortlist(args, ds, name, data, nodes):
    """Class shortlist from the model's own passes: run the unpruned few-step
    passes with the unchanged sampler, then keep the classes they paint. Returns
    the legend pruning cache, or None in a dry run that would have to create it."""
    tag = f"{ds}_x{args.shortlist_passes}_shortlistpasses"
    run = args.output_dir / tag
    path = args.output_dir / f"{ds}_{args.split}_class_shortlist{f'_n{args.limit}' if args.limit else ''}.json"
    if path.is_file():
        print(f"Class shortlist: {path}"); return path
    if args.dry_run:
        print(f"Class shortlist: would create {path}"); return None
    print(f"Class shortlist: {path} missing; creating it from {args.shortlist_passes} passes with "
          f"{args.shortlist_steps} unguided steps")
    run.mkdir(parents=True, exist_ok=True)
    cmd = evaluator_python("evaluation/semseg/grouped_semseg.py") + [
        "--model", args.model, "--dataset", name, "--data_root", str(data), "--out_dir", str(run), "--split", args.split,
        "--steps", str(args.shortlist_steps), "--guidance_scale", "1.0", "--generation_seed", str(args.seed),
        "--color_mapping", args.color_mapping, "--randomdraw_repeats", str(args.shortlist_passes),
        *grouped_arguments(args), "--minimal_artifacts", "--no_panels"]
    append_if(cmd, "--transformer_path", args.transformer_path); append_if(cmd, "--limit", args.limit)
    if args.native_resolution: cmd.append("--native_resolution")
    if args.resume: cmd.append("--resume")
    forward_extra(cmd, args.extra_arg); prepare_outputs(run, args, nodes, tag)
    launch_sharded(cmd, args.num_gpus, run, lambda n, r, s: ["--num_shards", str(n), "--shard_index", str(r), "--local_rank", "0"], nodes)
    nodes.barrier(f"shortlist-passes-{ds}")
    if nodes.main and not path.is_file():
        subprocess.run(evaluator_python("evaluation/semseg/self_legend_pruning.py") + [
            "--run_dir", str(run), "--out", str(path), "--dataset", name, "--split", args.split, "--data_root", str(data),
            "--passes", str(args.shortlist_passes), "--max_classes", str(args.group_size)], check=True, cwd=ROOT)
    nodes.barrier(f"shortlist-built-{ds}")
    finish_outputs(run, args, nodes, tag, keep=("resume_cache",))
    return path


def pruning_caches(args, name, data, nodes):
    """Legend pruning cache per VLM: the full-set cache if present, else one for
    this --limit; a missing cache is created with the VLM over every shard first."""
    paths = []
    for value in args.vlm_model:
        vlm, _ = legend_pruning.resolve_vlm(value)
        path = legend_pruning.cache_path(args.legend_pruning_dir, name, args.split, vlm, None)
        if not path.is_file() and args.limit:
            path = legend_pruning.cache_path(args.legend_pruning_dir, name, args.split, vlm, args.limit)
        if path.is_file():
            print(f"Legend pruning ({vlm}): {path}")
        elif args.dry_run:
            print(f"Legend pruning ({vlm}): would create {path}"); continue
        else:
            print(f"Legend pruning ({vlm}): {path} missing; creating it")
            shards = path.with_name(path.name + ".shards")
            cmd = evaluator_python("evaluation/semseg/legend_pruning.py") + [
                "--dataset", name, "--data_root", str(data), "--split", args.split, "--out", str(path),
                "--vlm", value, "--batch_size", str(args.vlm_batch_size)]
            append_if(cmd, "--limit", args.limit); append_if(cmd, "--vlm_sys_path", args.vlm_pythonpath)
            launch_sharded(cmd, args.num_gpus, shards, lambda n, r, s: ["--num_shards", str(n), "--shard_index", str(r)], nodes)
            nodes.barrier(f"legend-pruning-{vlm}")
            if nodes.main:
                if not path.is_file(): legend_pruning.merge_shards(path, args.num_gpus * nodes.count)
                shutil.rmtree(shards, ignore_errors=True)
            nodes.barrier(f"legend-pruning-merged-{vlm}")
        paths.append(path)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(p, tuple(DATASETS)); add_node_arguments(p); p.set_defaults(datasets=None)
    p.add_argument("--split", default="val")
    p.add_argument("--mode", choices=MODES, help="Default: one colour draw per image (legend-ensembling if --repeats N is given).")
    p.add_argument("--repeats", type=int, nargs="?", const=0, default=1, metavar="N",
                   help="Random colour draws per image, majority-voted. Bare --repeats uses 5 (Cityscapes) or 10 (COCO-Object-80).")
    p.add_argument("--vlm-model", nargs="+", metavar="VLM",
                   help=f"Legend pruning VLM: {', '.join(legend_pruning.VLMS)}, an HF id or a local snapshot. "
                        "Several VLMs keep the union of their classes.")
    p.add_argument("--legend-pruning-dir", type=Path, default=legend_pruning.ASSETS,
                   help="Where legend pruning caches are looked up and created (default: evaluation/assets).")
    p.add_argument("--vlm-pythonpath", help="Directory put first on sys.path of the legend pruning VLM pass only "
                                            "(transformers>=5 for Gemma 4, see requirements/reasonseg-rewrite-gemma.txt).")
    p.add_argument("--vlm-batch-size", type=int, default=8, help="Images per VLM generate call when creating a cache.")
    p.add_argument("--shortlist-passes", type=int, default=3, help="Class shortlist: unpruned passes that build it (paper: 3).")
    p.add_argument("--shortlist-steps", type=int, default=2, help="Class shortlist: unguided steps of these passes (paper: 2).")
    add_sampler_arguments(p)
    p.add_argument("--color-mapping", default="best64_maxnegdraw")
    p.add_argument("--prompt-style", choices=("fixed", "randomdraw"), default="randomdraw", help="Non-grouped datasets only.")
    p.add_argument("--group-size", type=int, default=27, help="COCO-Object-80: classes per grouped legend (paper: 27, i.e. 3 legends).")
    p.add_argument("--group-batch-size", type=int, default=3, help="COCO-Object-80: group prompts per FLUX call (paper: 3).")
    p.add_argument("--group-notation", choices=("rgb", "hex", "name"), default="rgb", help="COCO-Object-80 legend notation.")
    p.add_argument("--model-offload", action="store_true"); p.add_argument("--resume", action="store_true"); p.add_argument("--native-resolution", action="store_true")
    args = p.parse_args()
    mode = args.mode or ("legend-ensembling" if args.repeats != 1 else None)
    if mode == "legend-ensembling" and args.repeats == 1: args.repeats = 0  # dataset default count
    pruning, shortlist = mode == "legend-pruning", mode == "class-shortlist"
    sampler_command, sampler_tag = sampler_options(p, args)
    if args.shortlist_passes < 1 or args.shortlist_steps < 1: p.error("--shortlist-passes and --shortlist-steps must be positive")
    if pruning and not args.vlm_model: p.error(f"--mode legend-pruning needs --vlm-model ({' or '.join(legend_pruning.VLMS)})")
    if args.vlm_model and not pruning: p.error("--vlm-model applies only to --mode legend-pruning")
    if pruning:  # one entry per VLM, in a stable order for the output folder name
        args.vlm_model = sorted({legend_pruning.resolve_vlm(v)[0]: v for v in args.vlm_model}.items())
        prune_tag = "_legendpruning-" + "-".join(vlm for vlm, _ in args.vlm_model)
        args.vlm_model = [v for _, v in args.vlm_model]
    datasets = selected_datasets(args.datasets or (",".join(sorted(GROUPED)) if pruning or shortlist else PAPER_DATASETS), tuple(DATASETS))
    if (pruning or shortlist) and set(datasets) - GROUPED:
        p.error(f"--mode {mode} supports {', '.join(sorted(GROUPED))} only, got {', '.join(sorted(set(datasets) - GROUPED))}")
    args.output_dir.mkdir(parents=True, exist_ok=True); nodes = node_group(args)
    for ds in datasets:
        name, aliases = DATASETS[ds]
        repeats = args.repeats or DEFAULT_REPEATS.get(ds, 5)
        if repeats < 1: raise ValueError("--repeats must be positive")
        data = locate_dataset(args.data_root, args.output_dir, "Semseg", ds, names=aliases, task_dirs=("sem_segm",), nodes=nodes)
        caches = pruning_caches(args, name, data, nodes) if pruning else []
        if pruning and len(caches) < len(args.vlm_model): continue  # dry run without a cache
        if shortlist:
            cache = class_shortlist(args, ds, name, data, nodes)
            if cache is None: continue  # dry run without a shortlist
            caches = [cache]
        tags = (prune_tag if pruning else "") + ("_classshortlist" if shortlist else "") + sampler_tag
        out = args.output_dir / f"{ds}{'' if repeats == 1 else f'_x{repeats}'}{tags}"; out.mkdir(parents=True, exist_ok=True)
        common = ["--model", args.model, "--dataset", name, "--data_root", str(data), "--out_dir", str(out), "--split", args.split,
                  "--steps", str(args.steps), "--guidance_scale", str(args.guidance), "--generation_seed", str(args.seed),
                  "--color_mapping", args.color_mapping, "--randomdraw_repeats", str(repeats)]
        if ds in GROUPED:
            cmd = evaluator_python("evaluation/semseg/grouped_semseg.py") + common + grouped_arguments(args)
            if caches: cmd += ["--legend_pruning_json", *map(str, caches)]
        else:
            cmd = evaluator_python("evaluation/semseg/inference_partial_flux2_klein_img2img.py") + common + [
                "--model_family", "klein", "--prompt_style", args.prompt_style, "--legend_seed", "0", "--batch_size", "1",
                "--visual_legend_mode", "none"]
            if args.model_offload: cmd.append("--model_offload")
        append_if(cmd, "--transformer_path", args.transformer_path); append_if(cmd, "--limit", args.limit)
        cmd += sampler_command
        if args.native_resolution: cmd.append("--native_resolution")
        if args.resume: cmd.append("--resume")
        if args.dry_run: cmd.append("--dry_run")
        forward_extra(cmd, args.extra_arg); prepare_outputs(out, args, nodes, ds)
        launch_sharded(cmd, args.num_gpus, out, lambda n, r, s: ["--num_shards", str(n), "--shard_index", str(r), "--local_rank", "0"], nodes)
        finish_outputs(out, args, nodes, ds, keep=("resume_cache",))
if __name__ == "__main__": main()
