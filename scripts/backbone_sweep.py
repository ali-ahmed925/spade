"""Two fixed configurations, every MVTec category, one table.

    blip2  @518, layers [20, 30]  ->  raw -> 3x3 -> coreset -> kNN
    dinov2 @518, layers [6, 9]    ->  raw -> 3x3 -> coreset -> kNN

Both at 518 with patch 14, so both get a 37x37 grid, 1369 patches, and the same
bank size per category. Grid, coreset ratio, neighbourhood, smoothing, split and
metrics are identical; the backbone and its own normalisation are the only
things that move.

PROTOCOL
--------
The configuration is FIXED before the sweep and identical for every category --
no per-category tuning. That is what makes per-category numbers quotable, and it
is the protocol PatchCore and PaDiM use, which is why their numbers can be
compared against these.

What it does NOT undo: the choice of 518 and of the tapped layers was informed
by held-out results on four categories. Two decisions, from four of fifteen
categories, is far weaker contamination than per-category tuning -- but it is
not zero, and `--split val` exists so the ranking can be reproduced on data that
influenced nothing.

Each result is written to its own JSON as it completes, so a crash costs one
category rather than the sweep.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.mvtec_dataset import MVTecDataset  # noqa: E402
from eval import load_config  # noqa: E402
from models.backbones import load_vision_model  # noqa: E402
from models.memory_bank import CoresetMemoryBank  # noqa: E402
from models.neighborhood import NeighborhoodAggregator  # noqa: E402
from models.vit import FrozenVisionEncoder  # noqa: E402
from scripts.backbone_experiment import fit_bank, score_split, top_k_for  # noqa: E402
from scripts.diagnose_failure import split_indices  # noqa: E402
from utils.logging import get_logger, run_log_path  # noqa: E402
from utils.metrics import compute_image_auroc, compute_pixel_auroc, compute_pro  # noqa: E402

# The two winners, frozen. Changing these mid-sweep would make the table a
# mixture of protocols rather than a comparison.
CONFIGS = {
    "blip2": {"layers": (20, 30), "image_size": 518},
    "dinov2": {"layers": (6, 9), "image_size": 518},
    # Larger DINOv2 variants, layers kept at 50%/75% depth parity so the layer
    # choice does not become a second variable. Named entries rather than a flag
    # so a sweep's configuration is always readable from this file.
    "dinov2-large": {"layers": (12, 18), "image_size": 518,
                     "model_name": "facebook/dinov2-large"},
    "dinov2-giant": {"layers": (20, 30), "image_size": 518,
                     "model_name": "facebook/dinov2-giant"},
    "dinov2-giant-reg": {"layers": (20, 30), "image_size": 518,
                         "model_name": "facebook/dinov2-with-registers-giant"},
    "dinov2-base-reg": {"layers": (6, 9), "image_size": 518,
                        "model_name": "facebook/dinov2-with-registers-base"},
}

ALL_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]


def run_category(
    backbone, encoder, aggregator, cfg, category, split, batch_size, bank_cfg, sigma, logger
):
    """Fit a bank on this category's train/good, then score the chosen split."""
    root, patch = cfg["dataset"]["root"], encoder.patch_size
    image_size = encoder.image_size
    normalization = encoder.spec.normalization

    if not (Path(root) / category).is_dir():
        logger.warning(f"{category}: not found under {root}; skipping")
        return None

    fit_dataset = MVTecDataset(
        root=root, category=category, split="train", image_size=image_size,
        patch_size=patch, synthetic_method=None, synthetic_prob=0.0,
        normalization=normalization,
    )
    probe = MVTecDataset(
        root=root, category=category, split="test", image_size=image_size,
        patch_size=patch, synthetic_method=None, normalization=normalization,
    )
    test_dataset = MVTecDataset(
        root=root, category=category, split="test", image_size=image_size,
        patch_size=patch, synthetic_method=None, normalization=normalization,
        subset_indices=split_indices(len(probe), split),
    )

    device = next(encoder.parameters()).device
    bank = CoresetMemoryBank(
        feature_dim=encoder.hidden_size * len(encoder.feature_layers), **bank_cfg
    ).to(device)

    started = time.time()
    bank_info = fit_bank(
        encoder, aggregator,
        DataLoader(fit_dataset, batch_size=batch_size, shuffle=False),
        bank, device, logger,
    )
    labels, masks, maps, per_image = score_split(
        encoder, aggregator, bank,
        DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
        device, image_size, patch, sigma,
    )

    k = top_k_for(encoder.num_patches)
    max_scores, topk_scores, patchcore_scores = [], [], []
    for feats, scores in per_image:
        max_scores.append(float(scores.max()))
        topk_scores.append(float(torch.topk(scores, k=k, dim=1).values.mean()))
        patchcore_scores.append(float(bank.patchcore_reweight(feats, scores)))

    result = {
        "backbone": backbone,
        "category": category,
        "split": split,
        "layers": list(encoder.feature_layers),
        "image_size": image_size,
        "grid": f"{encoder.grid_size}x{encoder.grid_size}",
        "feature_dim": encoder.hidden_size * len(encoder.feature_layers),
        "bank_size": bank_info["selected"],
        "train_images": len(fit_dataset),
        "n_images": int(len(labels)),
        "n_normal": int((labels == 0).sum()),
        "image_auroc_max": compute_image_auroc(labels, np.array(max_scores)),
        "image_auroc_topk": compute_image_auroc(labels, np.array(topk_scores)),
        "image_auroc_patchcore": compute_image_auroc(labels, np.array(patchcore_scores)),
        "seconds": round(time.time() - started, 1),
    }
    if masks.max() > 0:
        result["pixel_auroc"] = compute_pixel_auroc(masks, maps)
        try:
            result["pro"] = compute_pro(masks, maps)
        except Exception as exc:  # noqa: BLE001 - secondary metric
            logger.warning(f"{category}: PRO failed ({type(exc).__name__}: {exc})")
            result["pro"] = float("nan")
    else:
        result["pixel_auroc"] = float("nan")
        result["pro"] = float("nan")
    return result


def print_table(results, metric, title):
    backbones = sorted({r["backbone"] for r in results})
    categories = sorted({r["category"] for r in results})
    lookup = {(r["backbone"], r["category"]): r for r in results}

    width = max(len(c) for c in categories) + 2
    print(f"\n{title}")
    print("-" * (width + 13 * len(backbones) + 10))
    header = "category".ljust(width) + "".join(b.rjust(13) for b in backbones) + "   winner"
    print(header)
    print("-" * len(header))

    means = {b: [] for b in backbones}
    for category in categories:
        row = category.ljust(width)
        values = {}
        for backbone in backbones:
            entry = lookup.get((backbone, category))
            value = entry.get(metric) if entry else None
            if value is not None and not np.isnan(value):
                values[backbone] = value
                means[backbone].append(value)
                row += f"{value:>13.4f}"
            else:
                row += f"{'--':>13}"
        if len(values) == 2:
            best, worst = max(values, key=values.get), min(values, key=values.get)
            gap = values[best] - values[worst]
            row += f"   {best if gap > 0.005 else 'tie':<8}{gap:+.4f}" if gap > 0 else "   tie"
        print(row)

    print("-" * len(header))
    row = "MEAN".ljust(width)
    for backbone in backbones:
        row += f"{np.mean(means[backbone]):>13.4f}" if means[backbone] else f"{'--':>13}"
    print(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="BLIP-2 vs DINOv2 across MVTec")
    parser.add_argument("--backbones", nargs="+", default=["blip2", "dinov2"],
                        choices=sorted(CONFIGS))
    parser.add_argument("--categories", nargs="+", default=ALL_CATEGORIES)
    parser.add_argument("--split", default="all", choices=["val", "heldout", "all"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--out", default="logs/backbone_sweep")
    parser.add_argument("--no-merge", action="store_true",
                        help="table only this run, ignoring earlier results on disk")
    args = parser.parse_args()

    cfg = load_config()
    out = Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    logger = get_logger("sweep", log_file=run_log_path("backbone_sweep", args.split))

    bank_cfg = dict(cfg.get("memory_bank", {}))
    sigma = float(cfg.get("scoring", {}).get("smooth_sigma", 0.0))
    neighborhood = int(cfg.get("local_pathway", {}).get("neighborhood", 3))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"split={args.split}  categories={len(args.categories)}")
    for backbone in args.backbones:
        conf = CONFIGS[backbone]
        logger.info(
            f"{backbone} ({conf.get('model_name', 'default')}): "
            f"layers {list(conf['layers'])} @ {conf['image_size']}px, "
            f"coreset {bank_cfg.get('coreset_ratio')}, neighbourhood {neighborhood}, "
            f"sigma {sigma}  [FIXED for every category]"
        )

    results = []
    for backbone in args.backbones:
        conf = CONFIGS[backbone]
        # Load the weights ONCE per backbone. Reloading BLIP-2 per category would
        # spend ~20s x 15 on nothing.
        logger.info(f"loading {backbone} ...")
        family = "blip2" if backbone.startswith("blip2") else "dinov2"
        vision_model, spec = load_vision_model(family, conf.get("model_name"))
        vision_model = vision_model.to(device).eval()
        encoder = FrozenVisionEncoder(
            vision_model, image_size=conf["image_size"],
            feature_layers=conf["layers"], spec=spec,
        ).to(device).eval()
        aggregator = NeighborhoodAggregator(
            grid_size=encoder.grid_size, kernel_size=neighborhood
        ).to(device)
        logger.info(
            f"  {spec.name}: {encoder.grid_size}x{encoder.grid_size} grid, "
            f"{encoder.num_patches} patches, prefix {encoder.n_prefix_tokens}, "
            f"{spec.normalization} normalisation, "
            f"{encoder.hidden_size * len(encoder.feature_layers)}-d"
        )

        for category in args.categories:
            try:
                result = run_category(
                    backbone, encoder, aggregator, cfg, category, args.split,
                    args.batch_size, bank_cfg, sigma, logger,
                )
            except Exception as exc:  # noqa: BLE001 - one category must not end the sweep
                logger.warning(f"{category}: FAILED ({type(exc).__name__}: {exc})")
                continue
            if result is None:
                continue
            results.append(result)
            with open(out / f"{backbone}_{category}.json", "w") as handle:
                json.dump(result, handle, indent=2)
            logger.info(
                f"  {category:<12} max {result['image_auroc_max']:.4f}  "
                f"topk {result['image_auroc_topk']:.4f}  "
                f"pixel {result['pixel_auroc']:.4f}  PRO {result['pro']:.4f}"
            )

        del encoder, vision_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Fold in runs from earlier invocations so the table is cumulative: adding a
    # backbone should not mean re-running the ones already measured under the
    # same protocol. Keyed by (backbone, category), and THIS run wins any
    # collision, so a re-run with a changed config replaces the stale entry.
    if not args.no_merge:
        seen = {(r["backbone"], r["category"]) for r in results}
        for path in sorted(out.glob("*.json")):
            if path.name == "summary.json":
                continue
            try:
                previous = json.load(open(path))
            except (OSError, json.JSONDecodeError):
                continue
            key = (previous.get("backbone"), previous.get("category"))
            if key not in seen and previous.get("split") == args.split:
                results.append(previous)
                seen.add(key)
        logger.info(f"table covers {len(results)} runs (this run plus earlier ones)")

    for metric, title in (
        ("image_auroc_max", "IMAGE AUROC — max aggregation (PatchCore's choice)"),
        ("image_auroc_topk", "IMAGE AUROC — top-k mean"),
        ("image_auroc_patchcore", "IMAGE AUROC — PatchCore re-weighting"),
        ("pixel_auroc", "PIXEL AUROC"),
        ("pro", "PRO"),
    ):
        print_table(results, metric, title)

    with open(out / "summary.json", "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {out}/summary.json  ({len(results)} runs, split={args.split})\n")


if __name__ == "__main__":
    main()
