"""Is the remaining screw gap our features, or our pipeline?

    frozen backbone -> raw patch tokens -> 3x3 pool -> coreset -> kNN -> metrics

That is the whole detector. No Q-Former, no contextual Mahalanobis, no frequency
stream, no weighted fusion, no training, no grounding. One variable moves
between arms: which backbone produced the tokens.

WHY THIS AND NOT eval.py
------------------------
eval.py scores through SPADE, which fuses three streams with hand-picked
weights. Two of those streams are BLIP-2-specific -- DINOv2 has no Q-Former to
contextualise with -- so a fused number could not be compared across backbones
at all. Running the local detector alone is the only comparison that isolates
the representation.

Every component below is the SAME object the main pipeline uses:
NeighborhoodAggregator, CoresetMemoryBank and its greedy k-center,
patches_to_heatmap with the configured smoothing, the seed-42 val/heldout split,
and compute_image_auroc / compute_pixel_auroc / compute_pro. The arithmetic is
shared, so an A-vs-B difference is the backbone and not the harness.

CONTROL: run the blip2 arm through THIS script too, rather than comparing
against a number produced by a different code path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.mvtec_dataset import MVTecDataset  # noqa: E402
from eval import load_config  # noqa: E402
from models.backbones import get_backbone_spec, load_vision_model  # noqa: E402
from models.memory_bank import CoresetMemoryBank  # noqa: E402
from models.neighborhood import NeighborhoodAggregator  # noqa: E402
from models.vit import FrozenVisionEncoder  # noqa: E402
from scripts.diagnose_failure import split_indices  # noqa: E402
from utils.heatmap import patches_to_heatmap  # noqa: E402
from utils.logging import get_logger, run_log_path  # noqa: E402
from utils.metrics import compute_image_auroc, compute_pixel_auroc, compute_pro  # noqa: E402


def top_k_for(n_patches: int) -> int:
    """Identical to SPADE.top_k_for, so aggregation matches the main pipeline."""
    return max(1, min(round(3 * n_patches / 256), n_patches))


@torch.no_grad()
def local_features(encoder, aggregator, images):
    """image -> raw tapped tokens, concatenated, neighbourhood-pooled.

    This is exactly `local_source: "raw"` from the main pipeline: the tapped
    blocks straight from the frozen encoder, with no trainable layer between
    them and the bank.
    """
    encoded = encoder(images, return_layers=True)
    patches = torch.cat([encoder.strip_prefix(h) for h in encoded["layers"]], dim=-1)
    return aggregator(patches)


@torch.no_grad()
def fit_bank(encoder, aggregator, loader, bank, device, logger, max_candidates=None):
    """Collect every train/good patch, then build the coreset.

    The buffer is PRE-ALLOCATED and filled by slice rather than concatenated
    from a list. `torch.cat` needs the source chunks and the destination alive
    at once, so it peaks at twice the final size -- for dinov2-giant that is
    3072-d x 438k patches = 5.4 GB steady and ~10.8 GB at the join, which is
    where a large-backbone run would die after twenty minutes of work.

    The candidate count is deliberately NOT reduced for wide features. Bank size
    is coreset_ratio x candidates, and bank density is worth several AUROC
    points (measured: 911 -> 3277 vectors moved screw 0.8545 -> 0.8960). Shrinking
    the pool to save memory would confound a backbone comparison with a bank-size
    change. Use --max-candidates only if RAM forces it, and then for every arm.
    """
    n_images = len(loader.dataset)
    total = n_images * encoder.num_patches
    keep = total if max_candidates is None else min(total, int(max_candidates))
    gigabytes = keep * bank.feature_dim * 4 / 2**30
    logger.info(
        f"collecting {keep} of {total} patches at {bank.feature_dim}-d "
        f"({gigabytes:.2f} GiB held)"
    )

    features = torch.empty(keep, bank.feature_dim, dtype=torch.float32)
    generator = torch.Generator().manual_seed(42)
    probability = keep / max(total, 1)
    filled = 0

    for batch in loader:
        chunk = local_features(
            encoder, aggregator, batch["image"].to(device)
        ).reshape(-1, bank.feature_dim).float().cpu()
        if probability < 1.0:
            mask = torch.rand(chunk.shape[0], generator=generator) < probability
            chunk = chunk[mask]
        room = min(chunk.shape[0], keep - filled)
        if room <= 0:
            continue
        features[filled : filled + room] = chunk[:room]
        filled += room

    features = features[:filled]
    info = bank.fit(features.to(device))
    logger.info(
        f"bank: {info['selected']} of {info['candidates']} candidate patches "
        f"({bank.feature_dim}-d)"
    )
    return info


@torch.no_grad()
def score_split(encoder, aggregator, bank, loader, device, image_size, patch_size, sigma):
    labels, masks, maps, features_per_image = [], [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        feats = local_features(encoder, aggregator, images)
        scores = bank(feats)
        for i in range(images.shape[0]):
            labels.append(int(batch["label"][i]))
            m = batch["mask"][i]
            masks.append(m.numpy() if isinstance(m, torch.Tensor) else m)
            maps.append(
                patches_to_heatmap(
                    scores[i].detach().cpu(), image_size=image_size,
                    patch_size=patch_size, normalize=False, smooth_sigma=sigma,
                )
            )
            features_per_image.append((feats[i : i + 1], scores[i : i + 1]))
    return np.array(labels), np.stack(masks), np.stack(maps), features_per_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Backbone comparison: raw features -> kNN")
    parser.add_argument("--backbone", required=True, choices=["blip2", "dinov2"])
    parser.add_argument("--model-name", default=None, help="override the default HF repo")
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--category", default="screw")
    parser.add_argument("--split", default="heldout", choices=["val", "heldout", "all"])
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--coreset-ratio", type=float, default=None)
    parser.add_argument("--max-candidates", type=int, default=None,
                        help="cap the candidate pool if RAM is tight; SHRINKS the "
                             "bank proportionally, so apply it to every arm or the "
                             "comparison is confounded")
    parser.add_argument("--json", default=None, help="write the result here")
    args = parser.parse_args()

    cfg = load_config()
    cfg["dataset"]["category"] = args.category
    spec = get_backbone_spec(args.backbone)

    image_size = args.image_size or int(cfg["vit"]["image_size"])
    smooth_sigma = float(cfg.get("scoring", {}).get("smooth_sigma", 0.0))
    bank_cfg = dict(cfg.get("memory_bank", {}))
    if args.coreset_ratio is not None:
        bank_cfg["coreset_ratio"] = args.coreset_ratio
    neighborhood = int(cfg.get("local_pathway", {}).get("neighborhood", 3))

    logger = get_logger(
        "backbone", log_file=run_log_path(f"backbone_{args.backbone}", args.category)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"loading {args.backbone}: {args.model_name or spec.default_model}")
    vision_model, spec = load_vision_model(args.backbone, args.model_name)
    vision_model = vision_model.to(device).eval()

    # Constructing the encoder runs a probe forward that DERIVES the prefix-token
    # count and verifies the token count really is prefix + grid**2. A wrong
    # model, resolution or patch size aborts here rather than producing a
    # misaligned heatmap that still looks like a number.
    encoder = FrozenVisionEncoder(
        vision_model, image_size=image_size, feature_layers=tuple(args.layers), spec=spec,
    ).to(device).eval()

    aggregator = NeighborhoodAggregator(
        grid_size=encoder.grid_size, kernel_size=neighborhood
    ).to(device)
    feature_dim = encoder.hidden_size * len(encoder.feature_layers)
    bank = CoresetMemoryBank(feature_dim=feature_dim, **bank_cfg).to(device)

    # ── the complete effective configuration, printed before anything runs ──
    banner = {
        "backbone": spec.name,
        "model_name": args.model_name or spec.default_model,
        "layers_requested": list(args.layers),
        "layers_resolved": list(encoder.feature_layers),
        "encoder_blocks": encoder.num_blocks,
        "input_resolution": image_size,
        "native_resolution": encoder.native_image_size,
        "position_interpolation": encoder.needs_interpolation,
        "normalization": spec.normalization,
        "prefix_tokens": encoder.n_prefix_tokens,
        "patch_size": encoder.patch_size,
        "grid_size": f"{encoder.grid_size}x{encoder.grid_size}",
        "patch_count": encoder.num_patches,
        "raw_feature_dim": feature_dim,
        "local_source": "raw",
        "neighborhood": neighborhood,
        "coreset_ratio": bank.coreset_ratio,
        "coreset_max_size": bank.max_size,
        "knn_k": bank.k,
        "image_aggregation": "max + topk_mean + patchcore (all reported)",
        "smooth_sigma": smooth_sigma,
        "category": args.category,
        "split": args.split,
        "device": str(device),
    }
    logger.info("EFFECTIVE EXPERIMENT CONFIGURATION")
    for key, value in banner.items():
        logger.info(f"    {key:24s} {value}")

    # ── abort loudly on anything incoherent ──
    if image_size % encoder.patch_size != 0:
        raise ValueError(
            f"image_size {image_size} is not divisible by patch_size "
            f"{encoder.patch_size}; the grid would not be square"
        )
    if encoder.num_patches != encoder.grid_size ** 2:
        raise ValueError("patch count does not match the grid; refusing to fit")
    expected_norm = spec.normalization
    if max(args.layers) >= encoder.num_blocks:
        raise ValueError(
            f"layer {max(args.layers)} requested from a {encoder.num_blocks}-block encoder"
        )

    # ── data: train/good for the bank, the chosen split for scoring ──
    fit_dataset = MVTecDataset(
        root=cfg["dataset"]["root"], category=args.category, split="train",
        image_size=image_size, patch_size=encoder.patch_size,
        synthetic_method=None, synthetic_prob=0.0, normalization=expected_norm,
    )
    probe = MVTecDataset(
        root=cfg["dataset"]["root"], category=args.category, split="test",
        image_size=image_size, patch_size=encoder.patch_size,
        synthetic_method=None, normalization=expected_norm,
    )
    test_dataset = MVTecDataset(
        root=cfg["dataset"]["root"], category=args.category, split="test",
        image_size=image_size, patch_size=encoder.patch_size,
        synthetic_method=None, normalization=expected_norm,
        subset_indices=split_indices(len(probe), args.split),
    )
    logger.info(
        f"train/good {len(fit_dataset)} images, {args.split} split "
        f"{len(test_dataset)} of {len(probe)} test images"
    )

    started = time.time()
    bank_info = fit_bank(
        encoder, aggregator,
        DataLoader(fit_dataset, batch_size=args.batch_size, shuffle=False),
        bank, device, logger, max_candidates=args.max_candidates,
    )
    labels, masks, maps, per_image = score_split(
        encoder, aggregator, bank,
        DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False),
        device, image_size, encoder.patch_size, smooth_sigma,
    )

    # ── image scores, three aggregations of the SAME patch scores ──
    n_patches = encoder.num_patches
    k = top_k_for(n_patches)
    max_scores, topk_scores, patchcore_scores = [], [], []
    for feats, scores in per_image:
        max_scores.append(float(scores.max()))
        topk_scores.append(float(torch.topk(scores, k=k, dim=1).values.mean()))
        patchcore_scores.append(float(bank.patchcore_reweight(feats, scores)))

    results = {
        **banner,
        "bank_size": bank_info["selected"],
        "bank_candidates": bank_info["candidates"],
        "image_auroc_max": compute_image_auroc(labels, np.array(max_scores)),
        "image_auroc_topk_mean": compute_image_auroc(labels, np.array(topk_scores)),
        "image_auroc_patchcore": compute_image_auroc(labels, np.array(patchcore_scores)),
        "n_images": int(len(labels)),
        "n_normal": int((labels == 0).sum()),
        "n_anomalous": int((labels == 1).sum()),
        "seconds": round(time.time() - started, 1),
    }
    if masks.max() > 0:
        results["pixel_auroc"] = compute_pixel_auroc(masks, maps)
        try:
            results["pro"] = compute_pro(masks, maps)
        except Exception as exc:  # noqa: BLE001 - secondary metric
            logger.warning(f"PRO failed ({type(exc).__name__}: {exc})")
            results["pro"] = float("nan")

    print("\n" + "=" * 74)
    print(f"LOCAL kNN DETECTOR  —  {spec.name}  layers {list(encoder.feature_layers)}  "
          f"({args.category}, {args.split})")
    print("=" * 74)
    print(f"  raw feature dim        {feature_dim}")
    print(f"  bank size              {results['bank_size']} of {results['bank_candidates']}")
    print(f"  image AUROC   max      {results['image_auroc_max']:.4f}")
    print(f"  image AUROC   topk     {results['image_auroc_topk_mean']:.4f}")
    print(f"  image AUROC   patchcore{results['image_auroc_patchcore']:>8.4f}")
    print(f"  pixel AUROC            {results.get('pixel_auroc', float('nan')):.4f}")
    print(f"  PRO                    {results.get('pro', float('nan')):.4f}")
    print("=" * 74 + "\n")

    if args.json:
        with open(args.json, "w") as handle:
            json.dump(results, handle, indent=2, default=str)
        logger.info(f"wrote {args.json}")


if __name__ == "__main__":
    main()
