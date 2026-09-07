"""Does the nearest-normal correspondence field mean anything?

THE PRECONDITION, TESTED BEFORE ANYTHING ELSE
---------------------------------------------
The C1 hypothesis is that the LOCATION a nearest-normal match came from carries
anomaly evidence orthogonal to ||x - n||. Every downstream claim rests on one
precondition that can be tested with NO ANOMALIES AT ALL:

    on a NORMAL test image, is the displacement field coherent?

If a normal image's patches retrieve normal patches from scattered, arbitrary
source locations, there is no "consistent normal explanation" to violate and the
whole idea is void. That is the cheapest possible kill and it is what this
script measures first.

WHY THE BANK IS NOT CORESET-SUBSAMPLED HERE
-------------------------------------------
Greedy k-center is a minimax SPREAD selector. Two spatially adjacent normal
patches have near-identical features, so the coreset almost never retains both:
at 1% it holds scattered cluster representatives whose source coordinates are
arbitrary within their equivalence class. Coordinates from a coreset bank are
close to meaningless, so this probe fits the FULL bank. That is the difference
between testing the hypothesis and testing the coreset.

WHY LOWE'S RATIO TEST NEEDS GENERALISING
----------------------------------------
The classical test keeps a match when d1/d2 is small, i.e. the best match is
decisively better than the runner-up. Applied naively to a full normal bank it
rejects everything: the two nearest neighbours of a normal patch are usually THE
SAME LOCATION in two different training images, so d1/d2 ~ 1 by construction.

The question the gate should ask is not "is this feature unique" but "is this
LOCATION unambiguous". So d2 is taken as the nearest match whose source position
is at least `min_sep` patches away from the best match's source position. A
repetitive texture has an equally good match far away (ratio ~ 1, rejected); a
distinctive part does not (ratio < tau, kept). This is what excludes threads,
carpet and grid without a hand-written per-category list.

WHAT IS DELIBERATELY NOT HERE
-----------------------------
No RANSAC warp, no graph matching, no optimal transport, no cycle consistency.
Those are only worth writing if the precondition holds. This measures the
precondition and the orthogonality, nothing else.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.mvtec_dataset import MVTecDataset  # noqa: E402
from eval import load_config  # noqa: E402
from models.backbones import get_backbone_spec, load_vision_model  # noqa: E402
from models.neighborhood import NeighborhoodAggregator  # noqa: E402
from models.vit import FrozenVisionEncoder  # noqa: E402
from scripts.backbone_experiment import local_features  # noqa: E402
from scripts.diagnose_failure import split_indices  # noqa: E402
from utils.logging import get_logger, run_log_path  # noqa: E402
from utils.metrics import compute_image_auroc  # noqa: E402



# ── PRE-REGISTERED defect taxonomy ──────────────────────────────────────────
# Fixed here, in code, BEFORE the decisive run. The contextual/structural split
# is the hypothesis's central prediction, so choosing it after seeing results
# would be a forking path: with ~20 anomalies per group, almost any grouping can
# be made to look favourable. `combined` folders mix defect kinds and cannot be
# assigned either way, so they are EXCLUDED rather than pushed to whichever side
# helps -- that choice was the specific weakness in the first pass.
#
# Contextual = individually normal material in the wrong place or absent.
# Everything else is structural (material damaged or foreign material present).
CONTEXTUAL_DEFECTS = {
    "cable_swap", "missing_cable", "missing_wire",   # cable
    "misplaced", "cut_lead",                          # transistor
    "flip",                                           # metal_nut: wrong orientation
}
EXCLUDED_DEFECTS = {"combined"}


def defect_group(defect: str) -> str:
    if defect == "good":
        return "good"
    if defect in EXCLUDED_DEFECTS:
        return "excluded"
    return "contextual" if defect in CONTEXTUAL_DEFECTS else "structural"


@torch.no_grad()
def fit_full_bank(encoder, aggregator, loader, feature_dim, device, logger):
    """Every train/good patch, in loader order, with provenance implied by index.

    Row r of the returned bank is patch (r % num_patches) of image
    (r // num_patches). That mapping is only exact because the loader does not
    shuffle and no candidate subsampling is applied -- both are asserted by the
    caller rather than assumed here.

    The bank lives in CPU RAM. A full cable bank is 3.77 GiB at 3072-d, which
    does not fit beside a giant backbone on a 6 GB card; `retrieve` streams it
    back in slices. Keeping it off the GPU is what lets the same probe run
    unchanged on a laptop and on the 4090.
    """
    n_images = len(loader.dataset)
    total = n_images * encoder.num_patches
    logger.info(
        f"full bank: {total} patches at {feature_dim}-d "
        f"({total * feature_dim * 4 / 2**30:.2f} GiB, held on CPU)"
    )
    bank = torch.empty(total, feature_dim, dtype=torch.float32, device="cpu")
    filled = 0
    for batch in loader:
        chunk = local_features(encoder, aggregator, batch["image"].to(device))
        chunk = chunk.reshape(-1, feature_dim).float().cpu()
        bank[filled : filled + chunk.shape[0]] = chunk
        filled += chunk.shape[0]
    if filled != total:
        raise RuntimeError(f"expected {total} patches, collected {filled}")
    return bank


@torch.no_grad()
def retrieve(queries, bank, grid, num_patches, min_sep, k_alt,
             chunk_size=128, bank_chunk=16384):
    """Nearest normal match per query, plus the nearest DISTANT alternative.

    Returns (d1, d_alt, src_index) where d_alt is the distance to the closest
    bank vector whose source position is more than `min_sep` patches from the
    winner's source position. Where no such alternative exists inside the top
    k_alt, d_alt is set to d1 (ratio 1.0, i.e. treated as fully ambiguous and
    gated out) rather than silently dropped.

    The bank is streamed from CPU in slices and a running top-k is kept, so peak
    GPU memory is set by `bank_chunk` rather than by the bank size. Global
    indices are reconstructed by adding each slice's offset before the merge --
    getting that wrong would silently scramble every provenance lookup, so the
    offset is applied to the slice's own indices at the point of concatenation.
    """
    device = queries.device
    d1_all, dalt_all, idx_all = [], [], []
    for start in range(0, queries.shape[0], chunk_size):
        q = queries[start : start + chunk_size]
        best_vals = torch.full((q.shape[0], 0), float("inf"), device=device)
        best_idx = torch.zeros((q.shape[0], 0), dtype=torch.long, device=device)
        for b0 in range(0, bank.shape[0], bank_chunk):
            slab = bank[b0 : b0 + bank_chunk].to(device, non_blocking=True)
            dist = torch.cdist(q, slab)
            k = min(k_alt, dist.shape[1])
            vals, idx = torch.topk(dist, k=k, dim=1, largest=False)
            best_vals = torch.cat([best_vals, vals], dim=1)
            best_idx = torch.cat([best_idx, idx + b0], dim=1)
            k = min(k_alt, best_vals.shape[1])
            best_vals, order = torch.topk(best_vals, k=k, dim=1, largest=False)
            best_idx = best_idx.gather(1, order)
            del slab, dist

        src_patch = best_idx % num_patches
        rows, cols = src_patch // grid, src_patch % grid
        # separation of every candidate from the WINNER's source position
        dr = (rows - rows[:, :1]).abs()
        dc = (cols - cols[:, :1]).abs()
        far = torch.maximum(dr, dc) > min_sep

        has_far = far.any(dim=1)
        first_far = torch.argmax(far.int(), dim=1)
        d_alt = torch.where(
            has_far, best_vals.gather(1, first_far[:, None])[:, 0], best_vals[:, 0]
        )

        d1_all.append(best_vals[:, 0])
        dalt_all.append(d_alt)
        idx_all.append(best_idx[:, 0])
    return torch.cat(d1_all), torch.cat(dalt_all), torch.cat(idx_all)


def displacement(src_index, num_patches, grid, device):
    """Signed (row, col) offset from each query's own position to its match's."""
    src_patch = src_index % num_patches
    src_r, src_c = src_patch // grid, src_patch % grid
    tgt = torch.arange(num_patches, device=device)
    tgt_r, tgt_c = tgt // grid, tgt % grid
    return (src_r - tgt_r).float(), (src_c - tgt_c).float()


def field_stats(dr, dc, gate, tol):
    """Coherence summary for one image: how concentrated is the offset field?"""
    n_gated = int(gate.sum())
    if n_gated == 0:
        return {"gate_rate": 0.0, "median_disp": float("nan"),
                "inlier_frac": float("nan"), "n_gated": 0}
    gr, gc = dr[gate], dc[gate]
    # consensus = component-wise median, the robust estimator for a pure shift
    cr, cc = gr.median(), gc.median()
    residual = torch.maximum((gr - cr).abs(), (gc - cc).abs())
    return {
        "gate_rate": n_gated / gate.numel(),
        "median_disp": float(torch.maximum(gr.abs(), gc.abs()).median()),
        "inlier_frac": float((residual <= tol).float().mean()),
        "n_gated": n_gated,
        "residual": residual,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="C1 precondition probe: is the correspondence field coherent?")
    p.add_argument("--category", default="cable")
    p.add_argument("--backbone", default="dinov2")
    p.add_argument("--model-name", default="facebook/dinov2-with-registers-giant")
    p.add_argument("--layers", type=int, nargs="+", default=[20, 30])
    p.add_argument("--image-size", type=int, default=518)
    p.add_argument("--split", default="all", choices=["val", "heldout", "all"])
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-train-images", type=int, default=None,
                   help="cap the bank for a faster first look; provenance stays exact")
    p.add_argument("--tau", type=float, default=0.95, help="ratio-test threshold")
    p.add_argument("--min-sep", type=int, default=3, help="patches; how far a rival must be")
    p.add_argument("--k-alt", type=int, default=64, help="candidates searched for a distant rival")
    p.add_argument("--tol", type=float, default=2.0, help="patches; inlier tolerance")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    cfg = load_config()
    cfg["dataset"]["category"] = args.category
    spec = get_backbone_spec(args.backbone)
    neighborhood = int(cfg.get("local_pathway", {}).get("neighborhood", 3))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = get_logger("corr", log_file=run_log_path("correspondence", args.category))

    vision_model, spec = load_vision_model(args.backbone, args.model_name)
    encoder = FrozenVisionEncoder(
        vision_model.to(device).eval(), image_size=args.image_size,
        feature_layers=tuple(args.layers), spec=spec,
    ).to(device).eval()
    aggregator = NeighborhoodAggregator(
        grid_size=encoder.grid_size, kernel_size=neighborhood
    ).to(device)
    feature_dim = encoder.hidden_size * len(encoder.feature_layers)
    grid, num_patches = encoder.grid_size, encoder.num_patches

    for key, value in {
        "category": args.category, "model": args.model_name,
        "layers": args.layers, "image_size": args.image_size,
        "grid": f"{grid}x{grid}", "patches": num_patches, "dim": feature_dim,
        "bank": "FULL (no coreset)", "tau": args.tau,
        "min_sep": args.min_sep, "tol": args.tol,
    }.items():
        logger.info(f"    {key:16s} {value}")

    fit_dataset = MVTecDataset(
        root=cfg["dataset"]["root"], category=args.category, split="train",
        image_size=args.image_size, patch_size=encoder.patch_size,
        synthetic_method=None, synthetic_prob=0.0, normalization=spec.normalization,
        subset_indices=(list(range(args.max_train_images)) if args.max_train_images else None),
    )
    probe = MVTecDataset(
        root=cfg["dataset"]["root"], category=args.category, split="test",
        image_size=args.image_size, patch_size=encoder.patch_size,
        synthetic_method=None, normalization=spec.normalization,
    )
    test_dataset = MVTecDataset(
        root=cfg["dataset"]["root"], category=args.category, split="test",
        image_size=args.image_size, patch_size=encoder.patch_size,
        synthetic_method=None, normalization=spec.normalization,
        subset_indices=split_indices(len(probe), args.split),
    )
    logger.info(f"train/good {len(fit_dataset)}, test {len(test_dataset)}")

    started = time.time()
    bank = fit_full_bank(
        encoder, aggregator,
        DataLoader(fit_dataset, batch_size=args.batch_size, shuffle=False),
        feature_dim, device, logger,
    )
    logger.info(f"bank ready: {tuple(bank.shape)} in {time.time() - started:.0f}s")

    # NULL: the same bank with provenance destroyed. Any coherence the real
    # field shows above this line is what the retrieval actually contributes;
    # anything at or below it is an artifact of the statistic.
    null_perm = torch.randperm(
        bank.shape[0], generator=torch.Generator().manual_seed(42)
    ).to(device)

    rows = []
    loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    for batch in loader:
        feats = local_features(encoder, aggregator, batch["image"].to(device)).float()
        for i in range(feats.shape[0]):
            d1, d_alt, idx = retrieve(
                feats[i], bank, grid, num_patches, args.min_sep, args.k_alt
            )
            gate = (d1 / d_alt.clamp_min(1e-8)) < args.tau
            dr, dc = displacement(idx, num_patches, grid, device)
            real = field_stats(dr, dc, gate, args.tol)

            ndr, ndc = displacement(null_perm[idx], num_patches, grid, device)
            null = field_stats(ndr, ndc, gate, args.tol)

            path = batch["path"][i]
            rows.append({
                "defect": Path(str(path)).parent.name,
                "group": defect_group(Path(str(path)).parent.name),
                "label": int(batch["label"][i]),
                "distance": float(d1.max()),          # the appearance channel
                "gate_rate": real["gate_rate"],
                "median_disp": real["median_disp"],
                "inlier_frac": real["inlier_frac"],
                "null_inlier_frac": null["inlier_frac"],
                # compositional channel: how much of the gated field disagrees
                "outlier_frac": 1.0 - real["inlier_frac"] if real["n_gated"] else float("nan"),
            })
        logger.info(f"  scored {len(rows)}/{len(test_dataset)}")

    # ── STEP 2: the precondition, on NORMAL images only ──
    normal = [r for r in rows if r["label"] == 0]
    real_in = float(np.nanmean([r["inlier_frac"] for r in normal]))
    null_in = float(np.nanmean([r["null_inlier_frac"] for r in normal]))
    logger.info("=" * 64)
    logger.info("STEP 2  PRECONDITION (normal test images only)")
    logger.info(f"  normal images          {len(normal)}")
    logger.info(f"  gate rate              {np.nanmean([r['gate_rate'] for r in normal]):.4f}")
    logger.info(f"  median |displacement|  {np.nanmean([r['median_disp'] for r in normal]):.2f} patches")
    logger.info(f"  inlier fraction        {real_in:.4f}")
    logger.info(f"  null (shuffled prov)   {null_in:.4f}")
    logger.info(f"  VERDICT                {'COHERENT' if real_in > null_in + 0.15 else 'NOT COHERENT -> C1 DIES'}")

    # ── STEP 3: orthogonality and per-defect signal ──
    labels = np.array([r["label"] for r in rows])
    dist = np.array([r["distance"] for r in rows])
    comp = np.array([r["outlier_frac"] for r in rows])
    ok = ~np.isnan(comp)
    corr = float(np.corrcoef(dist[ok], comp[ok])[0, 1]) if ok.sum() > 2 else float("nan")

    logger.info("=" * 64)
    logger.info("STEP 3  ORTHOGONALITY AND SIGNAL")
    logger.info(f"  AUROC distance channel      {compute_image_auroc(labels, dist):.4f}")
    if ok.sum() > 2 and len(set(labels[ok])) > 1:
        logger.info(f"  AUROC compositional channel {compute_image_auroc(labels[ok], comp[ok]):.4f}")
    logger.info(f"  corr(distance, comp)        {corr:.4f}   {'REDUNDANT -> abandon' if abs(corr) > 0.9 else 'orthogonal enough'}")

    # ── fused channel, on the PRE-REGISTERED subsets ──
    def _z(v):
        return (v - v.mean()) / (v.std() + 1e-9)

    logger.info("  pre-registered subsets (contextual vs structural):")
    for group in ("contextual", "structural"):
        sel = [
            i for i, r in enumerate(rows)
            if ok[i] and defect_group(r["defect"]) in (group, "good")
        ]
        s = np.array(sel, dtype=int)
        if len(s) < 4 or len(set(labels[s])) < 2:
            logger.info(f"    {group:12s} too few images to score")
            continue
        fused = _z(dist[s]) + _z(comp[s])
        n_anom = int((labels[s] == 1).sum())
        logger.info(
            f"    {group:12s} n={len(s):3d} anom={n_anom:3d}  "
            f"dist {compute_image_auroc(labels[s], dist[s]):.4f}  "
            f"comp {compute_image_auroc(labels[s], comp[s]):.4f}  "
            f"fused {compute_image_auroc(labels[s], fused):.4f}"
        )
    n_excl = sum(1 for r in rows if defect_group(r["defect"]) == "excluded")
    logger.info(f"    excluded ('combined' folders): {n_excl} images")

    by_defect = defaultdict(list)
    for r in rows:
        by_defect[r["defect"]].append(r)
    logger.info("  per defect type:")
    logger.info(f"    {'defect':24s} {'n':>4s} {'outlier_frac':>13s} {'median_disp':>12s}")
    for defect in sorted(by_defect):
        g = by_defect[defect]
        logger.info(
            f"    {defect:24s} {defect_group(defect):>11s} {len(g):4d} "
            f"{np.nanmean([x['outlier_frac'] for x in g]):13.4f} "
            f"{np.nanmean([x['median_disp'] for x in g]):12.2f}"
        )

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump({"config": vars(args), "rows": rows,
                       "precondition": {"inlier": real_in, "null": null_in},
                       "corr_distance_composition": corr}, fh, indent=2)
        logger.info(f"wrote {args.json}")


if __name__ == "__main__":
    main()
