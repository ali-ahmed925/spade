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


# ── v2: RELATIONAL CONSISTENCY ──────────────────────────────────────────────
# v1 asked "is every patch displaced by the SAME amount?" -- deviation from one
# global median shift, aggregated as a fraction over the whole image. It was
# falsified: contextual AUROC 0.6765 vs structural 0.6752, no specificity at all.
#
# Three of the four reasons it failed are structural, not tuning:
#   * a fraction over ~1000 patches dilutes a 20-80 patch component to nothing;
#   * one global consensus penalises ANY departure from pure translation, so
#     legitimate rotation put normal images at a 4% outlier floor;
#   * tol=2 scored a component displaced by 2 patches as an inlier.
#
# v2 replaces the STATISTIC and touches nothing upstream. For a neighbouring
# pair the relational error unfolds to
#
#     e_ij = ||(q_j - q_i) - (p_j - p_i)|| = ||delta_j - delta_i||
#
# which is the discrete GRADIENT of the displacement field. Being a difference
# of displacements, every spatially smooth deformation cancels to first order --
# a rotation theta contributes only ~theta*||p_j - p_i||, small because the
# neighbourhood is small. So it responds ONLY at discontinuities, and a
# misplaced component is exactly a step discontinuity at its boundary.
#
# The gate is what should buy specificity: a structural defect has no valid
# normal counterpart and is removed before this statistic sees it, while a
# compositional defect has a perfectly good counterpart in the wrong place and
# so survives the gate and produces a step.


def neighbor_pairs(grid: int, radius: int = 1, device=None):
    """Every unordered neighbouring pair (i, j) on the patch grid, once each.

    Each offset is emitted only in its lexicographically positive form
    ((dr, dc) > (0, 0)), so an edge appears once rather than twice -- counting
    both directions would leave every quantile unchanged but double the pair
    totals, making `valid_pair_frac` silently wrong.

    Boundary patches naturally receive fewer neighbours because each offset is
    restricted to the sub-grid where both endpoints exist.
    """
    if radius < 1:
        raise ValueError(f"radius must be >= 1, got {radius}")
    idx_i, idx_j = [], []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if (dr, dc) == (0, 0) or not (dr > 0 or (dr == 0 and dc > 0)):
                continue
            r0, r1 = max(0, -dr), grid - max(0, dr)
            c0, c1 = max(0, -dc), grid - max(0, dc)
            if r1 <= r0 or c1 <= c0:
                continue
            rr = torch.arange(r0, r1, device=device)
            cc = torch.arange(c0, c1, device=device)
            R, C = torch.meshgrid(rr, cc, indexing="ij")
            idx_i.append((R * grid + C).reshape(-1))
            idx_j.append(((R + dr) * grid + (C + dc)).reshape(-1))
    return torch.cat(idx_i), torch.cat(idx_j)


def relational_residuals(src_index, gate, grid, num_patches, pair_i, pair_j,
                         same_source: bool = True):
    """e_ij = ||delta_j - delta_i||_2 per edge, plus which edges count.

    Reuses `displacement` for the index decoding rather than repeating it, so
    the row-major arithmetic verified in tests has exactly one implementation.

    SOURCE-IMAGE RULE (chosen deliberately, see the plan). q_j - q_i subtracts
    coordinates that live in two different normal images unless a_i == a_j.
    Those frames are not necessarily jointly realisable as one normal
    configuration, so by default an edge only counts when both endpoints matched
    into the SAME training image -- each edge is then a statement about one real,
    observed configuration. `same_source=False` exposes the permissive variant
    for comparison; it silently assumes the training images are mutually
    aligned, which turns a legitimate component-position difference between two
    normal images into a false relational error.
    """
    dr, dc = displacement(src_index, num_patches, grid, src_index.device)
    src_img = src_index // num_patches

    e = torch.sqrt(
        (dr[pair_j] - dr[pair_i]) ** 2 + (dc[pair_j] - dc[pair_i]) ** 2
    )
    gated = gate[pair_i] & gate[pair_j]
    same = src_img[pair_i] == src_img[pair_j]
    valid = gated & same if same_source else gated
    return e, valid, gated, same


def relational_stats(e, valid, gated, same, min_pairs: int = 8):
    """Distribution of the relational residual over the edges that count.

    p95 is the PRE-REGISTERED primary image score: the 95th-percentile
    disagreement, in patch units, between how two nearby test patches sit
    relative to each other and how their retrieved normal counterparts do.
    `max` alone would let one bad match decide an image; a mean would reproduce
    v1's dilution failure. The rest are logged for diagnosis, not for choosing
    a winner afterwards.
    """
    nan = float("nan")
    n_valid = int(valid.sum())
    stats = {
        "n_valid_pairs": n_valid,
        "valid_pair_frac": n_valid / max(int(valid.numel()), 1),
        # of the edges that pass the gate, how many share a source image -- the
        # number that says whether the same-source rule leaves enough evidence
        "same_source_pair_frac": (
            float(same[gated].float().mean()) if int(gated.sum()) else nan
        ),
    }
    if n_valid < min_pairs:
        stats.update({f"relational_{k}": nan
                      for k in ("mean", "median", "p90", "p95", "max")})
        return stats
    ev = e[valid]
    q = torch.quantile(ev, torch.tensor([0.5, 0.9, 0.95], device=ev.device))
    stats.update({
        "relational_mean": float(ev.mean()),
        "relational_median": float(q[0]),
        "relational_p90": float(q[1]),
        "relational_p95": float(q[2]),
        "relational_max": float(ev.max()),
    })
    return stats


def relational_patch_map(e, valid, pair_i, pair_j, num_patches):
    """Per-patch relational score: mean residual over its valid incident edges.

    Only for the heatmap and the visualisation -- the image score stays
    edge-level, which avoids having to decide how to collapse neighbours into a
    patch (a boundary patch has only some of its edges crossing the boundary, so
    a median over neighbours would suppress exactly the signal we want).
    """
    total = torch.zeros(num_patches, device=e.device)
    count = torch.zeros(num_patches, device=e.device)
    ev, pi, pj = e[valid], pair_i[valid], pair_j[valid]
    for side in (pi, pj):
        total.scatter_add_(0, side, ev)
        count.scatter_add_(0, side, torch.ones_like(ev))
    return total / count.clamp_min(1.0)


def write_visualisations(viz_rows, rows, grid, num_patches, out_dir, per_group,
                         logger, radius=1, same_source=True):
    """Draw what the relational score is actually reacting to.

    A number like "p95 = 1.8 patch units" is not interpretable on its own: it
    cannot distinguish a genuine relational break at a component boundary from a
    scatter of bad matches in ambiguous texture. Three panels per image:

      1. the input with the per-patch relational score overlaid;
      2. the displacement field as arrows p_i -> q_i, gated patches only, so a
         misplaced region should appear as a block of arrows pointing somewhere
         else while its surroundings point nowhere;
      3. the edges themselves, with high-residual edges in red -- these should
         trace the BOUNDARY of a displaced component, not fill its interior,
         because the statistic is a gradient.

    Sampled evenly across good / contextual / structural so the comparison is
    like-for-like rather than a gallery of the worst cases.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError as exc:
        logger.warning(f"visualisation skipped ({exc})")
        return

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pair_i, pair_j = neighbor_pairs(grid, radius)

    chosen, seen = [], defaultdict(int)
    for path, defect in ((v[0], v[1]) for v in viz_rows):
        g = defect_group(defect)
        if seen[g] < per_group:
            seen[g] += 1
            chosen.append(path)

    for path, defect, idx, gate in viz_rows:
        if path not in chosen:
            continue
        e, valid, gated, same = relational_residuals(
            idx, gate, grid, num_patches, pair_i, pair_j, same_source=same_source
        )
        pmap = relational_patch_map(e, valid, pair_i, pair_j, num_patches)
        dr, dc = displacement(idx, num_patches, grid, idx.device)

        fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
        fig.suptitle(f"{defect}  ({defect_group(defect)})   {Path(path).name}", fontsize=11)

        img = Image.open(path).convert("RGB")
        ax[0].imshow(img, extent=(0, grid, grid, 0))
        ax[0].imshow(pmap.reshape(grid, grid), extent=(0, grid, grid, 0),
                     alpha=0.55, cmap="inferno")
        ax[0].set_title("per-patch relational score")

        tgt = torch.arange(num_patches)
        pr, pc = (tgt // grid).float(), (tgt % grid).float()
        g_ = gate.bool()
        ax[1].quiver(pc[g_], pr[g_], dc[g_], -dr[g_], pmap[g_],
                     angles="xy", scale_units="xy", scale=1, cmap="inferno", width=0.003)
        ax[1].set_xlim(0, grid); ax[1].set_ylim(grid, 0); ax[1].set_aspect("equal")
        ax[1].set_title(f"displacement p->q  ({int(g_.sum())}/{num_patches} gated)")

        ev = e[valid]
        thresh = float(torch.quantile(ev, 0.95)) if ev.numel() > 8 else float("inf")
        vi, vj, vv = pair_i[valid], pair_j[valid], ev
        for lo, hi, colour, lw in ((-1.0, thresh, "0.75", 0.4),
                                   (thresh, float("inf"), "red", 1.2)):
            m = (vv > lo) & (vv <= hi)
            for a, b in zip(vi[m].tolist(), vj[m].tolist()):
                ax[2].plot([a % grid, b % grid], [a // grid, b // grid],
                           color=colour, linewidth=lw)
        ax[2].set_xlim(0, grid); ax[2].set_ylim(grid, 0); ax[2].set_aspect("equal")
        ax[2].set_title(f"edges; red = top 5% residual ({int(valid.sum())} valid)")

        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout()
        name = f"{defect_group(defect)}_{defect}_{Path(path).stem}.png"
        fig.savefig(out / name, dpi=110, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"wrote {len(chosen)} visualisations to {out}")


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
    p.add_argument("--radius", type=int, default=1,
                   help="v2: neighbourhood radius in patches. Small is deliberate -- "
                        "it is what makes the statistic invariant to smooth rotation "
                        "and scale, since those contribute ~theta*||p_j - p_i||")
    p.add_argument("--cross-source", action="store_true",
                   help="v2: count edges whose endpoints matched into DIFFERENT "
                        "training images. Off by default: those coordinates are not "
                        "necessarily jointly realisable as one normal configuration")
    p.add_argument("--viz-dir", default=None, help="write correspondence diagnostics here")
    p.add_argument("--viz-n", type=int, default=6, help="images to visualise per group")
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
        "radius": args.radius,
        "source_rule": "cross-source" if args.cross_source else "same-source only",
        "primary_score": "relational_p95 (pre-registered)",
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

    # built once: the edge set is a property of the grid, not of any image
    pair_i, pair_j = neighbor_pairs(grid, args.radius, device=device)
    logger.info(f"    {'edges':16s} {pair_i.numel()} at radius {args.radius}")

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

    rows, _viz = [], []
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

            # v2: relational consistency, real and against the same null
            e, valid, gated, same = relational_residuals(
                idx, gate, grid, num_patches, pair_i, pair_j,
                same_source=not args.cross_source,
            )
            rel = relational_stats(e, valid, gated, same)
            ne, nvalid, ngated, nsame = relational_residuals(
                null_perm[idx], gate, grid, num_patches, pair_i, pair_j,
                same_source=not args.cross_source,
            )
            nrel = relational_stats(ne, nvalid, ngated, nsame)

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
                **rel,
                "null_relational_p95": nrel["relational_p95"],
            })
            if args.viz_dir:
                _viz.append((str(path), Path(str(path)).parent.name,
                             idx.cpu(), gate.cpu()))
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

    # ── STEP 4: v2 RELATIONAL CONSISTENCY, standalone ──────────────────────
    # Reported BEFORE and INDEPENDENTLY of any fusion. The pre-registered
    # primary is relational_p95; the criteria below were fixed before the run
    # and are evaluated here in code so the verdict is not a post-hoc reading.
    rel_all = np.array([r.get("relational_p95", np.nan) for r in rows])
    rel_ok = ~np.isnan(rel_all)
    logger.info("=" * 64)
    logger.info("STEP 4  RELATIONAL CONSISTENCY (v2, standalone)")

    n_rel_normal = [r for r in normal if not np.isnan(r.get("relational_p95", np.nan))]
    if n_rel_normal:
        rr = float(np.mean([r["relational_p95"] for r in n_rel_normal]))
        rn = float(np.mean([r["null_relational_p95"] for r in n_rel_normal]))
        logger.info(f"  normal relational p95        {rr:.4f}   (patch units)")
        logger.info(f"  shuffled-provenance null     {rn:.4f}")
        logger.info(f"  C1  precondition             "
                    f"{'PASS' if rn >= 3 * rr else 'FAIL - field not coherent under this statistic'}")
        logger.info(f"  same-source pair fraction    "
                    f"{np.nanmean([r['same_source_pair_frac'] for r in n_rel_normal]):.4f}")
        logger.info(f"  valid pair fraction          "
                    f"{np.nanmean([r['valid_pair_frac'] for r in n_rel_normal]):.4f}")
        logger.info(f"  valid pairs per image        "
                    f"{np.nanmean([r['n_valid_pairs'] for r in n_rel_normal]):.0f}")

    # C2: independence from the two channels it must not be a restatement of
    if rel_ok.sum() > 2:
        cd = float(np.corrcoef(dist[rel_ok], rel_all[rel_ok])[0, 1])
        m = rel_ok & ~np.isnan(comp)
        cv1 = float(np.corrcoef(comp[m], rel_all[m])[0, 1]) if m.sum() > 2 else float("nan")
        logger.info(f"  corr(relational, distance)   {cd:+.4f}  "
                    f"{'PASS' if abs(cd) < 0.7 else 'FAIL - not independent of appearance'}")
        logger.info(f"  corr(relational, v1 score)   {cv1:+.4f}  "
                    f"{'PASS' if abs(cv1) < 0.9 else 'FAIL - same statistic rewritten'}")

    # C3: THE DECISIVE TEST. v1 scored 0.6765 contextual vs 0.6752 structural.
    aurocs = {}
    for group in ("contextual", "structural"):
        sel = np.array([
            i for i, r in enumerate(rows)
            if rel_ok[i] and defect_group(r["defect"]) in (group, "good")
        ], dtype=int)
        if len(sel) < 4 or len(set(labels[sel])) < 2:
            logger.info(f"  AUROC {group:12s} too few images")
            continue
        aurocs[group] = compute_image_auroc(labels[sel], rel_all[sel])
        logger.info(f"  AUROC {group:12s}           {aurocs[group]:.4f}  "
                    f"(n={len(sel)}, anom={int((labels[sel] == 1).sum())})")
    if rel_ok.sum() > 2 and len(set(labels[rel_ok])) > 1:
        logger.info(f"  AUROC all anomalies          "
                    f"{compute_image_auroc(labels[rel_ok], rel_all[rel_ok]):.4f}")
    if len(aurocs) == 2:
        gap = aurocs["contextual"] - aurocs["structural"]
        logger.info(f"  SPECIFICITY GAP              {gap:+.4f}")
        logger.info(f"  C3 DECISIVE CRITERION        "
                    f"{'PASS - contextual leads by >= 0.10' if gap >= 0.10 else 'FAIL - v2 does not isolate composition'}")

    # C4: defect level. Each contextual type must beat the WORST-CASE structural.
    by_d = defaultdict(list)
    for i, r in enumerate(rows):
        if rel_ok[i]:
            by_d[r["defect"]].append(r["relational_p95"])
    struct_max = max(
        (float(np.mean(v)) for d, v in by_d.items() if defect_group(d) == "structural"),
        default=float("nan"),
    )
    logger.info(f"  per-defect relational p95 (structural ceiling = {struct_max:.4f}):")
    for d in sorted(by_d):
        mean = float(np.mean(by_d[d]))
        mark = ""
        if defect_group(d) == "contextual":
            mark = "  <- ABOVE ceiling" if mean > struct_max else "  <- below ceiling"
        logger.info(f"    {d:24s} {defect_group(d):>11s} {len(by_d[d]):4d} {mean:9.4f}{mark}")
    ctx_pass = [d for d in by_d if defect_group(d) == "contextual"
                and float(np.mean(by_d[d])) > struct_max]
    n_ctx = sum(1 for d in by_d if defect_group(d) == "contextual")
    logger.info(f"  C4 defect-level              {len(ctx_pass)}/{n_ctx} contextual types clear the ceiling")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump({"config": vars(args), "rows": rows,
                       "precondition": {"inlier": real_in, "null": null_in},
                       "corr_distance_composition": corr}, fh, indent=2)
        logger.info(f"wrote {args.json}")

    if args.viz_dir:
        write_visualisations(_viz, rows, grid, num_patches, args.viz_dir,
                             args.viz_n, logger, radius=args.radius,
                             same_source=not args.cross_source)


if __name__ == "__main__":
    main()
