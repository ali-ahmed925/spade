"""v2 relational consistency: does the statistic do what the hypothesis claims?

e_ij = ||delta_j - delta_i|| is the discrete GRADIENT of the displacement field.
The claim that follows is specific and testable without any real data:

  * identity or globally translated correspondences  -> zero everywhere
  * a displaced block                                -> nonzero ONLY on its boundary
  * random correspondences                           -> large everywhere

The third case is the null the real experiment uses; the second is the whole
reason v2 exists, because v1's global-consensus statistic provably missed a
component displaced by <= tol. If the boundary-only behaviour did not hold, the
score would be measuring area rather than relational breakage and would dilute
exactly as v1 did.
"""

import torch

from scripts.correspondence_probe import (
    neighbor_pairs,
    relational_patch_map,
    relational_residuals,
    relational_stats,
)

GRID = 8
N = GRID * GRID


def _src(q_row, q_col, image_ids=None):
    """Build a src_index encoding the mapping p -> q, row-major, as the bank does."""
    q = (q_row.long() * GRID + q_col.long()).reshape(-1)
    ids = torch.zeros_like(q) if image_ids is None else image_ids.reshape(-1).long()
    return ids * N + q


def _positions():
    t = torch.arange(N)
    return (t // GRID).float(), (t % GRID).float()


def _all_gated():
    return torch.ones(N, dtype=torch.bool)


# ── pair construction ───────────────────────────────────────────────────────

def test_neighbor_pairs_counts_each_edge_once():
    pi, pj = neighbor_pairs(GRID, radius=1)
    edges = {tuple(sorted((a, b))) for a, b in zip(pi.tolist(), pj.tolist())}
    assert len(edges) == pi.numel(), "an edge was emitted twice"
    # 8-neighbourhood on an n x n grid: 2n(n-1) axis + 2(n-1)^2 diagonal
    assert pi.numel() == 2 * GRID * (GRID - 1) + 2 * (GRID - 1) ** 2


def test_neighbor_pairs_are_within_radius_and_boundary_aware():
    for radius in (1, 2):
        pi, pj = neighbor_pairs(GRID, radius=radius)
        dr = (pi // GRID - pj // GRID).abs()
        dc = (pi % GRID - pj % GRID).abs()
        assert int(torch.maximum(dr, dc).max()) <= radius
        assert int(torch.maximum(dr, dc).min()) >= 1
        # a corner patch must have fewer incident edges than a central one
        deg = torch.bincount(torch.cat([pi, pj]), minlength=N)
        assert deg[0] < deg[N // 2 + GRID // 2]


# ── the geometry claims ─────────────────────────────────────────────────────

def test_identity_mapping_gives_zero_residual():
    pr, pc = _positions()
    e, valid, _, _ = relational_residuals(
        _src(pr, pc), _all_gated(), GRID, N, *neighbor_pairs(GRID, 1)
    )
    assert valid.all()
    assert float(e.max()) == 0.0


def test_global_translation_gives_zero_residual():
    """The invariance the statistic is built on: a constant shift cancels.

    Clamping at the grid border is an artifact of the fixture, not of the
    statistic, so the assertion is restricted to edges whose BOTH endpoints
    were translated without clamping -- there the cancellation must be exact.
    """
    pr, pc = _positions()
    shift_r, shift_c = 1.0, 1.0
    unclamped = (pr + shift_r <= GRID - 1) & (pc + shift_c <= GRID - 1)
    q_r, q_c = (pr + shift_r).clamp(0, GRID - 1), (pc + shift_c).clamp(0, GRID - 1)
    pi, pj = neighbor_pairs(GRID, 1)
    e, valid, _g, _s = relational_residuals(
        _src(q_r, q_c), _all_gated(), GRID, N, pi, pj
    )
    interior = unclamped[pi] & unclamped[pj]
    assert interior.sum() > 0
    assert float(e[interior].max()) == 0.0


def test_displaced_block_fires_on_its_boundary_only():
    """The case v1 provably missed, and the reason v2 is a gradient."""
    pr, pc = _positions()
    q_r, q_c = pr.clone(), pc.clone()
    block = (pr >= 3) & (pr <= 5) & (pc >= 3) & (pc <= 5)
    q_r[block] = q_r[block] - 3            # the block's material lives 3 rows up
    pi, pj = neighbor_pairs(GRID, 1)
    e, valid, _, _ = relational_residuals(_src(q_r, q_c), _all_gated(), GRID, N, pi, pj)

    crosses = block[pi] ^ block[pj]        # exactly one endpoint inside
    assert float(e[crosses].min()) == 3.0, "boundary edges must register the step"
    assert float(e[~crosses].max()) == 0.0, "interior and exterior must stay flat"
    # area-insensitivity: the response scales with perimeter, not with block size
    assert int((e > 0).sum()) == int(crosses.sum())


def test_random_mapping_is_the_null_and_collapses_coherence():
    pr, pc = _positions()
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(N, generator=g)
    pi, pj = neighbor_pairs(GRID, 1)
    e, valid, gated, same = relational_residuals(
        _src((perm // GRID).float(), (perm % GRID).float()), _all_gated(), GRID, N, pi, pj
    )
    identity, _, gi, si = relational_residuals(
        _src(pr, pc), _all_gated(), GRID, N, pi, pj
    )
    null = relational_stats(e, valid, gated, same)
    real = relational_stats(identity, valid, gi, si)
    assert null["relational_p95"] > 3 * max(real["relational_p95"], 1e-6)


# ── the source-image rule ───────────────────────────────────────────────────

def test_same_source_rule_excludes_cross_image_pairs():
    """Coordinates from two different normal images are not one configuration."""
    pr, pc = _positions()
    ids = (pc >= GRID // 2).long()          # left half image 0, right half image 1
    src = _src(pr, pc, image_ids=ids)
    pi, pj = neighbor_pairs(GRID, 1)

    e, strict, gated, same = relational_residuals(
        src, _all_gated(), GRID, N, pi, pj, same_source=True
    )
    _e2, loose, _g2, _s2 = relational_residuals(
        src, _all_gated(), GRID, N, pi, pj, same_source=False
    )
    spans = ids[pi] != ids[pj]
    assert spans.any(), "the fixture must actually contain cross-image pairs"
    assert not strict[spans].any(), "cross-image pairs leaked past the rule"
    assert loose[spans].all(), "cross-source mode must keep them"
    stats = relational_stats(e, strict, gated, same)
    assert stats["same_source_pair_frac"] < 1.0
    assert stats["n_valid_pairs"] == int(strict.sum())


def test_gate_removes_edges_at_both_endpoints():
    pr, pc = _positions()
    gate = _all_gated()
    gate[N // 2] = False
    pi, pj = neighbor_pairs(GRID, 1)
    _, valid, _, _ = relational_residuals(_src(pr, pc), gate, GRID, N, pi, pj)
    touching = (pi == N // 2) | (pj == N // 2)
    assert not valid[touching].any()


def test_patch_map_localises_the_boundary():
    pr, pc = _positions()
    q_r = pr.clone()
    block = (pr >= 3) & (pr <= 5) & (pc >= 3) & (pc <= 5)
    q_r[block] = q_r[block] - 3
    pi, pj = neighbor_pairs(GRID, 1)
    e, valid, _, _ = relational_residuals(_src(q_r, pc), _all_gated(), GRID, N, pi, pj)
    pmap = relational_patch_map(e, valid, pi, pj, N)
    # the block's own centre is interior to the displaced region: flat there
    assert float(pmap[4 * GRID + 4]) == 0.0
    # a patch on the block's edge must light up
    assert float(pmap[3 * GRID + 3]) > 0.0
