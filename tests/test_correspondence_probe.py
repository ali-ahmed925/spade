"""The streamed retrieval must agree exactly with brute force.

`retrieve` walks the bank in slices and keeps a running top-k, reconstructing
global indices by adding each slice's offset. If that offset is wrong the
distances stay perfectly plausible while every provenance lookup points at the
wrong patch -- the displacement field would be noise and the probe would report
a confident, meaningless answer. So the invariant is checked directly against a
single-shot cdist over the whole bank.
"""

import torch

from scripts.correspondence_probe import displacement, retrieve


def _brute(queries, bank, grid, num_patches, min_sep, k_alt):
    dist = torch.cdist(queries, bank)
    vals, idx = torch.topk(dist, k=k_alt, dim=1, largest=False)
    src = idx % num_patches
    rows, cols = src // grid, src % grid
    far = torch.maximum((rows - rows[:, :1]).abs(), (cols - cols[:, :1]).abs()) > min_sep
    has_far = far.any(dim=1)
    first = torch.argmax(far.int(), dim=1)
    d_alt = torch.where(has_far, vals.gather(1, first[:, None])[:, 0], vals[:, 0])
    return vals[:, 0], d_alt, idx[:, 0]


def test_streamed_retrieval_matches_brute_force():
    torch.manual_seed(0)
    grid, num_patches, dim = 8, 64, 16
    bank = torch.randn(num_patches * 7, dim)      # 7 "images"
    queries = torch.randn(num_patches, dim)

    # a bank_chunk that does NOT divide the bank, so offsets must be handled
    # per slice rather than by luck
    got = retrieve(queries, bank, grid, num_patches, min_sep=2, k_alt=8,
                   chunk_size=13, bank_chunk=50)
    want = _brute(queries, bank, grid, num_patches, min_sep=2, k_alt=8)

    assert torch.allclose(got[0], want[0], atol=1e-5)
    assert torch.allclose(got[1], want[1], atol=1e-5)
    assert torch.equal(got[2], want[2]), "provenance indices diverged from brute force"


def test_query_in_bank_retrieves_itself():
    """A patch copied from the bank must retrieve its own row, so provenance
    round-trips: displacement is exactly zero for an identity match."""
    grid, num_patches, dim = 4, 16, 8
    torch.manual_seed(1)
    bank = torch.randn(num_patches * 3, dim)
    # take image 1's patches verbatim as the query
    queries = bank[num_patches : 2 * num_patches].clone()

    _, _, idx = retrieve(queries, bank, grid, num_patches, min_sep=1, k_alt=4,
                         chunk_size=5, bank_chunk=7)
    assert torch.equal(idx, torch.arange(num_patches, 2 * num_patches))

    dr, dc = displacement(idx, num_patches, grid, torch.device("cpu"))
    assert torch.all(dr == 0) and torch.all(dc == 0)
