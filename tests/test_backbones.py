"""Backbone abstraction: the BLIP-2 path must not move, and DINOv2 must be
configured from what the model actually emits rather than from assumptions.

The failure this guards against is not a crash. It is a misconfigured run that
produces plausible numbers -- a four-hour sweep already measured a frozen
pathway because a config field was left on the wrong value and nothing checked.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from data.transforms import get_eval_transforms, get_train_transforms
from models.backbones import NORMALIZATION_STATS, BACKBONES, get_backbone_spec
from models.vit import FrozenVisionEncoder
from tests.stub_blip2 import make_stub_blip2, make_stub_spade
from utils.heatmap import patches_to_heatmap


# ── the BLIP-2 path must be unchanged ────────────────────────────────────
def test_blip2_is_the_default_spec():
    encoder = FrozenVisionEncoder(
        make_stub_blip2(image_size=224).vision_model, image_size=224, feature_layers=(2, 4)
    )
    assert encoder.spec.name == "blip2"
    assert encoder.spec.normalization == "clip"


def test_refactored_encoder_reproduces_the_original_forward():
    """The regression that matters: attribute lookups instead of hardcoded names
    must not change a single value."""
    torch.manual_seed(0)
    blip2 = make_stub_blip2(seed=3, image_size=224)
    encoder = FrozenVisionEncoder(blip2.vision_model, image_size=224, feature_layers=(2, 4))

    images = torch.randn(2, 3, 224, 224)
    out = encoder(images, return_layers=True)

    # recompute by hand, the way the pre-refactor code did
    hidden = blip2.vision_model.embeddings(images, interpolate_pos_encoding=False)
    taps = {}
    for i, block in enumerate(blip2.vision_model.encoder.layers):
        hidden = block(hidden)
        if i in (2, 4):
            taps[i] = hidden
    expected_final = blip2.vision_model.post_layernorm(hidden)

    assert torch.equal(out["final"], expected_final)
    assert torch.equal(out["layers"][0], taps[2])
    assert torch.equal(out["layers"][1], taps[4])


def test_spade_still_builds_and_scores_on_the_stub():
    model = make_stub_spade(image_size=224)
    built = model.build_descriptors(torch.randn(2, 3, 224, 224))
    assert built["descriptors"].shape == (2, model.num_patches, model.descriptor_dim)


# ── prefix tokens are derived, not assumed ───────────────────────────────
class _PrefixEmbeddings(nn.Module):
    """Emits `n_prefix` non-patch tokens, like CLS plus registers."""

    def __init__(self, dim, grid, n_prefix):
        super().__init__()
        self.dim, self.grid, self.n_prefix = dim, grid, n_prefix

    def forward(self, pixel_values, **kw):
        b = pixel_values.shape[0]
        return torch.zeros(b, self.n_prefix + self.grid ** 2, self.dim)


class _PrefixModel(nn.Module):
    def __init__(self, dim=16, grid=8, n_prefix=1, patch=14, layers=4):
        super().__init__()
        self.embeddings = _PrefixEmbeddings(dim, grid, n_prefix)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.layernorm = nn.LayerNorm(dim)

        class _Cfg:
            hidden_size, patch_size, image_size = dim, patch, 224
        self.config = _Cfg()


def _dino_encoder(n_prefix, grid=8, patch=14):
    return FrozenVisionEncoder(
        _PrefixModel(grid=grid, n_prefix=n_prefix, patch=patch),
        image_size=grid * patch, feature_layers=(1, 3), spec="dinov2",
    )


def test_plain_dinov2_prefix_is_one():
    assert _dino_encoder(n_prefix=1).n_prefix_tokens == 1


def test_with_registers_prefix_is_five():
    """CLS + 4 registers. A hardcoded `[:, 1:, :]` would keep four register
    tokens as if they were patches and shift every patch by four grid cells."""
    assert _dino_encoder(n_prefix=5).n_prefix_tokens == 5


def test_strip_prefix_uses_the_derived_count():
    encoder = _dino_encoder(n_prefix=5)
    hidden = torch.randn(2, 5 + 64, 16)
    stripped = encoder.strip_prefix(hidden)
    assert stripped.shape == (2, 64, 16)
    assert torch.equal(stripped, hidden[:, 5:, :])


def test_an_impossible_token_count_aborts():
    """Requirement: never silently assume the grid."""
    with pytest.raises(ValueError, match="tokens"):
        FrozenVisionEncoder(
            _PrefixModel(grid=8, n_prefix=40), image_size=8 * 14,
            feature_layers=(1,), spec="dinov2",
        )


def test_grid_matches_what_the_model_emits():
    encoder = _dino_encoder(n_prefix=1, grid=8, patch=14)
    assert encoder.grid_size == 8
    assert encoder.num_patches == 64
    tokens = encoder.spec.embed(encoder.vision_model, torch.zeros(1, 3, 112, 112), False)
    assert tokens.shape[1] == encoder.n_prefix_tokens + encoder.num_patches


# ── the spec drives the right attributes ─────────────────────────────────
def test_specs_name_the_attributes_each_family_really_uses():
    assert BACKBONES["blip2"].blocks_attr == "encoder.layers"
    assert BACKBONES["dinov2"].blocks_attr == "encoder.layer"
    assert BACKBONES["blip2"].final_norm_attr == "post_layernorm"
    assert BACKBONES["dinov2"].final_norm_attr == "layernorm"
    assert BACKBONES["blip2"].embed_takes_interpolate_flag
    assert not BACKBONES["dinov2"].embed_takes_interpolate_flag


def test_unknown_backbone_is_rejected():
    with pytest.raises(ValueError, match="unknown backbone"):
        get_backbone_spec("resnet50")


def test_layer_out_of_range_is_rejected():
    with pytest.raises(ValueError, match="out of range"):
        _dino_encoder(n_prefix=1).__class__(
            _PrefixModel(layers=4), image_size=112, feature_layers=(9,), spec="dinov2"
        )


# ── preprocessing is backbone-correct ────────────────────────────────────
def test_each_backbone_gets_the_statistics_it_was_trained_with():
    """Feeding DINOv2 CLIP statistics would degrade its features and rig the
    comparison against it."""
    clip_mean = get_eval_transforms(448, "clip").transforms[-1].mean
    imagenet_mean = get_eval_transforms(448, "imagenet").transforms[-1].mean
    assert clip_mean == NORMALIZATION_STATS["clip"][0]
    assert imagenet_mean == NORMALIZATION_STATS["imagenet"][0]
    assert clip_mean != imagenet_mean


def test_default_normalization_is_unchanged_for_existing_callers():
    assert get_eval_transforms(448).transforms[-1].mean == NORMALIZATION_STATS["clip"][0]
    assert get_train_transforms(448).transforms[-1].mean == NORMALIZATION_STATS["clip"][0]


def test_unknown_normalization_is_rejected():
    with pytest.raises(ValueError, match="unknown normalization"):
        get_eval_transforms(448, "imagenet21k")


# ── grid ordering holds for the DINOv2 path too ──────────────────────────
def test_token_index_maps_row_major_on_the_dinov2_path():
    """Same assertion as the BLIP-2 path: token i -> (row, col) -> heatmap cell.
    A transposed grid would barely move image AUROC while ruining localisation."""
    from models.neighborhood import NeighborhoodAggregator

    grid, patch = 8, 4
    n = grid * grid
    aggregator = NeighborhoodAggregator(grid_size=grid, kernel_size=3)

    for index in (0, 1, grid, grid + 3, n - 1):
        row, col = divmod(index, grid)
        one_hot = torch.zeros(n)
        one_hot[index] = 1.0

        hmap = np.asarray(
            patches_to_heatmap(one_hot, image_size=grid * patch, patch_size=patch, normalize=False)
        )
        hot = np.argwhere(hmap > 0.5)
        assert {int(r) // patch for r, _ in hot} == {row}
        assert {int(c) // patch for _, c in hot} == {col}

        pooled = aggregator(one_hot.view(1, n, 1)).view(grid, grid)
        touched = {(int(r), int(c)) for r, c in np.argwhere(pooled.numpy() > 0)}
        expected = {
            (r, c)
            for r in range(max(0, row - 1), min(grid, row + 2))
            for c in range(max(0, col - 1), min(grid, col + 2))
        }
        assert touched == expected


def test_a_resolution_that_does_not_tile_the_grid_aborts():
    """450px with patch 14 still yields a CONSISTENT 1 + 32*32 tokens, because
    the patch convolution discards the trailing 2 pixels. The probe cannot see
    that, so divisibility is checked explicitly."""
    with pytest.raises(ValueError, match="not divisible"):
        FrozenVisionEncoder(
            _PrefixModel(grid=32, n_prefix=1, patch=14), image_size=450,
            feature_layers=(1,), spec="dinov2",
        )


def test_a_resolution_that_does_tile_is_accepted():
    encoder = FrozenVisionEncoder(
        _PrefixModel(grid=32, n_prefix=1, patch=14), image_size=448,
        feature_layers=(1,), spec="dinov2",
    )
    assert encoder.grid_size == 32 and encoder.num_patches == 1024
