"""Backbone adapters: what differs between BLIP-2's ViT-G and DINOv2.

WHY THIS EXISTS
---------------
The open question after the screw runs is whether the remaining gap is our
pipeline or our features. Raw BLIP-2 ViT-G tokens score 0.8545 image AUROC with
a coreset/kNN detector and have an effective rank of 14.6 out of 2816 -- the
patch tokens are near-degenerate before any of our code touches them.

BLIP-2's vision tower is trained with an image-text contrastive objective, which
supervises the POOLED representation; patch tokens are instrumental. DINOv2
carries an iBOT masked-patch objective that supervises patch tokens directly.
Swapping one for the other, with everything downstream held fixed, isolates that
difference.

WHAT ACTUALLY DIFFERS
---------------------
Verified against the installed transformers, not assumed:

                        BLIP-2 vision_model     Dinov2Model
    encoder blocks      encoder.layers          encoder.layer
    final norm          post_layernorm          layernorm
    embeddings(x)       needs interpolate flag  interpolates automatically
    block(h) returns    Tensor                  Tensor
    prefix tokens       1 (CLS)                 1 (CLS), or 5 with registers
    normalization       CLIP stats              ImageNet stats

Three attribute names, one call signature, and the preprocessing statistics.
Everything downstream of the encoder -- neighbourhood pooling, the coreset, kNN,
heatmaps, metrics -- is already dimension- and backbone-agnostic.

THE PREPROCESSING POINT IS NOT COSMETIC. Feeding DINOv2 CLIP-normalised input
would degrade its features and hand it a rigged loss. Each backbone gets the
statistics it was trained with; that is what makes the comparison fair rather
than what makes it confounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

# Preprocessing statistics, keyed by the name a backbone declares.
NORMALIZATION_STATS: dict[str, tuple[list[float], list[float]]] = {
    "clip": (
        [0.48145466, 0.4578275, 0.40821073],
        [0.26862954, 0.26130258, 0.27577711],
    ),
    "imagenet": (
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
}


@dataclass(frozen=True)
class BackboneSpec:
    """How to drive one family of vision transformer."""

    name: str
    default_model: str
    normalization: str
    blocks_attr: str
    final_norm_attr: str
    embed_takes_interpolate_flag: bool

    def blocks(self, vision_model: nn.Module) -> nn.ModuleList:
        module = vision_model
        for part in self.blocks_attr.split("."):
            module = getattr(module, part)
        return module

    def final_norm(self, vision_model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
        return getattr(vision_model, self.final_norm_attr)

    def embed(
        self, vision_model: nn.Module, pixel_values: torch.Tensor, interpolate: bool
    ) -> torch.Tensor:
        if self.embed_takes_interpolate_flag:
            return vision_model.embeddings(
                pixel_values, interpolate_pos_encoding=interpolate
            )
        # DINOv2's embeddings interpolate from the input size on their own; there
        # is no flag to pass and passing one raises.
        return vision_model.embeddings(pixel_values)


BACKBONES: dict[str, BackboneSpec] = {
    "blip2": BackboneSpec(
        name="blip2",
        default_model="Salesforce/blip2-opt-2.7b",
        normalization="clip",
        blocks_attr="encoder.layers",
        final_norm_attr="post_layernorm",
        embed_takes_interpolate_flag=True,
    ),
    "dinov2": BackboneSpec(
        name="dinov2",
        default_model="facebook/dinov2-base",
        normalization="imagenet",
        blocks_attr="encoder.layer",
        final_norm_attr="layernorm",
        embed_takes_interpolate_flag=False,
    ),
}


def get_backbone_spec(name: str) -> BackboneSpec:
    if name not in BACKBONES:
        raise ValueError(
            f"unknown backbone {name!r}; available: {sorted(BACKBONES)}"
        )
    return BACKBONES[name]


def load_vision_model(
    backbone: str,
    model_name: str | None = None,
    torch_dtype=torch.float16,
    token: str | None = None,
) -> tuple[nn.Module, BackboneSpec]:
    """Load only the vision tower, and say which spec drives it.

    BLIP-2 has no vision-only repository, so the full checkpoint is downloaded
    and everything but the vision tower is discarded -- roughly two thirds of a
    15 GB download. DINOv2 ships the encoder alone.
    """
    spec = get_backbone_spec(backbone)
    name = model_name or spec.default_model

    if backbone == "blip2":
        from transformers import Blip2Model

        blip2 = Blip2Model.from_pretrained(name, token=token, torch_dtype=torch_dtype)
        vision_model = blip2.vision_model
        del blip2
    elif backbone == "dinov2":
        from transformers import AutoModel

        vision_model = AutoModel.from_pretrained(name, token=token, torch_dtype=torch_dtype)
    else:  # pragma: no cover - get_backbone_spec already rejects unknown names
        raise ValueError(backbone)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vision_model, spec
