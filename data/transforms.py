"""Image transforms for training and evaluation.

For anomaly detection, we use minimal augmentation to preserve the normal manifold.
Aggressive augmentation (flips, color jitter) can make normal samples look anomalous
or hide real defects, which hurts anomaly detection performance.
"""

from torchvision import transforms

from models.backbones import NORMALIZATION_STATS


def _normalize(normalization: str) -> transforms.Normalize:
    """Preprocessing statistics for the backbone that will consume the image.

    NOT interchangeable. BLIP-2's tower was trained on CLIP statistics and
    DINOv2's on ImageNet statistics; feeding either the other's would degrade
    its features and make a backbone comparison meaningless. Each model gets
    what it was trained with -- that is what makes the comparison fair, not what
    makes it confounded.
    """
    if normalization not in NORMALIZATION_STATS:
        raise ValueError(
            f"unknown normalization {normalization!r}; "
            f"available: {sorted(NORMALIZATION_STATS)}"
        )
    mean, std = NORMALIZATION_STATS[normalization]
    return transforms.Normalize(mean=mean, std=std)


def get_train_transforms(
    image_size: int = 224,
    use_flip: bool = False,
    use_color_jitter: bool = False,
    normalization: str = "clip",
) -> transforms.Compose:
    """Training-time transforms (minimal augmentation for anomaly detection).
    
    Args:
        image_size: Target image size (ViT requirement).
        use_flip: Whether to use random horizontal flip (default: False).
                  ⚠️ Can be problematic for oriented objects (screws, bottles).
        use_color_jitter: Whether to use color jitter (default: False).
                          ⚠️ Can hide real anomalies or make normal samples look anomalous.
    
    Returns:
        Compose transform pipeline.
    """
    transform_list = [
        transforms.Resize((image_size, image_size)),  # Required: ViT needs fixed size
        transforms.ToTensor(),
        _normalize(normalization),
    ]
    
    # Optional augmentations (insert before ToTensor)
    if use_flip:
        transform_list.insert(1, transforms.RandomHorizontalFlip(p=0.5))
    if use_color_jitter:
        transform_list.insert(1, transforms.ColorJitter(brightness=0.05, contrast=0.05))
    
    return transforms.Compose(transform_list)


def get_eval_transforms(
    image_size: int = 224, normalization: str = "clip"
) -> transforms.Compose:
    """Evaluation-time transforms (deterministic).

    `normalization` defaults to "clip" so every existing call site keeps the
    exact preprocessing it had.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        _normalize(normalization),
    ])



