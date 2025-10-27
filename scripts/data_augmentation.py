import logging
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import albumentations as A
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageAugmenter:

    def __init__(
        self,
        augmentations_per_image: int = 3,  # 🔥 Reduced to 3
        seed: int = 42,
        save_original: bool = True,
        image_extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg"),
        augmentation_mode: str = "mild",  # 🔥 Added mode selection
    ):
        """
        Initialize the ImageAugmenter.

        Args:
            augmentations_per_image: Number of augmented versions per original image.
            seed: Random seed for reproducibility.
            save_original: Whether to save the original image with prefix 'orig_'.
            image_extensions: Tuple of valid image file extensions.
            augmentation_mode: 'mild', 'moderate', 'strong' - augmentation intensity
        """
        self.augmentations_per_image = augmentations_per_image
        self.seed = seed
        self.save_original = save_original
        self.image_extensions = image_extensions
        self.augmentation_mode = augmentation_mode

        self._set_seed()
        self.transform = self._get_transform_pipeline()

    def _get_transform_pipeline(self):

        if self.augmentation_mode == "mild":
            return A.Compose(
                [
                    A.OneOf(
                        [
                            A.HorizontalFlip(p=1.0),
                            A.Rotate(limit=8, p=1.0),
                        ],
                        p=0.7,
                    ),
                    # Slight shift, scale and rotation
                    A.ShiftScaleRotate(
                        shift_limit=0.05,
                        scale_limit=0.05,
                        rotate_limit=5,
                        p=0.5,
                        border_mode=0,
                    ),
                    # Gentle color adjustment
                    A.ColorJitter(
                        brightness=0.1,
                        contrast=0.1,  # 🔥 Reduced contrast variation
                        saturation=0.1,  # 🔥 Reduced saturation variation
                        hue=0.05,  # 🔥 Reduced hue variation
                        p=0.5,
                    ),
                ]
            )

        elif self.augmentation_mode == "moderate":
            # 🎯 Moderate mode - balanced augmentation
            return A.Compose(
                [
                    # Geometric transformations
                    A.OneOf(
                        [
                            A.HorizontalFlip(p=1.0),
                            A.Rotate(limit=12, p=1.0),
                            A.ShiftScaleRotate(
                                shift_limit=0.08,
                                scale_limit=0.08,
                                rotate_limit=8,
                                p=1.0,
                                border_mode=0,
                            ),
                        ],
                        p=0.8,
                    ),
                    # Color augmentation
                    A.OneOf(
                        [
                            A.ColorJitter(
                                brightness=0.15,
                                contrast=0.15,
                                saturation=0.15,
                                hue=0.08,
                                p=1.0,
                            ),
                            A.RandomBrightnessContrast(
                                brightness_limit=0.15, contrast_limit=0.15, p=1.0
                            ),
                        ],
                        p=0.6,
                    ),
                    # Slight noise (removed blur)
                    A.OneOf(
                        [
                            A.GaussNoise(var_limit=(5, 15), p=1.0),
                            A.CoarseDropout(
                                max_holes=2,
                                max_height=4,
                                max_width=4,
                                min_holes=1,
                                min_height=2,
                                min_width=2,
                                p=1.0,
                            ),
                        ],
                        p=0.3,
                    ),
                ]
            )

        elif self.augmentation_mode == "strong":  # strong mode
            # 🎯 Strong mode - your current settings (optimized)
            return A.Compose(
                [
                    A.OneOf(
                        [
                            A.HorizontalFlip(p=1.0),
                            A.Rotate(limit=15, p=1.0),
                            A.ShiftScaleRotate(
                                shift_limit=0.1,
                                scale_limit=0.1,
                                rotate_limit=10,
                                p=1.0,
                                border_mode=0,
                            ),
                        ],
                        p=0.8,
                    ),
                    A.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.6
                    ),
                    # 🔥 Removed blur - too damaging for 32x32 images
                    A.OneOf(
                        [
                            A.GaussNoise(var_limit=(10, 25), p=1.0),
                            A.RandomBrightnessContrast(p=1.0),
                        ],
                        p=0.4,
                    ),
                ]
            )

        elif self.augmentation_mode == "super_res":  # 🔥 Added super-resolution mode
            # 🎯 Super-resolution augmentation: 32x32 → 64x64 processing → keep 64x64 output
            return A.Compose(
                [
                    # 🔥 Key: Upscale to 64x64 first to increase pixel density
                    A.Resize(
                        height=64, width=64, interpolation=1, p=1.0
                    ),  # INTER_LINEAR
                    # Apply augmentation on high-resolution images
                    A.OneOf(
                        [
                            A.HorizontalFlip(p=1.0),
                            A.Rotate(limit=12, p=1.0),
                            A.ShiftScaleRotate(
                                shift_limit=0.08,
                                scale_limit=0.1,
                                rotate_limit=8,
                                p=1.0,
                                border_mode=0,
                            ),
                        ],
                        p=0.8,
                    ),
                    # Color augmentation works better on high-resolution images
                    A.ColorJitter(
                        brightness=0.15, contrast=0.15, saturation=0.15, hue=0.08, p=0.6
                    ),
                    # Detail enhancement (only effective on high-resolution)
                    A.OneOf(
                        [
                            A.GaussNoise(var_limit=(5, 15), p=1.0),
                            A.CLAHE(
                                clip_limit=2.0, tile_grid_size=(4, 4), p=1.0
                            ),  # 🔥 Contrast enhancement
                        ],
                        p=0.4,
                    ),
                    # 🔥 Keep 64x64 resolution - do not downscale back to 32x32!
                ]
            )

    def _set_seed(self):
        """Set random seeds for reproducibility."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def augment_image(self, image: Image.Image) -> Image.Image:
        """Apply augmentation transforms to a single image using Albumentations."""
        # Convert PIL to NumPy array (RGB)
        image_np = np.array(image)

        # Apply Albumentations transform
        augmented = self.transform(image=image_np)
        augmented_image_np = augmented["image"]

        # Convert back to PIL Image
        return Image.fromarray(augmented_image_np.astype(np.uint8))

    def process_directory(self, input_dir: str, output_dir: str) -> None:
        """Augment all images in input directory and save to output directory."""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        count = 0

        image_files = self._find_image_files(input_path)

        logger.info(f"🔄 Found {len(image_files)} images to augment.")
        logger.info(f"🎯 Augmentation mode: {self.augmentation_mode}")
        logger.info(f"📦 Augmentations per image: {self.augmentations_per_image}")

        for img_path in image_files:
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception as e:
                logger.warning(f"Failed to load image {img_path}: {e}")
                continue

            # Determine output subdirectory
            rel_dir = img_path.parent.relative_to(input_path)
            target_dir = output_path / rel_dir
            if not target_dir.exists():
                target_dir.mkdir(parents=True, exist_ok=True)

            # Save original if requested
            if self.save_original:
                orig_name = f"orig_{img_path.name}"
                image.save(target_dir / orig_name)

            # Generate and save augmented versions
            for i in range(self.augmentations_per_image):
                augmented = self.augment_image(image.copy())
                aug_name = f"aug_{i}_{img_path.name}"
                augmented.save(target_dir / aug_name)
                count += 1

        logger.info(
            f"✅ Augmentation of {count} images completed. Output saved to: {output_dir}"
        )

    def _find_image_files(self, root: Path) -> List[Path]:
        """Recursively find all image files in directory."""
        files = []
        for ext in self.image_extensions:
            files.extend(root.rglob(f"*{ext}"))
        return files


# 🔥 Added convenience functions
def augment_dataset_mild(
    input_dir: str,
    output_dir: str,
    augmentations_per_image: int = 2,  # 🔥 Default 2 for mild mode
    seed: int = 42,
) -> None:
    """Mild augmentation - suitable for severe overfitting cases"""
    augmenter = ImageAugmenter(
        augmentations_per_image=augmentations_per_image,
        seed=seed,
        save_original=True,
        augmentation_mode="mild",
    )
    augmenter.process_directory(input_dir, output_dir)


def augment_dataset_moderate(
    input_dir: str,
    output_dir: str,
    augmentations_per_image: int = 3,
    seed: int = 42,
) -> None:
    """Moderate augmentation - balanced choice"""
    augmenter = ImageAugmenter(
        augmentations_per_image=augmentations_per_image,
        seed=seed,
        save_original=True,
        augmentation_mode="moderate",
    )
    augmenter.process_directory(input_dir, output_dir)


# 🔥 Maintain backward compatibility
def augment_dataset(
    input_dir: str,
    output_dir: str,
    augmentations_per_image: int = 3,  # 🔥 Default reduced to 3
    seed: int = 42,
    mode: str = "moderate",  # 🔥 Added mode parameter
) -> None:
    """
    Backward-compatible wrapper with mode selection.

    Args:
        mode: 'mild', 'moderate', 'strong' - augmentation intensity
    """
    augmenter = ImageAugmenter(
        augmentations_per_image=augmentations_per_image,
        seed=seed,
        save_original=True,
        augmentation_mode=mode,
    )
    augmenter.process_directory(input_dir, output_dir)
