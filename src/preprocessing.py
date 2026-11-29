"""Image resizing, normalization, and augmentation utilities for MobileNetV2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

IMG_SIZE: Tuple[int, int] = (224, 224)
SEED: int = 42
EXPECTED_CLASSES: Tuple[str, ...] = (
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
)


def load_and_preprocess_image(
    image_source,
    target_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Load an image (path or file-like), resize to 224x224, and scale to [-1, 1].

    Matches MobileNetV2's `preprocess_input` scaling without requiring TensorFlow
    at inference-preprocessing time.
    """
    with Image.open(image_source) as img:
        rgb_img = img.convert("RGB")
        resized = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)

    normalized = (arr / 127.5) - 1.0
    return np.expand_dims(normalized, axis=0)


def augment_pil_image(
    image: Image.Image,
    seed: int | None = None,
) -> Image.Image:
    """Apply lightweight leaf-safe augmentation (flip, rotation, brightness) in PIL."""
    rng = np.random.default_rng(seed)
    aug = image.convert("RGB")

    if rng.random() < 0.5:
        aug = ImageOps.mirror(aug)

    angle = float(rng.uniform(-20.0, 20.0))
    aug = aug.rotate(angle, resample=Image.Resampling.BILINEAR)

    brightness_factor = float(rng.uniform(0.85, 1.15))
    aug = ImageEnhance.Brightness(aug).enhance(brightness_factor)
    return aug


def build_tf_augmentation_layer(seed: int = SEED):
    """Return a Keras Sequential augmentation block (flip, rotation, zoom)."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.15, seed=seed),
            tf.keras.layers.RandomZoom(0.15, seed=seed),
        ],
        name="leaf_data_augmentation",
    )


def load_split_datasets(
    split_dir: Path = Path("dataset/split"),
    img_size: Tuple[int, int] = IMG_SIZE,
    batch_size: int = 32,
    seed: int = SEED,
    apply_preprocessing: bool = False,
) -> tuple[Any, Any, Any, list[str]]:
    """Load train, val, and test tf.data.Datasets with identical class-index mapping.

    - Uses 224x224 RGB images and a reproducible random seed.
    - Derives `class_names` from `train/` and passes it explicitly to `val/` and `test/`.
    - When `apply_preprocessing=True`, applies augmentation ONLY to `train_ds` and
      scales all three splits with `mobilenet_v2.preprocess_input` ([-1, 1]).
      Keep `apply_preprocessing=False` when passing batches into
      `src.model.build_mobilenetv2_model`, which includes those layers internally.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)

    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    test_dir = split_dir / "test"

    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    if not class_names:
        raise ValueError(f"No class subdirectories found in {train_dir}")

    common_kwargs = {
        "class_names": class_names,
        "label_mode": "int",
        "color_mode": "rgb",
        "image_size": img_size,
        "batch_size": batch_size,
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, shuffle=True, seed=seed, **common_kwargs
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, shuffle=False, **common_kwargs
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common_kwargs
    )

    if apply_preprocessing:
        aug_layer = build_tf_augmentation_layer(seed=seed)
        preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input

        train_ds = train_ds.map(
            lambda x, y: (preprocess_fn(aug_layer(x, training=True)), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        val_ds = val_ds.map(
            lambda x, y: (preprocess_fn(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        test_ds = test_ds.map(
            lambda x, y: (preprocess_fn(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)
    return train_ds, val_ds, test_ds, class_names


def verify_split_preprocessing_non_tf(
    split_dir: Path = Path("dataset/split"),
    img_size: Tuple[int, int] = IMG_SIZE,
    batch_size: int = 32,
    seed: int = SEED,
) -> dict[str, Any]:
    """Verify split counts, class mapping, RGB resizing, and [-1, 1] scaling without TF."""
    from src.dataset_utils import is_image_file

    splits = ("train", "val", "test")
    split_classes: dict[str, list[str]] = {}
    split_counts: dict[str, dict[str, int]] = {}
    sample_paths: list[tuple[Path, int]] = []

    for sp in splits:
        sp_dir = split_dir / sp
        if not sp_dir.exists():
            raise FileNotFoundError(f"Missing split directory: {sp_dir}")
        cls_dirs = sorted([d for d in sp_dir.iterdir() if d.is_dir()])
        split_classes[sp] = [d.name for d in cls_dirs]
        split_counts[sp] = {}
        for idx, cls_dir in enumerate(cls_dirs):
            files = sorted([p for p in cls_dir.rglob("*") if is_image_file(p)])
            split_counts[sp][cls_dir.name] = len(files)
            if sp == "train" and files:
                sample_paths.append((files[0], idx))

    if not (split_classes["train"] == split_classes["val"] == split_classes["test"]):
        raise ValueError(f"Class mismatch across splits: {split_classes}")

    class_to_idx = {name: idx for idx, name in enumerate(split_classes["train"])}

    # Build a synthetic batch via PIL + NumPy matching (batch_size, 224, 224, 3)
    rng = np.random.default_rng(seed)
    all_train = [
        (p, class_to_idx[cls_dir.name])
        for cls_dir in sorted((split_dir / "train").iterdir())
        if cls_dir.is_dir()
        for p in sorted(cls_dir.rglob("*"))
        if is_image_file(p)
    ]
    chosen_indices = rng.choice(len(all_train), size=min(batch_size, len(all_train)), replace=False)
    batch_imgs = []
    batch_labels = []
    for i in chosen_indices:
        path, label = all_train[int(i)]
        batch_imgs.append(load_and_preprocess_image(path, target_size=img_size)[0])
        batch_labels.append(label)

    batch_x = np.stack(batch_imgs, axis=0)
    batch_y = np.asarray(batch_labels, dtype=np.int64)

    return {
        "class_names": split_classes["train"],
        "class_to_index": class_to_idx,
        "split_counts": split_counts,
        "split_totals": {sp: sum(c.values()) for sp, c in split_counts.items()},
        "grand_total": sum(sum(c.values()) for c in split_counts.values()),
        "sample_batch_shape": tuple(batch_x.shape),
        "sample_labels_shape": tuple(batch_y.shape),
        "sample_pixel_min": float(batch_x.min()),
        "sample_pixel_max": float(batch_x.max()),
        "sample_dtype": str(batch_x.dtype),
    }


def verify_tf_data_pipeline(
    split_dir: Path = Path("dataset/split"),
    img_size: Tuple[int, int] = IMG_SIZE,
    batch_size: int = 32,
    seed: int = SEED,
) -> dict[str, Any]:
    """Verify TensorFlow image_dataset_from_directory, augmentation, and MobileNetV2 scaling."""
    train_ds, val_ds, test_ds, class_names = load_split_datasets(
        split_dir=split_dir,
        img_size=img_size,
        batch_size=batch_size,
        seed=seed,
        apply_preprocessing=True,
    )
    train_x, train_y = next(iter(train_ds))
    val_x, val_y = next(iter(val_ds))
    test_x, test_y = next(iter(test_ds))

    return {
        "class_names": class_names,
        "train_batch_shape": tuple(train_x.shape),
        "train_labels_shape": tuple(train_y.shape),
        "train_min_max": (float(train_x.numpy().min()), float(train_x.numpy().max())),
        "val_batch_shape": tuple(val_x.shape),
        "val_min_max": (float(val_x.numpy().min()), float(val_x.numpy().max())),
        "test_batch_shape": tuple(test_x.shape),
        "test_min_max": (float(test_x.numpy().min()), float(test_x.numpy().max())),
    }
