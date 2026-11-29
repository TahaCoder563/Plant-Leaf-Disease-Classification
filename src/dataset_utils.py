"""Dataset inspection and train/val/test organization utilities."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_file(path: Path) -> bool:
    """Return True if path has a supported image file extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def inspect_dataset(dataset_dir: Path) -> dict[str, Any]:
    """Inspect class folders and image properties inside dataset_dir.

    Supports either:
    - Flat class folders: dataset_dir/<class_name>/*.jpg
    - Split folders: dataset_dir/{train,val,test}/<class_name>/*.jpg
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    subdirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])
    split_names = {"train", "val", "test"}
    has_splits = any(d.name.lower() in split_names for d in subdirs)

    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "layout": "split" if has_splits else "flat",
        "splits": {},
        "corrupted_files": [],
        "image_modes": Counter(),
        "image_sizes": Counter(),
    }

    if has_splits:
        for split_dir in subdirs:
            if split_dir.name.lower() not in split_names:
                continue
            summary["splits"][split_dir.name] = _scan_class_folders(
                split_dir, summary
            )
    else:
        summary["splits"]["all"] = _scan_class_folders(dataset_dir, summary)

    summary["image_modes"] = dict(summary["image_modes"])
    summary["image_sizes"] = {
        f"{w}x{h}": count for (w, h), count in summary["image_sizes"].most_common(10)
    }
    return summary


def _scan_class_folders(parent_dir: Path, summary: dict[str, Any]) -> dict[str, int]:
    """Scan class subdirectories under parent_dir and validate images with Pillow."""
    class_counts: dict[str, int] = {}
    class_dirs = sorted([d for d in parent_dir.iterdir() if d.is_dir()])

    for class_dir in class_dirs:
        valid_count = 0
        for file_path in class_dir.rglob("*"):
            if not is_image_file(file_path):
                continue
            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    summary["image_modes"][img.mode] += 1
                    summary["image_sizes"][img.size] += 1
                valid_count += 1
            except (UnidentifiedImageError, OSError, ValueError):
                summary["corrupted_files"].append(str(file_path))
        class_counts[class_dir.name] = valid_count

    return class_counts


def split_dataset(
    source_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    copy_files: bool = True,
) -> dict[str, dict[str, int]]:
    """Split a flat class-folder dataset into train/val/test directories."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0 (got {total:.4f}).")
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    rng = random.Random(seed)
    class_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {source_dir}")

    counts: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    transfer = shutil.copy2 if copy_files else shutil.move

    for class_dir in class_dirs:
        images = sorted([p for p in class_dir.rglob("*") if is_image_file(p)])
        rng.shuffle(images)

        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits = {
            "train": images[:n_train],
            "val": images[n_train : n_train + n_val],
            "test": images[n_train + n_val :],
        }

        for split_name, split_files in splits.items():
            target_class_dir = output_dir / split_name / class_dir.name
            target_class_dir.mkdir(parents=True, exist_ok=True)
            for src_file in split_files:
                transfer(src_file, target_class_dir / src_file.name)
            counts[split_name][class_dir.name] = len(split_files)

    return counts


def print_summary(summary: dict[str, Any]) -> None:
    """Print a human-readable dataset inspection report."""
    print(f"Dataset directory: {summary['dataset_dir']}")
    print(f"Detected layout:   {summary['layout']}")

    total_images = 0
    for split_name, classes in summary["splits"].items():
        print(f"\n[{split_name}]")
        if not classes:
            print("  (no class folders found)")
            continue
        for cls_name, count in classes.items():
            print(f"  {cls_name}: {count} images")
            total_images += count

    print(f"\nTotal valid images: {total_images}")
    print(f"Corrupted files:    {len(summary['corrupted_files'])}")
    if summary["image_modes"]:
        print(f"Image color modes:  {summary['image_modes']}")
    if summary["image_sizes"]:
        print(f"Top image sizes:    {summary['image_sizes']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect or split a plant leaf image dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Path to the dataset directory (default: dataset).",
    )
    parser.add_argument(
        "--split-output",
        type=Path,
        default=None,
        help="If provided, split flat dataset-dir into train/val/test at this path.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=Path, default=None)

    args = parser.parse_args()

    if args.split_output is not None:
        counts = split_dataset(
            source_dir=args.dataset_dir,
            output_dir=args.split_output,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        print("Dataset split complete:")
        print(json.dumps(counts, indent=2))
        return

    summary = inspect_dataset(args.dataset_dir)
    print_summary(summary)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
