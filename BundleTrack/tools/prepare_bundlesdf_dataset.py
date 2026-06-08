#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def collect_images(folder: Path) -> list[Path]:
    files = [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS]
    return sorted(files)


def ensure_exists(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def backup_and_rebuild(source_dir: Path, target_names: list[str], prefix: str, dry_run: bool) -> tuple[Path, list[tuple[Path, Path]]]:
    backup_dir = source_dir.with_name(f"{source_dir.name}_original")
    if backup_dir.exists() and not source_dir.exists():
        original_dir = backup_dir
    else:
        original_dir = source_dir
        if backup_dir.exists() and source_dir.exists():
            raise FileExistsError(
                f"Both {source_dir} and backup {backup_dir} exist. Please keep only one before rerunning."
            )

    source_files = collect_images(original_dir)
    if len(source_files) != len(target_names):
        raise ValueError(
            f"{original_dir} has {len(source_files)} files, but rgb has {len(target_names)} files."
        )

    planned = []
    for index, (src, target_name) in enumerate(zip(source_files, target_names)):
        dst = source_dir / target_name
        planned.append((src, dst))

    if dry_run:
        return original_dir, planned

    if original_dir == source_dir:
        source_dir.rename(backup_dir)
        original_dir = backup_dir
        source_files = collect_images(original_dir)
        planned = []
        for src, target_name in zip(source_files, target_names):
            planned.append((src, source_dir / target_name))

    source_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in planned:
        shutil.copy2(src, dst)

    return original_dir, planned


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize a custom RGB-D dataset into BundleSDF layout.")
    parser.add_argument("dataset_dir", type=Path, help="Path like /path/to/data/suipian")
    parser.add_argument("--dry-run", action="store_true", help="Show planned changes without writing files")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    rgb_dir = dataset_dir / "rgb"
    depth_dir = dataset_dir / "depth"
    masks_dir = dataset_dir / "masks"
    cam_k = dataset_dir / "cam_K.txt"

    ensure_exists(dataset_dir, "dataset directory")
    ensure_exists(rgb_dir, "rgb directory")
    ensure_exists(depth_dir, "depth directory")
    ensure_exists(masks_dir, "masks directory")
    ensure_exists(cam_k, "cam_K.txt")

    rgb_files = collect_images(rgb_dir)
    if not rgb_files:
        raise ValueError(f"No RGB images found in {rgb_dir}")

    target_names = [rgb_file.name for rgb_file in rgb_files]

    depth_original_dir, depth_plan = backup_and_rebuild(depth_dir, target_names, "depth", args.dry_run)
    masks_original_dir, masks_plan = backup_and_rebuild(masks_dir, target_names, "mask", args.dry_run)

    print(f"Dataset: {dataset_dir}")
    print(f"RGB files: {len(rgb_files)}")
    print(f"Depth source: {depth_original_dir}")
    print(f"Mask source: {masks_original_dir}")
    print("Sample mapping:")

    preview_count = min(5, len(target_names))
    for index in range(preview_count):
        depth_src, depth_dst = depth_plan[index]
        mask_src, mask_dst = masks_plan[index]
        print(f"  [{index:03d}] depth {depth_src.name} -> {depth_dst.name}")
        print(f"        mask  {mask_src.name} -> {mask_dst.name}")

    if args.dry_run:
        print("\nDry run only. No files were changed.")
    else:
        print("\nDone. BundleSDF can now read depth/masks using the RGB filenames.")
        print(f"Original depth files kept in: {depth_original_dir}")
        print(f"Original mask files kept in: {masks_original_dir}")


if __name__ == "__main__":
    main()
