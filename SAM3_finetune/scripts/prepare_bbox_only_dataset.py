#!/usr/bin/env python3
"""Prepare a bbox-only COCO dataset from LabelMe-style folders.

Expected input layout:
  input_root/
    2025-12-23/
      json/*.json
      photo/*
    2026-01-16/
      json/*.json
      photo/*

Output layout:
  output_root/
    train/
      images/*
      _annotations.coco.json
    val/
      images/*
      _annotations.coco.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def normalize_image_name(image_path_value: str) -> str:
    return Path(image_path_value.replace("\\", "/")).name


def find_image_for_json(json_path: Path, image_name: str) -> Path | None:
    candidates = [
        json_path.parent.parent / "photo" / image_name,
        json_path.parent / image_name,
        json_path.parent.parent / image_name,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.suffix.lower() in IMAGE_EXTS:
            return candidate
    return None


def bbox_from_points(points: list[list[float]]) -> list[float] | None:
    if not points:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)
    width = max(0.0, x_max - x_min)
    height = max(0.0, y_max - y_min)
    if width <= 0 or height <= 0:
        return None
    return [x_min, y_min, width, height]


def collect_samples(input_root: Path) -> tuple[list[dict], dict[str, int]]:
    samples = []
    categories: dict[str, int] = {}

    for json_path in sorted(input_root.glob("*/json/*.json")):
        with json_path.open("r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)

        image_name = normalize_image_name(data.get("imagePath", json_path.with_suffix("").name))
        image_path = find_image_for_json(json_path, image_name)
        if image_path is None:
            continue

        annotations = []
        for shape in data.get("shapes", []):
            label = str(shape.get("label", "unknown")).strip() or "unknown"
            if label not in categories:
                categories[label] = len(categories) + 1

            bbox = bbox_from_points(shape.get("points", []))
            if bbox is None:
                continue

            annotations.append(
                {
                    "category_id": categories[label],
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                }
            )

        samples.append(
            {
                "date_name": json_path.parent.parent.name,
                "json_path": json_path,
                "image_path": image_path,
                "width": int(data.get("imageWidth", 0)),
                "height": int(data.get("imageHeight", 0)),
                "annotations": annotations,
            }
        )

    return samples, categories


def build_coco(samples: list[dict], output_dir: Path, categories: dict[str, int]) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    coco = {
        "info": {"description": "Prepared bbox-only dataset from LabelMe"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": category_id, "name": name}
            for name, category_id in sorted(categories.items(), key=lambda item: item[1])
        ],
    }

    image_id = 1
    annotation_id = 1
    for sample in samples:
        src_image = Path(sample["image_path"])
        dst_name = f"{sample['date_name']}__{src_image.name}"
        dst_image = images_dir / dst_name
        if not dst_image.exists():
            shutil.copy2(src_image, dst_image)

        coco["images"].append(
            {
                "id": image_id,
                "file_name": dst_name,
                "width": sample["width"],
                "height": sample["height"],
            }
        )

        for annotation in sample["annotations"]:
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": annotation["category_id"],
                    "bbox": annotation["bbox"],
                    "area": annotation["area"],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

        image_id += 1

    return coco


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare bbox-only COCO dataset from LabelMe folders")
    parser.add_argument("--input-root", required=True, help="Root folder containing dated LabelMe subfolders")
    parser.add_argument("--output-root", required=True, help="Output root for prepared train/val dataset")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    samples, categories = collect_samples(input_root)
    if not samples:
        raise SystemExit(f"No valid samples found under {input_root}")
    if len(samples) < 2:
        raise SystemExit("Need at least 2 samples to create train/val splits")

    rng = random.Random(args.seed)
    rng.shuffle(samples)

    split_index = int(len(samples) * args.train_ratio)
    if split_index <= 0:
        split_index = 1
    if split_index >= len(samples):
        split_index = len(samples) - 1

    train_samples = samples[:split_index]
    val_samples = samples[split_index:]

    train_coco = build_coco(train_samples, output_root / "train", categories)
    val_coco = build_coco(val_samples, output_root / "val", categories)

    train_ann_file = output_root / "train" / "_annotations.coco.json"
    val_ann_file = output_root / "val" / "_annotations.coco.json"

    with train_ann_file.open("w", encoding="utf-8") as file_obj:
        json.dump(train_coco, file_obj, ensure_ascii=False, indent=2)
    with val_ann_file.open("w", encoding="utf-8") as file_obj:
        json.dump(val_coco, file_obj, ensure_ascii=False, indent=2)

    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "num_total_images": len(samples),
        "num_train_images": len(train_samples),
        "num_val_images": len(val_samples),
        "num_categories": len(categories),
        "categories": [
            {"id": category_id, "name": name}
            for name, category_id in sorted(categories.items(), key=lambda item: item[1])
        ],
    }
    with (output_root / "summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(summary, file_obj, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
