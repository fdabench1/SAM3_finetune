#!/usr/bin/env python3
"""Build one mixed bbox-only COCO dataset from multiple source roots.

Supported sources:
1. LabelMe dated root:
   root/
     2025-xx-xx/
       json/*.json
       photo/*
2. VOC root:
   root/
     photo/*
     xml/*.xml

Output layout:
  output_root/
    train/
      images/*
      _annotations.coco.json
    val/
      images/*
      _annotations.coco.json
    summary.json
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

LABEL_ALIASES = {
    "floater": "漂浮物",
    "疑似车辆事故": "交通事故",
    "疑似车祸": "交通事故",
}


def normalize_label(label: str) -> str:
    label = str(label).strip() or "unknown"
    return LABEL_ALIASES.get(label, label)


def normalize_image_name(image_path_value: str) -> str:
    return Path(str(image_path_value).replace("\\", "/")).name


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


def collect_labelme_samples(input_root: Path, source_name: str) -> tuple[list[dict], dict[str, int], dict[str, int]]:
    samples = []
    source_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for json_path in sorted(input_root.glob("*/json/*.json")):
        with json_path.open("r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)

        image_name = normalize_image_name(data.get("imagePath", json_path.with_suffix("").name))
        image_path = find_image_for_json(json_path, image_name)
        if image_path is None:
            continue

        annotations = []
        for shape in data.get("shapes", []):
            label = normalize_label(shape.get("label", "unknown"))
            bbox = bbox_from_points(shape.get("points", []))
            if bbox is None:
                continue
            annotations.append({"label": label, "bbox": bbox, "area": bbox[2] * bbox[3]})
            label_counts[label] = label_counts.get(label, 0) + 1

        if not annotations:
            continue

        date_name = json_path.parent.parent.name
        samples.append(
            {
                "source_name": source_name,
                "date_name": date_name,
                "image_path": image_path,
                "width": int(data.get("imageWidth", 0)),
                "height": int(data.get("imageHeight", 0)),
                "annotations": annotations,
            }
        )
        source_counts[source_name] = source_counts.get(source_name, 0) + 1
    return samples, source_counts, label_counts


def parse_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.findtext("filename") or xml_path.stem
    size = root.find("size")
    width = int(size.findtext("width") or 0)
    height = int(size.findtext("height") or 0)
    annotations = []
    for obj in root.findall("object"):
        label = normalize_label(obj.findtext("name") or "unknown")
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin") or 0)
        ymin = float(bnd.findtext("ymin") or 0)
        xmax = float(bnd.findtext("xmax") or 0)
        ymax = float(bnd.findtext("ymax") or 0)
        width_box = max(0.0, xmax - xmin)
        height_box = max(0.0, ymax - ymin)
        if width_box <= 0 or height_box <= 0:
            continue
        annotations.append({"label": label, "bbox": [xmin, ymin, width_box, height_box], "area": width_box * height_box})
    return filename, width, height, annotations


def collect_voc_samples(input_root: Path, source_name: str) -> tuple[list[dict], dict[str, int], dict[str, int]]:
    samples = []
    source_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    xml_dir = input_root / "xml"
    photo_dir = input_root / "photo"
    if not xml_dir.exists() or not photo_dir.exists():
        return samples, source_counts, label_counts

    for xml_path in sorted(xml_dir.glob("*.xml")):
        try:
            filename, width, height, annotations = parse_xml(xml_path)
        except Exception:
            continue
        if not annotations:
            continue
        image_path = photo_dir / filename
        if not image_path.exists():
            for ext in IMAGE_EXTS:
                candidate = photo_dir / f"{xml_path.stem}{ext}"
                if candidate.exists():
                    image_path = candidate
                    break
        if not image_path.exists():
            continue
        for annotation in annotations:
            label = annotation["label"]
            label_counts[label] = label_counts.get(label, 0) + 1
        samples.append(
            {
                "source_name": source_name,
                "date_name": input_root.name,
                "image_path": image_path,
                "width": width,
                "height": height,
                "annotations": annotations,
            }
        )
        source_counts[source_name] = source_counts.get(source_name, 0) + 1
    return samples, source_counts, label_counts


def maybe_link_or_copy(src: Path, dst: Path, link_images: bool) -> None:
    if dst.exists():
        return
    if link_images:
        try:
            dst.symlink_to(src.resolve())
            return
        except Exception:
            pass
    shutil.copy2(src, dst)


def build_coco(samples: list[dict], categories: dict[str, int]) -> dict:
    images = []
    annotations = []
    image_id = 1
    annotation_id = 1
    for sample in samples:
        image_name = sample["output_name"]
        images.append(
            {
                "id": image_id,
                "file_name": image_name,
                "width": sample["width"],
                "height": sample["height"],
            }
        )
        for annotation in sample["annotations"]:
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": categories[annotation["label"]],
                    "bbox": annotation["bbox"],
                    "area": annotation["area"],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
        image_id += 1

    return {
        "info": {"description": "Mixed bbox-only COCO dataset"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": category_id, "name": name}
            for name, category_id in sorted(categories.items(), key=lambda item: item[1])
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build one mixed bbox-only COCO dataset from multiple roots")
    parser.add_argument("--labelme-root", action="append", default=[], help="Source root containing dated LabelMe folders")
    parser.add_argument("--voc-root", action="append", default=[], help="Source root containing xml/ and photo/")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--link-images", action="store_true", help="Use symlinks instead of copying images")
    args = parser.parse_args()

    all_samples: list[dict] = []
    label_counts: dict[str, int] = {}
    source_image_counts: dict[str, int] = {}

    for root_str in args.labelme_root:
        root = Path(root_str)
        source_name = root.parent.name if root.name == "样本库" else root.name
        samples, source_counts, labels = collect_labelme_samples(root, source_name)
        all_samples.extend(samples)
        for key, value in source_counts.items():
            source_image_counts[key] = source_image_counts.get(key, 0) + value
        for key, value in labels.items():
            label_counts[key] = label_counts.get(key, 0) + value

    for root_str in args.voc_root:
        root = Path(root_str)
        source_name = root.parent.name
        samples, source_counts, labels = collect_voc_samples(root, source_name)
        all_samples.extend(samples)
        for key, value in source_counts.items():
            source_image_counts[key] = source_image_counts.get(key, 0) + value
        for key, value in labels.items():
            label_counts[key] = label_counts.get(key, 0) + value

    if len(all_samples) < 2:
        raise SystemExit("Need at least 2 valid samples to build train/val dataset")

    categories = {name: index + 1 for index, name in enumerate(sorted(label_counts.keys()))}

    for sample in all_samples:
        prefix = f"{sample['source_name']}__{sample['date_name']}"
        sample["output_name"] = f"{prefix}__{sample['image_path'].name}"

    rng = random.Random(args.seed)
    rng.shuffle(all_samples)
    split_index = int(len(all_samples) * args.train_ratio)
    split_index = max(1, min(split_index, len(all_samples) - 1))
    train_samples = all_samples[:split_index]
    val_samples = all_samples[split_index:]

    output_root = Path(args.output_root)
    train_dir = output_root / "train"
    val_dir = output_root / "val"
    train_images_dir = train_dir / "images"
    val_images_dir = val_dir / "images"
    train_images_dir.mkdir(parents=True, exist_ok=True)
    val_images_dir.mkdir(parents=True, exist_ok=True)

    for sample in train_samples:
        maybe_link_or_copy(sample["image_path"], train_images_dir / sample["output_name"], args.link_images)
    for sample in val_samples:
        maybe_link_or_copy(sample["image_path"], val_images_dir / sample["output_name"], args.link_images)

    train_coco = build_coco(train_samples, categories)
    val_coco = build_coco(val_samples, categories)

    with (train_dir / "_annotations.coco.json").open("w", encoding="utf-8") as file_obj:
        json.dump(train_coco, file_obj, ensure_ascii=False, indent=2)
    with (val_dir / "_annotations.coco.json").open("w", encoding="utf-8") as file_obj:
        json.dump(val_coco, file_obj, ensure_ascii=False, indent=2)

    summary = {
        "output_root": str(output_root),
        "num_total_images": len(all_samples),
        "num_train_images": len(train_samples),
        "num_val_images": len(val_samples),
        "num_categories": len(categories),
        "categories": [
            {"id": category_id, "name": name}
            for name, category_id in sorted(categories.items(), key=lambda item: item[1])
        ],
        "source_image_counts": source_image_counts,
        "label_annotation_counts": label_counts,
    }
    with (output_root / "summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(summary, file_obj, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()