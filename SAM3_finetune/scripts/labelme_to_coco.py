#!/usr/bin/env python3
"""LabelMe utility script.

Subcommands:
  convert    Convert LabelMe JSON files to one COCO json.
  visualize  Render LabelMe polygons/polylines onto images.
"""
import argparse
import json
import os
from glob import glob

from PIL import Image, ImageDraw


def load_class_names(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle.readlines() if line.strip()]


def polygon_area(segmentation):
    xs = segmentation[0::2]
    ys = segmentation[1::2]
    area = 0.0
    for index in range(len(xs)):
        next_index = (index + 1) % len(xs)
        area += xs[index] * ys[next_index] - xs[next_index] * ys[index]
    return abs(area) / 2.0


def bbox_from_seg(segmentation):
    xs = segmentation[0::2]
    ys = segmentation[1::2]
    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)
    return [x_min, y_min, x_max - x_min, y_max - y_min]


def resolve_image_path(json_path, image_path_field):
    image_rel = image_path_field.replace("\\", "/").lstrip("./")
    json_dir = os.path.dirname(json_path)

    candidates = [
        os.path.normpath(os.path.join(json_dir, image_rel)),
        os.path.normpath(
            os.path.join(json_dir, "..", "photo", os.path.basename(image_rel))
        ),
        os.path.normpath(os.path.join(json_dir, os.path.basename(image_rel))),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def iter_json_files(input_dir):
    json_files = sorted(glob(os.path.join(input_dir, "*.json")))
    if not json_files:
        raise SystemExit(f"no json files found in {input_dir}")
    return json_files


def convert_labelme_to_coco(input_dir, output, class_names=None):
    json_files = iter_json_files(input_dir)

    categories = {}
    if class_names:
        for index, name in enumerate(load_class_names(class_names), start=1):
            categories[name] = index

    coco = {
        "info": {"description": "Converted from LabelMe"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [],
    }

    annotation_id = 1
    image_id = 1
    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)

        image_filename = data.get("imagePath") or os.path.basename(json_file).rsplit(".", 1)[0]
        image_filename = os.path.basename(image_filename.replace("\\", "/"))
        width = data.get("imageWidth")
        height = data.get("imageHeight")

        coco["images"].append(
            {
                "id": image_id,
                "file_name": image_filename,
                "width": width,
                "height": height,
            }
        )

        for shape in data.get("shapes", []):
            shape_type = shape.get("shape_type", "").lower()
            if shape_type not in ("polygon", "polyline"):
                continue

            label = shape.get("label", "undefined")
            if label not in categories:
                categories[label] = max(categories.values(), default=0) + 1

            points = shape.get("points", [])
            if not points:
                continue

            segmentation = [float(coord) for point in points for coord in point]
            if len(segmentation) < 6:
                continue

            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": categories[label],
                    "segmentation": [segmentation],
                    "area": polygon_area(segmentation),
                    "bbox": bbox_from_seg(segmentation),
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

        image_id += 1

    for name, category_id in sorted(categories.items(), key=lambda item: item[1]):
        coco["categories"].append({"id": category_id, "name": name})

    with open(output, "w", encoding="utf-8") as handle:
        json.dump(coco, handle, ensure_ascii=False, indent=2)

    print(
        f"Wrote {output} with {len(coco['images'])} images and {len(coco['annotations'])} annotations"
    )


def visualize_labelme(json_dir, out_dir, max_examples):
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for json_file in iter_json_files(json_dir):
        if count >= max_examples:
            break

        with open(json_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)

        image_path = resolve_image_path(json_file, data.get("imagePath", ""))
        if not image_path or not os.path.exists(image_path):
            continue

        image = Image.open(image_path).convert("RGB")
        overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)

        for shape in data.get("shapes", []):
            shape_type = shape.get("shape_type", "").lower()
            if shape_type not in ("polygon", "polyline"):
                continue
            points = shape.get("points", [])
            if not points:
                continue
            draw.polygon([tuple(point) for point in points], fill=(255, 0, 0, 80), outline=(255, 0, 0))

        output = Image.alpha_composite(image.convert("RGBA"), overlay)
        output_path = os.path.join(out_dir, os.path.basename(image_path))
        output.convert("RGB").save(output_path)
        count += 1

    print(f"Saved {count} visualizations to {out_dir}")


def build_parser():
    parser = argparse.ArgumentParser(description="LabelMe conversion and visualization tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert_parser = subparsers.add_parser("convert", help="Convert LabelMe JSON files to COCO")
    convert_parser.add_argument("--input-dir", required=True, help="Folder with LabelMe JSON files")
    convert_parser.add_argument("--output", required=True, help="Output COCO json file")
    convert_parser.add_argument("--class-names", help="Optional class names file (one per line)")

    visualize_parser = subparsers.add_parser("visualize", help="Visualize LabelMe annotations")
    visualize_parser.add_argument("--json-dir", required=True, help="Folder with LabelMe JSON files")
    visualize_parser.add_argument("--out-dir", required=True, help="Directory to store rendered images")
    visualize_parser.add_argument("--max", type=int, default=5, help="Maximum number of examples")
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "convert":
        convert_labelme_to_coco(args.input_dir, args.output, args.class_names)
        return
    if args.command == "visualize":
        visualize_labelme(args.json_dir, args.out_dir, args.max)
        return
    raise SystemExit(f"unsupported command: {args.command}")


if __name__ == "__main__":
    main()
