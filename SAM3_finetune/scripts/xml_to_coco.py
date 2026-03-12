#!/usr/bin/env python3
"""Convert Pascal VOC-style XML annotations (in xml/) + images (in photo/) to bbox-only COCO.

Usage:
  xml_to_coco.py --input-root <folder-containing-xml-and-photo> --output-root <output-root> [--train-ratio 0.9]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import random


def parse_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.findtext('filename') or xml_path.stem
    size = root.find('size')
    width = int(size.findtext('width') or 0)
    height = int(size.findtext('height') or 0)

    objs = []
    for obj in root.findall('object'):
        name = obj.findtext('name') or 'unknown'
        bnd = obj.find('bndbox')
        if bnd is None:
            continue
        xmin = float(bnd.findtext('xmin') or 0)
        ymin = float(bnd.findtext('ymin') or 0)
        xmax = float(bnd.findtext('xmax') or 0)
        ymax = float(bnd.findtext('ymax') or 0)
        w = max(0.0, xmax - xmin)
        h = max(0.0, ymax - ymin)
        if w <= 0 or h <= 0:
            continue
        objs.append({'name': name, 'bbox': [xmin, ymin, w, h], 'area': w * h})

    return filename, width, height, objs


def collect_samples(input_root: Path):
    samples = []
    categories = {}
    xml_dir = input_root / 'xml'
    photo_dir = input_root / 'photo'
    if not xml_dir.exists():
        return samples, categories

    for xml_file in sorted(xml_dir.glob('*.xml')):
        try:
            filename, width, height, objs = parse_xml(xml_file)
        except Exception:
            continue
        if not objs:
            continue
        img_path = photo_dir / filename
        if not img_path.exists():
            # try jpg/png variations
            for ext in ('.jpg', '.jpeg', '.png'):
                p = photo_dir / (xml_file.stem + ext)
                if p.exists():
                    img_path = p
                    break
        if not img_path.exists():
            continue

        ann_list = []
        for o in objs:
            name = o['name']
            if name not in categories:
                categories[name] = len(categories) + 1
            ann_list.append({'category_id': categories[name], 'bbox': o['bbox'], 'area': o['area']})

        samples.append({'xml': xml_file, 'image': img_path, 'width': width, 'height': height, 'annotations': ann_list})

    return samples, categories


def copy_or_link(list_samples, out_dir: Path, link_images: bool, no_copy: bool):
    import shutil
    for s in list_samples:
        dst = out_dir / 'images' / s['image'].name
        if dst.exists():
            continue
        if no_copy:
            continue
        if link_images:
            try:
                dst.symlink_to(s['image'].resolve())
                continue
            except Exception:
                pass
        try:
            shutil.copy2(s['image'], dst)
        except Exception:
            # best-effort: skip on failure
            continue


def build_and_write(samples, categories, output_root: Path, train_ratio: float, seed: int):
    random.Random(seed).shuffle(samples)
    n = len(samples)
    split = max(1, int(n * train_ratio)) if n >= 2 else n - 1
    split = min(split, n - 1) if n >= 2 else 0
    train = samples[:split]
    val = samples[split:]

    def build(c_samples):
        images = []
        annotations = []
        img_id = 1
        ann_id = 1
        for s in c_samples:
            dst_name = s['image'].name
            images.append({'id': img_id, 'file_name': dst_name, 'width': s['width'], 'height': s['height']})
            for a in s['annotations']:
                annotations.append({'id': ann_id, 'image_id': img_id, 'category_id': a['category_id'], 'bbox': a['bbox'], 'area': a['area'], 'iscrowd': 0})
                ann_id += 1
            img_id += 1
        coco = {'info': {'description': 'Converted from VOC XML'}, 'images': images, 'annotations': annotations,
                'categories': [{'id': cid, 'name': name} for name, cid in sorted(categories.items(), key=lambda x: x[1])]} 
        return coco

    out_train = output_root / 'train'
    out_val = output_root / 'val'
    out_train.mkdir(parents=True, exist_ok=True)
    out_val.mkdir(parents=True, exist_ok=True)
    (out_train / 'images').mkdir(parents=True, exist_ok=True)
    (out_val / 'images').mkdir(parents=True, exist_ok=True)

    # copy images and write json
    def copy_or_link(list_samples, out_dir, link_images: bool, no_copy: bool):
        for s in list_samples:
            dst = out_dir / 'images' / s['image'].name
            if dst.exists():
                continue
            if no_copy:
                # do nothing, just expect images available in-place
                continue
            if link_images:
                try:
                    dst.symlink_to(s['image'].resolve())
                except Exception:
                    # fallback to hard link
                    try:
                        dst.link_to(s['image'])
                    except Exception:
                        shutil.copy2(s['image'], dst)
            else:
                shutil.copy2(s['image'], dst)

    # Default: perform copying. Pass flags from caller to control behavior.
    # Caller should pass link_images/no_copy via wrapper in main.
    # For now, use default copying; wrapper will call with flags.
    # (This function will be invoked below with explicit flags.)

    train_coco = build(train)
    val_coco = build(val)

    with (out_train / '_annotations.coco.json').open('w', encoding='utf-8') as f:
        json.dump(train_coco, f, ensure_ascii=False, indent=2)
    with (out_val / '_annotations.coco.json').open('w', encoding='utf-8') as f:
        json.dump(val_coco, f, ensure_ascii=False, indent=2)

    summary = {'num_total': len(samples), 'num_train': len(train), 'num_val': len(val), 'num_categories': len(categories)}
    with (output_root / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-root', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--train-ratio', type=float, default=0.9)
    parser.add_argument('--link-images', action='store_true', help='create symbolic links to images instead of copying')
    parser.add_argument('--no-copy', action='store_true', help='do not copy or link images (keep images in original locations)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    samples, categories = collect_samples(input_root)
    if not samples:
        raise SystemExit(f'No samples found under {input_root}')
    # call build_and_write and choose copy/link behavior
    # monkey-patch: call copy_or_link inside build_and_write by reusing variables
    # For simplicity, call inner routines here instead of changing structure further.
    # Recreate output structure
    random.Random(args.seed).shuffle(samples)
    n = len(samples)
    split = max(1, int(n * args.train_ratio)) if n >= 2 else n - 1
    split = min(split, n - 1) if n >= 2 else 0
    train = samples[:split]
    val = samples[split:]

    out_train = output_root / 'train'
    out_val = output_root / 'val'
    out_train.mkdir(parents=True, exist_ok=True)
    out_val.mkdir(parents=True, exist_ok=True)
    (out_train / 'images').mkdir(parents=True, exist_ok=True)
    (out_val / 'images').mkdir(parents=True, exist_ok=True)

    # copy or link images according to flags
    copy_or_link(train, out_train, args.link_images, args.no_copy)
    copy_or_link(val, out_val, args.link_images, args.no_copy)

    # build and write coco jsons
    def build(c_samples):
        images = []
        annotations = []
        img_id = 1
        ann_id = 1
        for s in c_samples:
            dst_name = s['image'].name
            images.append({'id': img_id, 'file_name': dst_name, 'width': s['width'], 'height': s['height']})
            for a in s['annotations']:
                annotations.append({'id': ann_id, 'image_id': img_id, 'category_id': a['category_id'], 'bbox': a['bbox'], 'area': a['area'], 'iscrowd': 0})
                ann_id += 1
            img_id += 1
        coco = {'info': {'description': 'Converted from VOC XML'}, 'images': images, 'annotations': annotations,
                'categories': [{'id': cid, 'name': name} for name, cid in sorted(categories.items(), key=lambda x: x[1])]} 
        return coco

    train_coco = build(train)
    val_coco = build(val)

    with (out_train / '_annotations.coco.json').open('w', encoding='utf-8') as f:
        json.dump(train_coco, f, ensure_ascii=False, indent=2)
    with (out_val / '_annotations.coco.json').open('w', encoding='utf-8') as f:
        json.dump(val_coco, f, ensure_ascii=False, indent=2)

    summary = {'num_total': len(samples), 'num_train': len(train), 'num_val': len(val), 'num_categories': len(categories)}
    with (output_root / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
