"""Create a separate YOLO detection dataset from the source Roboflow ZIP.

Images and source labels are read only. Output is staged and validated before the
final directory is created. This script never trains a model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import yaml


DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / "resources/eWaste PCBs Classification.v1i.yolo26.zip"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data/derived/detection_v1"
EXPECTED_SUSPICIOUS = [
    {"image": "train/images/rec5_jpg.rf.bf23ad4e38956f9c5298ffca5cb4e564.jpg", "class_id": 27, "class_name": "MOSFET", "existing_box_line": 55, "polygon_line": 14, "iou": 0.82289676},
    {"image": "train/images/rec5_jpg.rf.d54e4244ee72a44d70226c3fe8e8830e.jpg", "class_id": 27, "class_name": "MOSFET", "existing_box_line": 55, "polygon_line": 14, "iou": 0.82289676},
    {"image": "train/images/rec5_jpg.rf.f23ea82cc7b1204380c6b2500e57eb81.jpg", "class_id": 27, "class_name": "MOSFET", "existing_box_line": 55, "polygon_line": 14, "iou": 0.81092002},
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def names_from_yaml(text: str) -> list[str]:
    line = next((line for line in text.splitlines() if line.strip().startswith("names:")), None)
    if line is None:
        raise ValueError("data.yaml has no names field")
    names = re.findall(r"'((?:[^']|'')*)'", line)
    if not names:
        # Roboflow exports may use double quotes in a future version.
        names = re.findall(r'"((?:[^"]|"")*)"', line)
    return [n.replace("''", "'").replace('""', '"') for n in names]


def image_dimensions(data: bytes, path: str) -> tuple[int, int]:
    """Read PNG/JPEG dimensions from headers using only Python's stdlib."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] == b"\xff\xd8":
        i = 2
        sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
        while i < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            while i < len(data) and data[i] == 0xFF:
                i += 1
            if i >= len(data):
                break
            marker = data[i]
            i += 1
            if marker in {0xD8, 0xD9} or 0xD0 <= marker <= 0xD7 or marker == 0x01:
                continue
            if i + 2 > len(data):
                break
            length = int.from_bytes(data[i:i+2], "big")
            if marker in sof:
                if i + 7 > len(data):
                    break
                height = int.from_bytes(data[i+3:i+5], "big")
                width = int.from_bytes(data[i+5:i+7], "big")
                return width, height
            i += length
        raise ValueError(f"could not read JPEG dimensions: {path}")
    raise ValueError(f"unsupported or corrupt image header: {path}")


def parse_label(text: str, class_count: int, image_path: str) -> tuple[list[str], int, int, list[dict[str, Any]]]:
    """Convert polygon rows in-memory and return output rows plus audit detail."""
    out_rows: list[str] = []
    box_count = polygon_count = 0
    details: list[dict[str, Any]] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        fields = raw.split()
        try:
            values = [float(v) for v in fields]
        except ValueError as exc:
            raise ValueError(f"{image_path}: line {line_no} contains non-numeric values") from exc
        if not values or not math.isfinite(values[0]) or values[0] != int(values[0]):
            raise ValueError(f"{image_path}: line {line_no} has an invalid class ID")
        class_id = int(values[0])
        if not 0 <= class_id < class_count:
            raise ValueError(f"{image_path}: line {line_no} class ID {class_id} is outside 0..{class_count-1}")
        if len(values) == 5:
            # Preserve the source row contents exactly (except surrounding whitespace).
            for value in values[1:]:
                if not math.isfinite(value):
                    raise ValueError(f"{image_path}: line {line_no} contains a non-finite value")
            out_rows.append(raw.strip())
            box_count += 1
            details.append({"source_line": line_no, "kind": "existing_bbox", "class_id": class_id, "output_line": len(out_rows), "source_row": raw.strip()})
        elif len(values) >= 7 and (len(values) - 1) % 2 == 0:
            coords = values[1:]
            if any(not math.isfinite(v) or v < 0 or v > 1 for v in coords):
                raise ValueError(f"{image_path}: line {line_no} has polygon coordinates outside normalized [0,1]")
            xs, ys = coords[0::2], coords[1::2]
            xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
            if xmax <= xmin or ymax <= ymin:
                raise ValueError(f"{image_path}: line {line_no} has a degenerate polygon")
            xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
            width, height = xmax - xmin, ymax - ymin
            converted = f"{class_id} {xc:.17g} {yc:.17g} {width:.17g} {height:.17g}"
            out_rows.append(converted)
            polygon_count += 1
            details.append({"source_line": line_no, "kind": "polygon_to_bbox", "class_id": class_id, "output_line": len(out_rows), "output_row": converted})
        else:
            raise ValueError(f"{image_path}: line {line_no} has {len(values)} values; expected 5-value box or polygon coordinate pairs")
    return out_rows, box_count, polygon_count, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {output}")
    if not source.is_file():
        raise SystemExit(f"Source ZIP not found: {source}")
    if source == output or source.is_relative_to(output):
        raise SystemExit("Output directory cannot contain or replace the source ZIP")

    source_sha_before = hashlib.sha256(source.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".detection_v1_staging_", dir=output.parent))
    try:
        with zipfile.ZipFile(source) as zf:
            members = [n for n in zf.namelist() if not n.endswith("/")]
            yaml_candidates = [n for n in members if re.search(r"(^|/)data\.yaml$", n)]
            if not yaml_candidates:
                raise ValueError("Source ZIP has no data.yaml")
            source_yaml = zf.read(yaml_candidates[0]).decode("utf-8-sig")
            class_names = names_from_yaml(source_yaml)
            # The archive includes one data.yaml per split; require their declared classes to agree.
            for ypath in yaml_candidates:
                if names_from_yaml(zf.read(ypath).decode("utf-8-sig")) != class_names:
                    raise ValueError(f"Class names/order differ in {ypath}")
            if len(class_names) != 45:
                raise ValueError(f"Expected 45 declared classes, found {len(class_names)}")

            image_paths = [n for n in members if re.match(r"^(train|valid|test)/images/.+\.(jpg|jpeg|png|bmp|webp)$", n, re.I)]
            label_paths = [n for n in members if re.match(r"^(train|valid|test)/labels/.+\.txt$", n)]
            image_by_label = {n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt": n for n in image_paths}
            label_set = set(label_paths)
            source_images = set(image_paths)
            source_label_stems = {n.replace("/labels/", "/images/").rsplit(".", 1)[0] for n in label_paths}
            source_image_stems = {n.rsplit(".", 1)[0] for n in image_paths}
            if source_label_stems != source_image_stems:
                raise ValueError("Source image/label stem pairing is incomplete; conversion stopped")

            image_hashes: dict[str, str] = {}
            dimensions: dict[str, tuple[int, int]] = {}
            for image_path in image_paths:
                data = zf.read(image_path)
                image_hashes[image_path] = sha256(data)
                dimensions[image_path] = image_dimensions(data, image_path)
                target = stage / Path(*PurePosixPath(image_path).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)

            conversion_details: dict[str, list[dict[str, Any]]] = {}
            empty_labels: list[str] = []
            total_boxes = total_polygons = 0
            split_counts: dict[str, dict[str, int]] = {}
            for split in ("train", "valid", "test"):
                split_images = [p for p in image_paths if p.startswith(split + "/images/")]
                split_labels = [p for p in label_paths if p.startswith(split + "/labels/")]
                split_boxes = split_polygons = 0
                for label_path in split_labels:
                    source_bytes = zf.read(label_path)
                    if not source_bytes.strip():
                        empty_labels.append(label_path)
                        (stage / Path(*PurePosixPath(label_path).parts)).parent.mkdir(parents=True, exist_ok=True)
                        (stage / Path(*PurePosixPath(label_path).parts)).write_bytes(b"")
                        conversion_details[label_path] = []
                        continue
                    image_path = image_by_label[label_path]
                    text = source_bytes.decode("utf-8-sig")
                    rows, boxes, polygons, details = parse_label(text, len(class_names), image_path)
                    out_label = stage / Path(*PurePosixPath(label_path).parts)
                    out_label.parent.mkdir(parents=True, exist_ok=True)
                    out_label.write_text("\n".join(rows) + "\n", encoding="utf-8")
                    conversion_details[label_path] = details
                    total_boxes += boxes
                    total_polygons += polygons
                    split_boxes += boxes
                    split_polygons += polygons
                split_counts[split] = {"images": len(split_images), "label_files": len(split_labels), "existing_boxes": split_boxes, "converted_polygons": split_polygons}

            # Derived YAML: exact class ordering, paths relative to this YAML.
            names_yaml = ", ".join(json.dumps(n, ensure_ascii=False) for n in class_names)
            data_yaml = "\n".join([
                "path: .", "train: train/images", "val: valid/images", "test: test/images",
                f"nc: {len(class_names)}", f"names: [{names_yaml}]",
                "",
            ])
            (stage / "data.yaml").write_text(data_yaml, encoding="utf-8")

            # Post-conversion validation against the source archive.
            checks: dict[str, dict[str, Any]] = {}
            output_images = [p.relative_to(stage).as_posix() for split in ("train", "valid", "test") for p in (stage / split / "images").glob("*") if p.is_file()]
            output_labels = [p.relative_to(stage).as_posix() for split in ("train", "valid", "test") for p in (stage / split / "labels").glob("*.txt") if p.is_file()]
            checks["image_counts_and_splits_unchanged"] = {"passed": set(output_images) == source_images, "source_count": len(source_images), "output_count": len(output_images)}
            checks["label_files_match_images"] = {"passed": {p.replace("/labels/", "/images/").rsplit(".", 1)[0] for p in output_labels} == source_image_stems, "output_label_count": len(output_labels)}
            copied_hashes_ok = all(sha256((stage / Path(*PurePosixPath(p).parts)).read_bytes()) == image_hashes[p] for p in image_paths)
            checks["images_copied_byte_for_byte"] = {"passed": copied_hashes_ok, "checked": len(image_paths)}
            names_out = names_from_yaml((stage / "data.yaml").read_text(encoding="utf-8"))
            parsed_yaml = yaml.safe_load((stage / "data.yaml").read_text(encoding="utf-8"))
            checks["derived_yaml_is_valid"] = {"passed": isinstance(parsed_yaml, dict) and parsed_yaml.get("names") == class_names and parsed_yaml.get("nc") == len(class_names)}
            checks["class_names_and_order_unchanged"] = {"passed": names_out == class_names and parsed_yaml.get("names") == class_names and parsed_yaml.get("nc") == len(class_names), "class_count": len(names_out)}
            checks["yaml_paths_exist"] = {"passed": all((stage / p).is_dir() for p in ("train/images", "valid/images", "test/images")), "paths": ["train/images", "valid/images", "test/images"]}
            checks["empty_label_files_preserved"] = {"passed": all((stage / Path(*PurePosixPath(p).parts)).read_bytes() == b"" for p in empty_labels), "count": len(empty_labels), "files": empty_labels}

            output_rows_total = 0
            row_width_ok = class_valid = coordinates_valid = positive_sizes = within_image = True
            existing_boxes_preserved = polygons_exactly_once = True
            for label_path in label_paths:
                source_text = zf.read(label_path).decode("utf-8-sig")
                original_nonempty = [line.strip() for line in source_text.splitlines() if line.strip()]
                out_path = stage / Path(*PurePosixPath(label_path).parts)
                out_text = out_path.read_text(encoding="utf-8")
                output_nonempty = [line.strip() for line in out_text.splitlines() if line.strip()]
                output_rows_total += len(output_nonempty)
                if not original_nonempty:
                    continue
                parsed_original = conversion_details[label_path]
                actual_rows = output_nonempty
                expected_all_rows = [d["source_row"] if d["kind"] == "existing_bbox" else d["output_row"] for d in parsed_original]
                existing_boxes_preserved &= actual_rows == expected_all_rows
                expected_boxes = [d["source_row"] for d in parsed_original if d["kind"] == "existing_bbox"]
                existing_boxes_preserved &= all(actual_rows.count(row) >= sum(1 for d in parsed_original if d["kind"] == "existing_bbox" and d["source_row"] == row) for row in set(expected_boxes))
                expected_poly = [d["output_row"] for d in parsed_original if d["kind"] == "polygon_to_bbox"]
                polygons_exactly_once &= all(actual_rows.count(row) == sum(1 for item in expected_poly if item == row) for row in set(expected_poly))
                for line_no, row in enumerate(actual_rows, 1):
                    fields = row.split()
                    row_width_ok &= len(fields) == 5
                    if len(fields) != 5:
                        continue
                    vals = [float(v) for v in fields]
                    cid, xc, yc, w, h = vals
                    class_valid &= cid.is_integer() and 0 <= int(cid) < len(class_names)
                    coordinates_valid &= all(math.isfinite(v) and 0 <= v <= 1 for v in vals[1:])
                    positive_sizes &= w > 0 and h > 0
                    img_path = image_by_label[label_path]
                    iw, ih = dimensions[img_path]
                    xmin, xmax = (xc-w/2)*iw, (xc+w/2)*iw
                    ymin, ymax = (yc-h/2)*ih, (yc+h/2)*ih
                    within_image &= xmin >= -1e-8 and ymin >= -1e-8 and xmax <= iw+1e-8 and ymax <= ih+1e-8
            checks["every_nonempty_row_has_five_values"] = {"passed": row_width_ok, "rows": output_rows_total}
            checks["class_ids_valid"] = {"passed": class_valid, "valid_range": f"0..{len(class_names)-1}"}
            checks["coordinates_finite_and_normalized"] = {"passed": coordinates_valid}
            checks["positive_box_width_and_height"] = {"passed": positive_sizes}
            checks["boxes_inside_image_boundaries"] = {"passed": within_image, "dimensions_checked": len(dimensions)}
            checks["all_existing_box_annotations_preserved"] = {"passed": existing_boxes_preserved, "count": total_boxes}
            checks["all_polygon_annotations_converted_once"] = {"passed": polygons_exactly_once, "count": total_polygons}
            checks["train_valid_test_split_counts"] = {"passed": all(split_counts[s]["images"] == len([p for p in image_paths if p.startswith(s + "/images/")]) for s in split_counts), "splits": split_counts}

            candidate_results = []
            for candidate in EXPECTED_SUSPICIOUS:
                label_path = candidate["image"].replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                details = conversion_details.get(label_path, [])
                box = next((d for d in details if d["kind"] == "existing_bbox" and d["source_line"] == candidate["existing_box_line"] and d["class_id"] == candidate["class_id"]), None)
                poly = next((d for d in details if d["kind"] == "polygon_to_bbox" and d["source_line"] == candidate["polygon_line"] and d["class_id"] == candidate["class_id"]), None)
                candidate_results.append({**candidate, "both_annotations_preserved": bool(box and poly), "review_note": "High IoU duplicate candidate only; preserve both until manually reviewed."})
            checks["three_suspicious_mosfet_candidates_preserved"] = {"passed": all(c["both_annotations_preserved"] for c in candidate_results), "count": len(candidate_results)}
            if not all(v.get("passed", False) for v in checks.values()):
                failed = [k for k, v in checks.items() if not v.get("passed", False)]
                raise RuntimeError("Post-conversion validation failed: " + ", ".join(failed))

            report = {
                "source_zip": str(source), "source_sha256_before": source_sha_before,
                "derived_dataset": str(output), "conversion_method": "polygon min/max x/y to enclosing axis-aligned YOLO box",
                "classes": {"count": len(class_names), "names_in_order": class_names},
                "counts": {"images": len(image_paths), "existing_box_annotations_copied": total_boxes,
                           "polygon_annotations_converted": total_polygons, "output_annotation_rows": output_rows_total,
                           "empty_label_files_preserved": len(empty_labels), "splits": split_counts},
                "suspicious_mosfet_candidates_for_manual_review": candidate_results,
                "validation": checks,
                "warnings": ["The three high-IoU MOSFET pairs are candidates only; both source annotations were retained.",
                             "Polygon-to-box conversion loses precise object outlines and can include background."],
                "training_started": False,
            }
            (stage / "conversion_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Avoid overwriting even if another process created the destination meanwhile.
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
        os.replace(stage, output)
        source_sha_after = hashlib.sha256(source.read_bytes()).hexdigest()
        if source_sha_after != source_sha_before:
            raise RuntimeError("Source ZIP SHA-256 changed during conversion")
        print(json.dumps({"output": str(output), "images": len(image_paths), "existing_boxes": total_boxes,
                          "converted_polygons": total_polygons, "empty_labels": len(empty_labels),
                          "all_validations_passed": True}, indent=2))
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


if __name__ == "__main__":
    main()
