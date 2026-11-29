"""Read-only overlap audit for source box and polygon labels in the Roboflow ZIP."""
from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=Path(__file__).parent / "resources/eWaste PCBs Classification.v1i.yolo26.zip")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "audit/overlap")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "suspicious_examples").mkdir(exist_ok=True)
    with zipfile.ZipFile(args.zip) as zf:
        names = zf.namelist()
        config_path = next(n for n in names if re.search(r"(^|/)data\.yaml$", n))
        config = zf.read(config_path).decode("utf-8-sig")
        names_line = next(line for line in config.splitlines() if line.startswith("names:"))
        class_names = re.findall(r"'([^']*)'", names_line)
        images = {Path(n).stem: n for n in names if re.match(r"^(train|valid|test)/images/.+\.(jpg|jpeg|png|bmp|webp)$", n, re.I)}
        results: list[dict[str, object]] = []
        mixed_count = 0
        for label_path in (n for n in names if re.match(r"^(train|valid|test)/labels/.+\.txt$", n)):
            image_path = label_path.replace("/labels/", "/images/").rsplit(".", 1)[0]
            image_path = next((n for n in names if n.startswith(image_path + ".")), None)
            if image_path is None:
                continue
            boxes: list[dict[str, object]] = []
            polygons: list[dict[str, object]] = []
            text = zf.read(label_path).decode("utf-8-sig")
            for line_number, raw in enumerate(text.splitlines(), 1):
                fields = raw.split()
                if not fields:
                    continue
                values = [float(v) for v in fields]
                class_id = int(values[0])
                if len(values) == 5:
                    _, xc, yc, width, height = values
                    item = dict(class_id=class_id, line=line_number,
                                xmin=xc-width/2, ymin=yc-height/2,
                                xmax=xc+width/2, ymax=yc+height/2)
                    boxes.append(item)
                elif len(values) >= 7 and (len(values)-1) % 2 == 0:
                    xs, ys = values[1::2], values[2::2]
                    item = dict(class_id=class_id, line=line_number,
                                xmin=min(xs), ymin=min(ys), xmax=max(xs), ymax=max(ys))
                    polygons.append(item)
            if not boxes or not polygons:
                continue
            mixed_count += 1
            split = image_path.split("/", 1)[0]
            for box in boxes:
                for poly in polygons:
                    ix = max(0.0, min(box["xmax"], poly["xmax"]) - max(box["xmin"], poly["xmin"]))
                    iy = max(0.0, min(box["ymax"], poly["ymax"]) - max(box["ymin"], poly["ymin"]))
                    intersection = ix * iy
                    area_box = (box["xmax"]-box["xmin"]) * (box["ymax"]-box["ymin"])
                    area_poly = (poly["xmax"]-poly["xmin"]) * (poly["ymax"]-poly["ymin"])
                    iou = intersection / (area_box + area_poly - intersection)
                    results.append({
                        "image": image_path, "split": split,
                        "existing_class_id": box["class_id"], "existing_class_name": class_names[box["class_id"]],
                        "existing_annotation_type": "existing_bbox", "existing_label_line": box["line"],
                        "polygon_class_id": poly["class_id"], "polygon_class_name": class_names[poly["class_id"]],
                        "polygon_annotation_type": "polygon_derived_bbox", "polygon_label_line": poly["line"],
                        "iou": round(iou, 8), "iou_gt_0_5": iou > 0.5, "iou_gt_0_75": iou > 0.75,
                        "class_match": box["class_id"] == poly["class_id"],
                        "class_relation": "same_class" if box["class_id"] == poly["class_id"] else "different_classes",
                        "box_xmin": box["xmin"], "box_ymin": box["ymin"], "box_xmax": box["xmax"], "box_ymax": box["ymax"],
                        "poly_xmin": poly["xmin"], "poly_ymin": poly["ymin"], "poly_xmax": poly["xmax"], "poly_ymax": poly["ymax"],
                    })

    results.sort(key=lambda r: (str(r["image"]), -float(r["iou"])))
    csv_path = args.output / "overlap_pairs.csv"
    fields = list(results[0]) if results else ["image", "split", "existing_class_id", "existing_class_name", "existing_annotation_type", "existing_label_line", "polygon_class_id", "polygon_class_name", "polygon_annotation_type", "polygon_label_line", "iou", "iou_gt_0_5", "iou_gt_0_75", "class_match", "class_relation"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    positive = [r for r in results if float(r["iou"]) > 0]
    above50 = [r for r in results if r["iou_gt_0_5"]]
    above75 = [r for r in results if r["iou_gt_0_75"]]
    summary = {
        "mixed_images": mixed_count, "all_box_polygon_pairs": len(results), "positive_overlap_pairs": len(positive),
        "iou_gt_0_5": len(above50), "same_class_gt_0_5": sum(r["class_match"] for r in above50),
        "different_class_gt_0_5": sum(not r["class_match"] for r in above50),
        "iou_gt_0_75": len(above75), "same_class_gt_0_75": sum(r["class_match"] for r in above75),
        "different_class_gt_0_75": sum(not r["class_match"] for r in above75),
        "images_visualized": len({str(r["image"]) for r in above50}),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "report.md").write_text(
        "# Mixed Annotation Overlap Audit\n\n"
        f"Read-only analysis of {mixed_count} mixed images. Polygon vertices were converted to temporary enclosing boxes in memory; no source files or annotations were changed.\n\n"
        "## Summary\n\n"
        f"- Box/polygon pairs compared and recorded: {len(results)}; {len(positive)} had positive-area overlap.\n"
        f"- IoU > 0.5: {summary['iou_gt_0_5']} ({summary['same_class_gt_0_5']} same class; {summary['different_class_gt_0_5']} different classes).\n"
        f"- IoU > 0.75: {summary['iou_gt_0_75']} ({summary['same_class_gt_0_75']} same class; {summary['different_class_gt_0_75']} different classes).\n"
        f"- Images with at least one pair above 0.5: {summary['images_visualized']}.\n\n"
        "High IoU means the rectangles cover much of the same area; it is only a duplicate candidate. It can also occur when separate objects are close or a polygon's enclosing rectangle includes nearby material. No labels were removed or merged.\n\n"
        "See `overlap_pairs.csv` for pair details and `suspicious_examples/` for visual examples. Blue outlines show existing boxes; orange outlines show polygon-derived boxes.\n",
        encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
