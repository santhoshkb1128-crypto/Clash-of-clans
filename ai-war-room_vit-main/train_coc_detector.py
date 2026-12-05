"""Convert the CC BY 4.0 legacy CoC detection set and fine-tune a small YOLO model.

The source contains building/hero-pad boxes only. It does not label troop types,
army roles, traps, or tactics. Treat the resulting weights as experimental.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
SOURCE = ROOT / "data" / "coc_legacy"
YOLO_DATA = SOURCE / "yolo"
RUNS = ROOT / "models" / "coc_legacy_detector"


def convert_split(split: str, class_ids: dict[int, int]) -> None:
    source_dir = SOURCE / split
    annotations = json.loads((source_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    images = {item["id"]: item for item in annotations["images"]}
    by_image: dict[int, list[dict]] = {}
    for ann in annotations["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    images_out = YOLO_DATA / split / "images"
    labels_out = YOLO_DATA / split / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    for image_id, item in images.items():
        src = source_dir / item["file_name"]
        shutil.copy2(src, images_out / src.name)
        width, height = item["width"], item["height"]
        rows = []
        for ann in by_image.get(image_id, []):
            x, y, box_w, box_h = ann["bbox"]
            center_x = (x + box_w / 2) / width
            center_y = (y + box_h / 2) / height
            rows.append(f"{class_ids[ann['category_id']]} {center_x:.6f} {center_y:.6f} {box_w/width:.6f} {box_h/height:.6f}")
        (labels_out / f"{src.stem}.txt").write_text("\n".join(rows), encoding="utf-8")


def prepare() -> Path:
    categories = json.loads((SOURCE / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))["categories"]
    categories.sort(key=lambda item: item["id"])
    class_ids = {item["id"]: index for index, item in enumerate(categories)}
    for split in ("train", "valid", "test"):
        convert_split(split, class_ids)
    yaml = [f"path: {YOLO_DATA.resolve().as_posix()}", "train: train/images", "val: valid/images", "test: test/images", "names:"]
    yaml.extend(f"  {index}: {item['name']}" for index, item in enumerate(categories))
    config = YOLO_DATA / "dataset.yaml"
    config.write_text("\n".join(yaml) + "\n", encoding="utf-8")
    return config


def main() -> None:
    from ultralytics import YOLO

    config = prepare()
    model = YOLO("yolo11n.pt")
    model.train(data=str(config), epochs=50, imgsz=640, batch=4, device="cpu", workers=0,
                patience=10, seed=42, project=str(RUNS), name="train")
    best = RUNS / "train" / "weights" / "best.pt"
    print(f"Trained weights: {best}")
    metrics = YOLO(str(best)).val(data=str(config), split="test", imgsz=640, device="cpu")
    print(f"Test mAP50: {metrics.box.map50:.4f}; mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
