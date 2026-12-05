"""Experimental CoC structure detector fine-tuned on a small 2022 dataset."""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

from PIL import Image

WEIGHTS = Path(__file__).parent / "models" / "coc_legacy_detector" / "train" / "weights" / "best.pt"
_MODEL: Any = None
_MODEL_LOCK = threading.Lock()

DEFENSES = {
    "ad": "Air Defense",
    "airsweeper": "Air Sweeper",
    "bombtower": "Bomb Tower",
    "canon": "Cannon",
    "clancastle": "Clan Castle",
    "eagle": "Eagle Artillery",
    "inferno": "Inferno Tower",
    "mortar": "Mortar",
    "scattershot": "Scattershot",
    "wizztower": "Wizard Tower",
    "xbow": "X-Bow",
}

# Scouting priority: defenses that can most disrupt an attack come first.
PRIORITY = {
    "Eagle Artillery": 100,
    "Scattershot": 90,
    "Inferno Tower": 80,
    "Air Defense": 70,
    "X-Bow": 60,
    "Clan Castle": 50,
    "Bomb Tower": 40,
    "Air Sweeper": 35,
    "Wizard Tower": 30,
    "Mortar": 20,
    "Cannon": 10,
}


def detect_defenses(image: Image.Image, confidence: float = 0.65) -> list[str]:
    """Return candidate defensive structures from the trained detector.

    Confidence threshold is intentionally conservative. This legacy model should
    only ground model callouts; it is not a guaranteed or exhaustive base map.
    """
    global _MODEL
    if not WEIGHTS.is_file():
        return []
    try:
        from ultralytics import YOLO
    except ImportError:
        return []

    with _MODEL_LOCK:
        if _MODEL is None:
            _MODEL = YOLO(str(WEIGHTS))
        results = _MODEL.predict(image, imgsz=640, conf=confidence, device="cpu", verbose=False)

    found: list[tuple[float, str, float, float]] = []
    for result in results:
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            raw_name = str(names[class_id]).casefold()
            if raw_name not in DEFENSES:
                continue
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            score = float(box.conf[0].item())
            found.append((score, DEFENSES[raw_name], (x1+x2)/2, (y1+y2)/2))

    town_hall = next((entry for entry in results[0].boxes
                      if str(results[0].names[int(entry.cls[0].item())]).casefold() == "th13"), None) if results else None
    if town_hall:
        tx1, ty1, tx2, ty2 = (float(value) for value in town_hall.xyxy[0].tolist())
        tx, ty = (tx1+tx2)/2, (ty1+ty2)/2
    else:
        tx, ty = image.width/2, image.height/2

    def clock_sector(x: float, y: float) -> str:
        angle = (math.degrees(math.atan2(x-tx, ty-y)) + 360) % 360
        hour = int(round(angle / 30)) % 12 or 12
        return f"{hour} o'clock"

    found.sort(key=lambda item: (PRIORITY.get(item[1], 0), item[0]), reverse=True)
    # Keep major defenses first; suppress low-value clutter when major threats exist.
    major_types = {"Eagle Artillery", "Scattershot", "Inferno Tower", "Air Defense", "X-Bow"}
    has_major = any(name in major_types for _, name, _, _ in found)
    per_type: dict[str, int] = {}
    lines = []
    for score, name, x, y in found:
        if has_major and name not in major_types:
            continue
        if per_type.get(name, 0) >= 2:
            continue
        per_type[name] = per_type.get(name, 0) + 1
        lines.append(f"{name} near {clock_sector(x, y)} (detector confidence {score:.2f})")
        if len(lines) >= 6:
            break
    return lines
