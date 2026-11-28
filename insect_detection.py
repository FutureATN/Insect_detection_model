"""Local model discovery, image decoding, and YOLO inference for the UI."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
import csv
import json
import time

from PIL import Image, ImageOps, UnidentifiedImageError
import pandas as pd


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    epochs: int
    smoke_test: bool

    @property
    def label(self) -> str:
        epoch_label = "epoch" if self.epochs == 1 else "epochs"
        suffix = " · Test run" if self.smoke_test else ""
        return f"YOLOv12 · {self.epochs} {epoch_label}{suffix}"


def discover_checkpoints(root: Path) -> list[Checkpoint]:
    checkpoints = []
    for path in (root / "runs" / "detect").glob("*/weights/best.pt"):
        if not path.is_file() or not path.stat().st_size:
            continue
        run_dir = path.parent.parent
        smoke = run_dir.name.startswith("smoke_")
        manifest_path = run_dir / "environment.json"
        if manifest_path.is_file():
            try:
                smoke = bool(json.loads(manifest_path.read_text(encoding="utf-8")).get("smoke_test", smoke))
            except (OSError, ValueError):
                pass
        epochs = 0
        history_path = run_dir / "results.csv"
        if history_path.is_file():
            try:
                with history_path.open(encoding="utf-8", newline="") as file:
                    rows = csv.DictReader(file)
                    epochs = max((int(float(row.get("epoch", "0"))) for row in rows), default=0)
            except (OSError, ValueError):
                pass
        checkpoints.append(Checkpoint(path.resolve(), epochs, smoke))
    return sorted(checkpoints, key=lambda item: (not item.smoke_test, item.path.stat().st_mtime_ns), reverse=True)


def sample_images(root: Path) -> dict[str, Path]:
    """One annotated test image per available class."""
    try:
        import yaml

        names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    except (OSError, ValueError, KeyError):
        return {}
    examples = {}
    for image_path in sorted((root / "test" / "images").glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        label_path = root / "test" / "labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                name = names[int(float(line.split()[0]))]
                examples.setdefault(name, image_path)
            except (ValueError, IndexError, KeyError):
                continue
    return examples


def decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError("This image exceeds 25 megapixels. Resize it before uploading.")
            source.load()
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Unable to read this image. Upload a valid JPG, PNG, or WEBP file.") from exc


def detect_image(model, lock: Lock, image: Image.Image, *, confidence: float, iou: float,
                 image_size: int, device: int | str, class_ids: list[int]) -> dict:
    started = time.perf_counter()
    with lock:
        result = model.predict(
            source=image, conf=confidence, iou=iou, imgsz=image_size,
            device=device, classes=class_ids, verbose=False, save=False,
        )[0]
        annotated = Image.fromarray(result.plot(pil=False)[..., ::-1])
        boxes = result.boxes
        rows = []
        if boxes is not None:
            for class_id, score, xyxy in zip(
                boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.xyxy.cpu().tolist()
            ):
                rows.append({
                    "class_id": int(class_id), "class_name": result.names[int(class_id)],
                    "confidence": round(score, 6),
                    **{key: round(value, 2) for key, value in zip(("x1", "y1", "x2", "y2"), xyxy)},
                })
    table = pd.DataFrame(rows, columns=["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"])
    buffer = BytesIO()
    annotated.save(buffer, format="PNG")
    return {
        "image": annotated, "png": buffer.getvalue(), "table": table,
        "csv": table.to_csv(index=False).encode("utf-8-sig"),
        "elapsed_ms": (time.perf_counter() - started) * 1000,
    }
