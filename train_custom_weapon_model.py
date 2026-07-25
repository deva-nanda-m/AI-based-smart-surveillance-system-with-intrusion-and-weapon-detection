"""
train_custom_weapon_model.py
──────────────────────────────────────────────────────────────────────────────
Fine-tunes YOLOv8n on a weapons dataset fetched from Roboflow Universe.
Requires a (free) Roboflow API key: https://app.roboflow.com

Usage:
    pip install roboflow
    python train_custom_weapon_model.py --api-key YOUR_ROBOFLOW_KEY
──────────────────────────────────────────────────────────────────────────────
"""
import argparse
import os
import shutil

from config.settings import WEAPONS_MODEL_DIR, YOLO_WEAPON_MODEL
from utils.logger import get_logger

log = get_logger("weapon_train")


def train(api_key: str, epochs: int = 30, imgsz: int = 640):
    try:
        from roboflow import Roboflow
        from ultralytics import YOLO
    except ImportError:
        log.error("Run: pip install roboflow ultralytics")
        return

    log.info("Downloading weapon dataset from Roboflow …")
    rf = Roboflow(api_key=api_key)
    # Public Roboflow-100 pistol+rifle dataset
    project = rf.workspace("roboflow-100").project("pistols-and-rifles-detection")
    dataset  = project.version(1).download("yolov8")

    log.info(f"Dataset downloaded to: {dataset.location}")
    data_yaml = os.path.join(dataset.location, "data.yaml")

    log.info(f"Fine-tuning YOLOv8n for {epochs} epochs …")
    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        device=0,          # GPU 0 (RTX 2050)
        batch=16,
        patience=10,
        project=WEAPONS_MODEL_DIR,
        name="weapon_train",
        exist_ok=True,
    )

    best_weights = os.path.join(WEAPONS_MODEL_DIR, "weapon_train", "weights", "best.pt")
    if os.path.exists(best_weights):
        shutil.copy(best_weights, YOLO_WEAPON_MODEL)
        log.info(f"Best weights copied to {YOLO_WEAPON_MODEL}")
    else:
        log.warning(f"Weights not found at {best_weights}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--api-key", required=True)
    p.add_argument("--epochs",  type=int, default=30)
    p.add_argument("--imgsz",   type=int, default=640)
    args = p.parse_args()
    train(args.api_key, args.epochs, args.imgsz)
