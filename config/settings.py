"""
config/settings.py
Loads all environment variables and exposes them as typed constants.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Telegram ──────────────────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID: str   = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Detection thresholds ──────────────────────────────────────────────────────
LOITERING_TIME_THRESHOLD: float  = float(os.getenv("LOITERING_TIME_THRESHOLD", 12))
CONFIDENCE_THRESHOLD: float      = float(os.getenv("CONFIDENCE_THRESHOLD", 0.55))
FACE_RECOGNITION_THRESHOLD: float= float(os.getenv("FACE_RECOGNITION_THRESHOLD", 70))
WEAPON_CONFIDENCE_THRESHOLD: float= float(os.getenv("WEAPON_CONFIDENCE_THRESHOLD", 0.50))

# ── Video source ──────────────────────────────────────────────────────────────
_src = os.getenv("VIDEO_SOURCE", "0")
VIDEO_SOURCE = int(_src) if _src.isdigit() else _src

# ── GPU ───────────────────────────────────────────────────────────────────────
USE_GPU: bool = os.getenv("USE_GPU", "True").lower() == "true"

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWN_FACES_DIR   = os.path.join(BASE_DIR, "known_faces")
CAPTURED_DIR      = os.path.join(BASE_DIR, "captured_faces")
ALERTS_DIR        = os.path.join(BASE_DIR, "alerts")
LOGS_DIR          = os.path.join(BASE_DIR, "logs")
MODELS_DIR        = os.path.join(BASE_DIR, "models")
WEAPONS_MODEL_DIR = os.path.join(BASE_DIR, "weapons_model")

LBPH_MODEL_PATH   = os.path.join(MODELS_DIR, "lbph_face_model.xml")
SVM_MODEL_PATH    = os.path.join(MODELS_DIR, "svm_classifier.pkl")
LABEL_MAP_PATH    = os.path.join(MODELS_DIR, "label_map.pkl")
YOLO_PERSON_MODEL = os.path.join(MODELS_DIR, "yolov8n.pt")          # auto-downloaded
YOLO_WEAPON_MODEL = os.path.join(WEAPONS_MODEL_DIR, "weapon.pt")

for _d in [KNOWN_FACES_DIR, CAPTURED_DIR, ALERTS_DIR, LOGS_DIR, MODELS_DIR, WEAPONS_MODEL_DIR]:
    os.makedirs(_d, exist_ok=True)
