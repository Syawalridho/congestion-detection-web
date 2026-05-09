from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
# BASE_DIR = folder root project: D:/car-detection

VIDEO_PATH = str(BASE_DIR / "data" / "test.mp4")
MODEL_SEG_PATH = str(BASE_DIR / "src" / "models" / "road" / "road-best2.pt")
MODEL_DET_PATH = str(BASE_DIR / "src" / "models" / "vehicle" / "car-best.pt")

RESIZE = (960, 540)

USE_ROI = True   # True = pakai ROI, False = matikan ROI

CONF_SEG = 0.30
CONF_DET = 0.40

ALPHA_ROI = 0.30
ROI_COLOR = (0, 255, 0)

TRACKER_CFG = str(BASE_DIR / "src" / "bytetrack.yaml")

ROI_INIT_FRAMES = 8
ROI_VOTE_RATIO = 0.4
ROI_MORPH_KERNEL = 7
ROI_MIN_AREA = 5000

SHOW_BINARY_MASK = True
CLASS_FILTER = None

MODE = "tracking"   # "detection" atau "tracking"

CALIB_PATH = str(BASE_DIR / "src" / "calib.npz")

H_CAMERA = 80.0
YAW_DEG = 0.0
ROLL_DEG = 0.0
PITCH_DEG = 0.0

TRIANG_MODE = "NADIR"   # nanti bisa diganti ke "GENERAL"

# =========================
# SPEED
# =========================
SHOW_SPEED = True
SPEED_SMOOTHING = 5
MAX_SPEED_KMH = 200.0
MIN_DT = 1e-6
FORCE_FPS = 30.0

# =========================
# LABEL DISPLAY CONTROL
# =========================
SHOW_LABELS = True

SHOW_TRACK_ID = True
SHOW_WORLD_POS = False
SHOW_SPEED_MPS = False
SHOW_SPEED_KMH = True

LABEL_FONT_SCALE = 0.35
LABEL_FONT_THICKNESS = 2
LABEL_COLOR = (0, 255, 255)
LABEL_OFFSET_Y = 10
LABEL_POSITION = "top"   # "top" atau "bottom"