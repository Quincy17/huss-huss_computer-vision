"""Centralized configuration and tunable parameters for the Huss-Huss CV app."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Model Assets
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SOURCE_MP3_PATH = BASE_DIR / "huss.mp3"

ASSETS_DIR = BASE_DIR / "assets"
SFX_WAV_PATH = ASSETS_DIR / "huss_sfx.wav"

MODELS_DIR = BASE_DIR / "models"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# ---------------------------------------------------------------------------
# Camera & Display
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_NAME = "Huss-Huss & 3D Hologram CV"

# ---------------------------------------------------------------------------
# Audio SFX Extraction & Playback
# ---------------------------------------------------------------------------
SFX_SAMPLE_RATE = 44100
SFX_START_SEC = 2.25
SFX_END_SEC = 2.48
SFX_FADE_IN_MS = 5.0
SFX_FADE_OUT_MS = 15.0
SFX_GAIN = 0.92
SFX_MAX_VOICES = 6

# ---------------------------------------------------------------------------
# MediaPipe Tracking & One-Euro Smoothing
# ---------------------------------------------------------------------------
TRACKER_INFER_WIDTH = 640
POSE_RUN_EVERY_N_FRAMES = 3

HAND_MIN_DETECTION_CONF = 0.30
HAND_MIN_PRESENCE_CONF = 0.30
HAND_MIN_TRACKING_CONF = 0.28

POSE_MIN_DETECTION_CONF = 0.5
POSE_MIN_PRESENCE_CONF = 0.5
POSE_MIN_TRACKING_CONF = 0.5

ONE_EURO_MIN_CUTOFF = 1.8
ONE_EURO_BETA = 0.08
ONE_EURO_D_CUTOFF = 1.0

# ---------------------------------------------------------------------------
# "Huss" Cross-Body Swipe Detection
# ---------------------------------------------------------------------------
HUSS_HISTORY_SEC = 0.25
HUSS_HOME_MARGIN = 0.18
HUSS_CROSS_MARGIN = 0.04
HUSS_REARM_MARGIN = 0.02
HUSS_REARM_REBOUND = 0.10
HUSS_MIN_VEL_X = 0.70
HUSS_MIN_DISP_X = 0.16
HUSS_COOLDOWN_SEC = 0.10
HUSS_Y_MIN_NORM = 0.04
HUSS_Y_MAX_NORM = 0.92
HUSS_SUPPRESS_3D_SEC = 0.32

# ---------------------------------------------------------------------------
# Subtitle & Swipe Slash FX
# ---------------------------------------------------------------------------
SUBTITLE_COMBO_WINDOW_SEC = 1.15
SUBTITLE_MAX_WORDS = 3
SUBTITLE_HOLD_SEC = 0.55
SUBTITLE_FADE_SEC = 0.28
SUBTITLE_POP_SEC = 0.08
SLASH_DURATION_SEC = 0.22

# ---------------------------------------------------------------------------
# 3D Gesture & Smooth Morph Controller
# ---------------------------------------------------------------------------
PINCH_ENTER_RATIO = 0.36
PINCH_EXIT_RATIO = 0.55
PINCH_CONFIRM_FRAMES = 2
PINCH_OPEN_DELTA_MAX = 0.78
PINCH_SPREAD_MAX_DELTA_PX = 210.0
SPHERE_MIN_RADIUS_PX = 20.0
SPHERE_MAX_RADIUS_PX = 200.0
OPEN_PALM_EXIT_HOLD_SEC = 0.24

HANDS_CLOSE_RATIO = 2.45
HANDS_CLOSE_FRAME_FRAC = 0.26
HANDS_CLOSE_HOLD_SEC = 0.03
RECT_ASPECT_RATIO = 0.42

HOLO_GRACE_PERIOD_SEC = 0.30
MORPH_SPEED = 7.0
VISIBILITY_IN_SPEED = 11.0
VISIBILITY_OUT_SPEED = 8.0

SPHERE_AUTO_SPIN_RAD_PER_SEC = 0.85

# ---------------------------------------------------------------------------
# Colors (OpenCV BGR)
# ---------------------------------------------------------------------------
RECT_GRAD_LEFT_BGR = (255, 240, 0)           # Electric Cyan (#00F0FF)
RECT_GRAD_MID_BGR = (255, 95, 90)            # Vibrant Indigo-Blue (#5A5FFF)
RECT_GRAD_RIGHT_BGR = (255, 65, 215)         # Neon Magenta-Purple (#D741FF)

COLOR_CUBE_BGR = (255, 160, 110)             # Blended rect accent for HUD/morph
COLOR_SPHERE_BGR = (255, 70, 185)            # Vibrant Neon Purple (#B946FF)
COLOR_SPHERE_HIGHLIGHT_BGR = (255, 195, 245) # Bright Lavender-White Highlight (#F5C3FF)
COLOR_LEFT_HAND_BGR = (255, 235, 0)          # Cyan skeleton
COLOR_RIGHT_HAND_BGR = (210, 90, 255)        # Neon Purple-Pink skeleton
COLOR_FINGERTIP_BGR = (60, 60, 255)          # Red fingertip dots

# ---------------------------------------------------------------------------
# 3D Wireframe Renderer
# ---------------------------------------------------------------------------
MESH_SUBDIVISIONS = 8
RECT_GRID_U = 12
RECT_GRID_V = 6
ELASTIC_SPRING_K = 140.0
ELASTIC_SPRING_DAMP = 14.5
ELASTIC_MAX_LAG_WORLD = 95.0
ELASTIC_BASE_ARCH_RATIO = 0.28
ELASTIC_COMPRESS_ARCH_BOOST = 0.36
ELASTIC_WAIST_MAX = 0.18
ELASTIC_MAX_TWIST_RAD = 0.65

FOV_FOCAL_FACTOR = 1.15
CAMERA_Z_OFFSET = 750.0
BLOOM_SIGMA = 7.0
BLOOM_STRENGTH = 0.85
FILL_ALPHA = 0.14
