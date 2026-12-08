"""Centralized configuration and tunable parameters for the Huss-Huss & Anime Jutsu CV app."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Model Assets
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SOURCE_MP3_PATH = BASE_DIR / "huss.mp3"
DOMAIN_MP3_PATH = BASE_DIR / "ryouiki-tenkai.mp3"
CHIDORI_MP3_PATH = BASE_DIR / "chidori_sound.mp3"

ASSETS_DIR = BASE_DIR / "assets"
SFX_WAV_PATH = ASSETS_DIR / "huss_sfx.wav"
DOMAIN_WAV_PATH = ASSETS_DIR / "domain_sfx.wav"
CHIDORI_WAV_PATH = ASSETS_DIR / "chidori_sfx.wav"
DOMAIN_BG_IMAGE_PATH = ASSETS_DIR / "domain_bg.jpg"

MODELS_DIR = BASE_DIR / "models"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"

RECORDINGS_DIR = BASE_DIR / "recordings"
RECORD_FPS = 30.0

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
WINDOW_NAME = "Huss-Huss & Anime Jutsu 3D CV"

# ---------------------------------------------------------------------------
# Audio SFX Extraction & Dynamic Playback
# ---------------------------------------------------------------------------
SFX_SAMPLE_RATE = 44100
SFX_START_SEC = 2.25
SFX_END_SEC = 2.48
SFX_FADE_IN_MS = 5.0
SFX_FADE_OUT_MS = 15.0
SFX_GAIN = 0.92
SFX_MAX_VOICES = 8

DOMAIN_SFX_START_SEC = 1.45
DOMAIN_SFX_END_SEC = 9.10
CHIDORI_SFX_START_SEC = 0.00
CHIDORI_SFX_END_SEC = 6.20

HUSS_PITCH_STEP = 0.055
HUSS_PITCH_MAX = 1.24
AMBIENT_HUM_MAX_VOL = 0.075

# ---------------------------------------------------------------------------
# MediaPipe Tracking (Async LIVE_STREAM) & One-Euro Smoothing
# ---------------------------------------------------------------------------
USE_ASYNC_TRACKER = True
TRACKER_INFER_WIDTH = 640
POSE_RUN_EVERY_N_FRAMES = 2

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
# Interactive VFX & Particles
# ---------------------------------------------------------------------------
ORBIT_PARTICLE_COUNT = 28
HAND_TRAIL_LENGTH = 10
HAND_TRAIL_MIN_SPEED_PX = 240.0

# ---------------------------------------------------------------------------
# Anime Jutsu Thresholds
# ---------------------------------------------------------------------------
DOMAIN_TIP_DIST_MAX = 0.25
DOMAIN_V_ANGLE_MAX_DEG = 11.0
DOMAIN_HOLD_SEC = 0.22

HOLLOW_SEPARATE_FRAME_FRAC = 0.24
HOLLOW_MERGE_FRAME_FRAC = 0.16
HOLLOW_SUPERCHARGE_SEC = 2.6

CHIDORI_HOLD_SEC = 0.3

BANG_COOLDOWN_SEC = 0.35
BANG_RECOIL_VEL_RATIO = 2.0
BANG_THUMB_DROP_RATIO = 0.44
JUTSU_SUPPRESS_HOLO_COOLDOWN_SEC = 0.35

# ---------------------------------------------------------------------------
# Color Themes (OpenCV BGR, cycled with [C])
# ---------------------------------------------------------------------------
COLOR_THEMES = [
    {
        "name": "Cyber Cyan-Purple",
        "rect_left": (255, 240, 0),
        "rect_mid": (255, 95, 90),
        "rect_right": (255, 65, 215),
        "rect_accent": (255, 160, 110),
        "sphere": (255, 70, 185),
        "sphere_hl": (255, 195, 245),
        "left_hand": (255, 235, 0),
        "right_hand": (210, 90, 255),
    },
    {
        "name": "Solar Gold-Magenta",
        "rect_left": (0, 220, 255),
        "rect_mid": (40, 110, 255),
        "rect_right": (210, 45, 255),
        "rect_accent": (80, 175, 255),
        "sphere": (120, 75, 255),
        "sphere_hl": (210, 235, 255),
        "left_hand": (0, 215, 255),
        "right_hand": (215, 65, 255),
    },
    {
        "name": "Emerald Matrix",
        "rect_left": (230, 255, 60),
        "rect_mid": (90, 255, 90),
        "rect_right": (40, 220, 170),
        "rect_accent": (130, 255, 110),
        "sphere": (65, 255, 85),
        "sphere_hl": (210, 255, 220),
        "left_hand": (230, 255, 80),
        "right_hand": (65, 255, 120),
    },
    {
        "name": "Crimson Inferno",
        "rect_left": (0, 170, 255),
        "rect_mid": (35, 60, 255),
        "rect_right": (130, 25, 245),
        "rect_accent": (50, 110, 255),
        "sphere": (45, 45, 255),
        "sphere_hl": (195, 215, 255),
        "left_hand": (0, 190, 255),
        "right_hand": (60, 55, 255),
    },
]

# Default color aliases for backwards compatibility
RECT_GRAD_LEFT_BGR = COLOR_THEMES[0]["rect_left"]
RECT_GRAD_MID_BGR = COLOR_THEMES[0]["rect_mid"]
RECT_GRAD_RIGHT_BGR = COLOR_THEMES[0]["rect_right"]
COLOR_CUBE_BGR = COLOR_THEMES[0]["rect_accent"]
COLOR_SPHERE_BGR = COLOR_THEMES[0]["sphere"]
COLOR_SPHERE_HIGHLIGHT_BGR = COLOR_THEMES[0]["sphere_hl"]
COLOR_LEFT_HAND_BGR = COLOR_THEMES[0]["left_hand"]
COLOR_RIGHT_HAND_BGR = COLOR_THEMES[0]["right_hand"]
COLOR_FINGERTIP_BGR = (60, 60, 255)

# ---------------------------------------------------------------------------
# 3D Wireframe Renderer & Elastic Physics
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
