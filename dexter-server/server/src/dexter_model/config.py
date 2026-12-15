SOURCE_SCREEN_WH = "observation.source_screen_wh"
TASK_STATUS = "task_status"
STEP_GESTURE = "step_gesture"

MIN_STEP_ROWS = 4
STEP_ACTION_DIM = 5
TIME_EPS_S = 1e-3
ACTION_BATCH_NDIM = 3
CURSOR_DIM = 2

IMAGE_NDIM = 3
IMAGE_CHANNELS = 3
IMAGE_KEY = "observation.images.front"
FOVEA_KEY = "fovea"
FOVEA_BOX_KEY = "fovea_box"
FOVEA_KEYS = (FOVEA_KEY, FOVEA_BOX_KEY)

DEFAULT_CLICK_HOLD_MS = 100
VISION_TEMPORAL_PATCH_FRAMES = 2

IDENTITY_ACTION_NORM = 0.5
PREPROCESSOR_FILENAME = "policy_preprocessor_step_5_normalizer_processor.safetensors"
STAT_SUFFIXES: tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "max",
    "q01",
    "q10",
    "q50",
    "q90",
    "q99",
    "count",
)
PROMPT_TENSORS = ["input_ids", "attention_mask"]

BATCH_NDIM = 2
SECOND_PRESS_ROW = MIN_STEP_ROWS - 2
POINTER_DIM = 2
HEATMAP_NEIGHBOURHOOD_PATCHES = 1.5
DEFAULT_MAX_IMAGE_PIXELS = 1920 * 1080

NATIVE_FRAMES_BTCHW_NDIM = 5
NATIVE_FRAMES_TCHW_NDIM = NATIVE_FRAMES_BTCHW_NDIM - 1
MROPE_POSITION_NDIM = 3
PREFIX_LAYOUT = 2
STATE_WITHOUT_HISTORY_NDIM = 2
TIMESTAMP_FORMAT = "<{:.2f} seconds>"
STATE_HISTORY_BKD_NDIM = 3
HOST_FIELDS = ("prompt_lengths",)
FLAT_POSITION_BL_NDIM = 2
TEXT_AND_MROPE_ROWS = 4
VLM_PREFIX = "model.vlm_with_expert.vlm."
