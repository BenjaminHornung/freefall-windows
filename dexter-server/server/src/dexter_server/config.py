from dexter_model.episode import PixelSize, TaskStatus
from dexter_model.inference import PREPROCESSOR_FILENAME
from dexter_model.prefix import Segment
from vla_protocol import messages as thin

MODEL_REPO = "SteelmanLabs/Dexter-1-0.8B"
PRETRAINED_DIR = "pretrained_model"
PROCESSOR_DIR = "processor"
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
PRETRAINED_FILES = (CONFIG_FILE, WEIGHTS_FILE, PREPROCESSOR_FILENAME)
PROCESSOR_FILES = (
    "chat_template.jinja",
    CONFIG_FILE,
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)
CAPTURE_SIZES = (
    PixelSize(1366, 768),
    PixelSize(1280, 800),
    PixelSize(1512, 982),
    PixelSize(1024, 768),
)
HEAD_PREFIX = "model."
HEAD_MODULES = ("pointer_head.", "task_status_head.", "step_expert.", "head_tokens.")
SEGMENTS = {segment.name: int(segment) for segment in Segment}
MODEL_NAME = "dexter-1-0.8b"
PLAY_NUMBERS = thin.PlayNumbers(0.5, 0.0, 0.5, 1.0)
COMPLETE_THRESHOLD = 0.9
IMPOSSIBLE_THRESHOLD = 0.9
IMAGES_PER_REQUEST = 1
PROBE_SESSION = "probe"
REFUSED = 4400
MODEL_FAILED = 1011
NO_TASK_YET = "no instruction yet"
PROBE_INSTRUCTION = "Move the cursor to the center of the screen."
STEP_STATUSES = {
    None: thin.StepStatus.NONE,
    TaskStatus.COMPLETE: thin.StepStatus.COMPLETE,
    TaskStatus.IMPOSSIBLE: thin.StepStatus.IMPOSSIBLE,
}
PROMPT_DEVICE = "pc"
WEBSOCKET_ROUTE = "/ws"
WRONG_KEY = 4401
NOT_FOUND = 4404
SESSION_OVER = 4410
BUSY = 1008
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024
PING_S = 20.0
CLOSE_TIMEOUT_S = 2.0
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
KEY_VARIABLE = "DEXTER_SERVER_KEY"
MLX_DEVICE = "mlx"
DEXTER_LANE = "dexter"
DEXTER_MODEL = "dexter"
GROUND_LANE = "ground"
LANES = (DEXTER_LANE, GROUND_LANE)
DEFAULT_LANES = ",".join(LANES)
AUTO_GROUND_MODEL = "auto"
HOLO_MODEL = "holo-0.8b"
DEIXIS_MODEL = "deixis-0.8b"
DEIXIS_ALIASES = (DEIXIS_MODEL, "deixis")
GUI_OWL_MODEL = "gui-owl-1.5-2b"
GUI_OWL_ALIASES = (GUI_OWL_MODEL, "gui-owl")
GROUND_MODELS = (AUTO_GROUND_MODEL, DEIXIS_MODEL, GUI_OWL_MODEL, HOLO_MODEL)
DEFAULT_GROUND_MODEL = AUTO_GROUND_MODEL
GROUND_QUANTIZE_MODES = ("none", "int8")
DEFAULT_GROUND_QUANTIZE = GROUND_QUANTIZE_MODES[0]
HTTP_PORT = 8771
HTTP_HOST = "127.0.0.1"
GROUND_ROUTE = "/v1/ground"
HEALTH_ROUTE = "/v1/health"
RETRY_AFTER_S = 1
VRAM_CAP_VARIABLE = "DEXTER_VRAM_CAP_MB"
