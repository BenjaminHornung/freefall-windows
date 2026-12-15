import io
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from dexter_model.episode import GridSpec, ServedGrids
from dexter_server.runner import Fire, ServerConfig

CHECKPOINT = ServerConfig(
    n_history_cursor_states=60,
    input_frame_stride_ms=200,
    chunk_size=4,
    history_stride=1,
    action_offset=2,
    control_hz=30,
    action_dim=5,
    click_hold_ms=50,
)
SERVED = ServedGrids(GridSpec(32, 65536, 518400), ((960, 512), (896, 544)))
JPEG_QUALITY = 90
PARITY_FIXTURES = Path(__file__).parent / "fixtures" / "parity"


def checkpoint(**changes) -> ServerConfig:
    return replace(CHECKPOINT, **changes)


def jpeg(shade: int = 0, hw: tuple[int, int] = (64, 96)) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((*hw, 3), shade, dtype=np.uint8)).save(
        buffer, format="JPEG", quality=JPEG_QUALITY
    )
    return buffer.getvalue()


def load_parity_fire(index: int) -> Fire:
    raw = np.load(PARITY_FIXTURES / f"fire_{index}.npz", allow_pickle=True)
    return Fire(
        list(raw["JPEGS"][0]),
        raw["STATES"][0].tolist(),
        raw["OBS_TIMES"][0].tolist(),
        float(raw["INSTRUCTION_START"][0, 0]),
        raw["TASK"][0, 0].decode(),
    )
