import os

os.environ["HF_HUB_OFFLINE"] = "1"

import json
import shutil
from pathlib import Path

import pytest
import torch
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from dexter_model.episode import PixelSize
from dexter_server.config import (
    CONFIG_FILE,
    PRETRAINED_DIR,
    PROCESSOR_DIR,
    PROCESSOR_FILES,
)
from dexter_server.runner import ModelRunner
from tests.fake_runner import FakeRunner
from tests.test_serve import Running
from tests.tiny_checkpoint import HALF_STATS, build_policy, tiny_qwen_model_dir

IMAGE_PROCESSOR = {
    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
}
VIDEO_PROCESSOR = {
    **{
        key: value
        for key, value in IMAGE_PROCESSOR.items()
        if key != "image_processor_type"
    },
    "video_processor_type": "Qwen3VLVideoProcessor",
}
BASE_DTYPE = "bfloat16"
TINY_CAPTURE_SIZES = (PixelSize(240, 180),)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("tiny_model")
    pretrained = root / PRETRAINED_DIR
    policy, _ = build_policy(input_frame_stride_ms=30)
    stats = {
        key: {name: torch.tensor(values) for name, values in HALF_STATS.items()}
        for key in ("observation.state", "action")
    }
    preprocessor, _ = make_smolvla_pre_post_processors(
        config=policy.config, dataset_stats=stats
    )
    policy.save_pretrained(pretrained)
    preprocessor.save_pretrained(pretrained)
    config = json.loads((pretrained / CONFIG_FILE).read_text())
    for key in ("type", "vlm_model_name", "load_vlm_weights"):
        del config[key]
    (pretrained / CONFIG_FILE).write_text(json.dumps(config))
    processor = root / PROCESSOR_DIR
    processor.mkdir()
    tiny = Path(tiny_qwen_model_dir(("linear_attention", "full_attention") * 2))
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(tiny / name, processor / name)
    base = json.loads((tiny / CONFIG_FILE).read_text())
    for section in (base, base["text_config"], base["vision_config"]):
        section["dtype"] = BASE_DTYPE
    base["tie_word_embeddings"] = base["text_config"]["tie_word_embeddings"] = False
    (processor / CONFIG_FILE).write_text(json.dumps(base))
    (processor / "preprocessor_config.json").write_text(json.dumps(IMAGE_PROCESSOR))
    (processor / "video_preprocessor_config.json").write_text(
        json.dumps(VIDEO_PROCESSOR)
    )
    (processor / "merges.txt").write_text("#version: 0.2\n")
    (processor / "vocab.json").write_text("{}")
    assert {path.name for path in processor.iterdir()} == set(PROCESSOR_FILES)
    return root


@pytest.fixture
def runner():
    fake = FakeRunner()
    yield fake
    fake.stop()


@pytest.fixture
def running(runner):
    server = Running(runner)
    yield server
    server.stop()


@pytest.fixture(scope="session")
def tiny_runner(tiny_model) -> ModelRunner:
    return ModelRunner.load(tiny_model, "cpu", TINY_CAPTURE_SIZES)
