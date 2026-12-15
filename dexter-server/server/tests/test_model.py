import asyncio
import copy
import io
import json
import sys
from pathlib import Path

import huggingface_hub.constants as hub
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import PreTrainedModel

from dexter_model.episode import decode_jpeg_chw
from dexter_server import runner as model_dir
from dexter_server.config import (
    CAPTURE_SIZES,
    MODEL_REPO,
    PRETRAINED_DIR,
    PRETRAINED_FILES,
    PROCESSOR_DIR,
    WEIGHTS_FILE,
)
from dexter_server.runner import (
    Fire,
    ModelDirError,
    ModelRunner,
    download_model_dir,
    loadable_checkpoint,
    require_dexter_config,
    require_model_dir,
)
from tests.conftest import TINY_CAPTURE_SIZES
from tests.support import PARITY_FIXTURES, load_parity_fire

TIMES = [0.0, 0.034, 0.066]
TINY_SIZE = (240, 180)
LOAD_SCRIPT = Path(__file__).parent / "load_offline.py"


def jpeg(seed: int = 0, size: tuple[int, int] = TINY_SIZE) -> bytes:
    rng = np.random.default_rng(seed)
    buffer = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(
        buffer, format="JPEG", quality=90
    )
    return buffer.getvalue()


def make_fire(seed: int = 0, **changes) -> Fire:
    values = {
        "jpegs": [jpeg(seed + 10), jpeg(seed)],
        "states": [
            [0.2 + 0.1 * row + 0.05 * seed, 0.6, 0.0, 0.0, 0.0] for row in range(3)
        ],
        "times": TIMES,
        "instruction_start": TIMES[seed],
        "task": f"Click {seed}",
    }
    return Fire(**(values | changes))


def fire(tiny_runner: ModelRunner, item: Fire):
    return asyncio.run(tiny_runner.fire(item))


def test_a_fire_gives_one_chunk_a_pointer_and_a_task_status(tiny_runner):
    result = fire(tiny_runner, make_fire())
    checkpoint = tiny_runner.checkpoint
    assert result.actions.shape == (checkpoint.chunk_size, checkpoint.action_dim)
    assert len(result.pointer_xy) == 2
    assert len(result.task_status) == 3
    assert np.isfinite(result.actions).all()
    assert np.isfinite(result.pointer_xy).all()
    assert np.isfinite(result.task_status).all()




def test_another_instruction_gives_other_rows(tiny_runner):
    assert not np.array_equal(
        fire(tiny_runner, make_fire(0)).actions, fire(tiny_runner, make_fire(2)).actions
    )






def test_a_non_finite_chunk_is_refused(tiny_runner, monkeypatch):
    original = tiny_runner.backend.run_prepared

    def poisoned(batch):
        actions, timings, raw, pointer, status = original(batch)
        return (
            actions,
            timings,
            [np.full_like(row, np.nan) for row in raw],
            pointer,
            status,
        )

    monkeypatch.setattr(tiny_runner.backend, "run_prepared", poisoned)
    with pytest.raises(ValueError, match="non-finite"):
        fire(tiny_runner, make_fire())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"jpegs": [b"no jpeg"] * 2}, "JPEG|decode|image"),
        ({"jpegs": [jpeg(size=(480, 90))] * 2}, "is not served; have"),
        ({"jpegs": [jpeg()]}, "1 frames, the model reads 2"),
        ({"jpegs": [jpeg()] * 3}, "3 frames, the model reads 2"),
        ({"states": [[0.0] * 5] * 2}, "the model reads"),
    ],
)
def test_a_fire_the_model_cannot_run_is_refused(tiny_runner, changes, message):
    with pytest.raises(Exception, match=message):
        fire(tiny_runner, make_fire(**changes))






def test_the_server_config_is_the_checkpoint_config(tiny_runner):
    checkpoint = tiny_runner.checkpoint
    config = tiny_runner.model_config
    assert (
        checkpoint.chunk_size,
        checkpoint.action_dim,
        checkpoint.action_offset,
        checkpoint.control_hz,
    ) == (
        config.chunk_size,
        config.action_dim,
        config.action_offset,
        config.control_hz,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("enable_pointer_head", False),
        ("enable_task_status_head", False),
        ("fovea_crop_px", None),
        ("action_dim", 6),
        ("input_frame_stride_ms", 0),
    ],
)
def test_a_config_that_is_not_dexter_is_refused(tiny_runner, field, value):
    config = copy.copy(tiny_runner.model_config)
    setattr(config, field, value)
    with pytest.raises(ValueError, match=field):
        require_dexter_config(config)


def files_of(root: Path) -> set[str]:
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}


def test_a_model_dir_with_every_file_is_accepted(tiny_model):
    assert require_model_dir(tiny_model) == tiny_model


def test_a_folder_that_is_not_a_model_dir_fails_naming_what_is_missing(tmp_path):
    with pytest.raises(ModelDirError, match="model.safetensors"):
        require_model_dir(tmp_path)


def test_the_download_asks_the_hub_for_dexter_only_and_returns_its_folder(
    tiny_model, monkeypatch
):
    requested = []

    def stub(**kwargs):
        requested.append(kwargs)
        return str(tiny_model)

    monkeypatch.setattr(model_dir, "snapshot_download", stub)
    assert download_model_dir() == tiny_model
    assert requested == [{"repo_id": "SteelmanLabs/Dexter-1-0.8B"}]
    assert MODEL_REPO == "SteelmanLabs/Dexter-1-0.8B"


def test_the_loadable_checkpoint_names_the_processor_by_its_absolute_path(tiny_model):
    with loadable_checkpoint(tiny_model) as root:
        config = json.loads((root / PRETRAINED_DIR / "config.json").read_text())
        assert Path(config["vlm_model_name"]) == (tiny_model / PROCESSOR_DIR).resolve()
        assert config["load_vlm_weights"] is False
        assert all(
            (root / PRETRAINED_DIR / name).is_file() for name in PRETRAINED_FILES
        )
    assert not root.exists()


def test_a_loadable_checkpoint_does_not_change_the_model_dir(tiny_model):
    before = {
        name: (tiny_model / name).stat().st_mtime_ns for name in files_of(tiny_model)
    }
    with loadable_checkpoint(tiny_model):
        pass
    assert before == {
        name: (tiny_model / name).stat().st_mtime_ns for name in files_of(tiny_model)
    }


@pytest.mark.parametrize("refused", [(), ("symlink_to",), ("symlink_to", "hardlink_to")])
def test_a_loadable_checkpoint_holds_the_weights_however_it_may_place_them(tiny_model, monkeypatch, refused):
    def refuse(self, target):
        raise OSError(1314, "A required privilege is not held by the client")

    for name in refused:
        monkeypatch.setattr(Path, name, refuse)
    with loadable_checkpoint(tiny_model) as root:
        for name in set(PRETRAINED_FILES) - {"config.json"}:
            assert (root / PRETRAINED_DIR / name).read_bytes() == (tiny_model / PRETRAINED_DIR / name).read_bytes()
    assert not root.exists()


def test_a_loaded_policy_holds_the_weights_of_the_checkpoint_and_no_other(tiny_model, tiny_runner):
    saved = load_file(tiny_model / PRETRAINED_DIR / WEIGHTS_FILE)
    loaded = tiny_runner.backend.policy.state_dict()
    assert loaded.keys() == saved.keys()
    differing = [name for name, tensor in saved.items() if not torch.equal(loaded[name], tensor.to(loaded[name]))]
    assert differing == []


def test_loading_draws_no_random_weights(tiny_model, monkeypatch):
    drawn = []
    monkeypatch.setattr(PreTrainedModel, "init_weights", lambda self: drawn.append(type(self).__name__))
    ModelRunner.load(tiny_model, "cpu", TINY_CAPTURE_SIZES)
    assert drawn == []


MAC = pytest.mark.skipif(sys.platform != "darwin", reason="MLX runs on Apple Silicon")


@pytest.fixture(scope="module")
def mlx_runner(tiny_model):
    mx = pytest.importorskip("mlx.core")
    from dexter_server.mlx_runner import MlxRunner  # noqa: PLC0415

    return MlxRunner.load(tiny_model, mx.float32, TINY_CAPTURE_SIZES)


@pytest.fixture(scope="module")
def fp32_runner(tiny_model):
    loaded = ModelRunner.load(tiny_model, "cpu", TINY_CAPTURE_SIZES)
    policy = loaded.backend.policy
    policy.float()
    policy.load_state_dict(
        load_file(str(tiny_model / PRETRAINED_DIR / WEIGHTS_FILE)), strict=True
    )
    return loaded


@pytest.mark.slow
@MAC
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_mlx_fire_in_fp32_matches_the_torch_fire_in_fp32(
    mlx_runner, fp32_runner, seed
):
    item = make_fire(seed)
    torch_result = asyncio.run(fp32_runner.fire(item))
    mlx_result = asyncio.run(mlx_runner.fire(item))
    np.testing.assert_allclose(
        mlx_result.pointer_xy, torch_result.pointer_xy, atol=1e-5
    )
    np.testing.assert_allclose(
        mlx_result.task_status, torch_result.task_status, atol=1e-5
    )
    np.testing.assert_allclose(mlx_result.actions, torch_result.actions, atol=1e-5)


@pytest.mark.slow
@MAC
def test_the_mlx_runner_serves_the_torch_runner_config(mlx_runner, tiny_runner):
    assert (mlx_runner.checkpoint, mlx_runner.served) == (
        tiny_runner.checkpoint,
        tiny_runner.served,
    )






@pytest.mark.slow
@MAC
def test_a_layout_that_is_not_plain_causal_is_refused(mlx_runner, monkeypatch):
    from dexter_server import mlx_runner as mlx_runner_module  # noqa: PLC0415

    build = mlx_runner_module.build_batch_layout

    def padded(*args):
        layout = build(*args)
        layout.pad_masks[..., -1] = False
        return layout

    monkeypatch.setattr(mlx_runner_module, "build_batch_layout", padded)
    with pytest.raises(ValueError, match="causal"):
        asyncio.run(mlx_runner.fire(make_fire()))


POINTER_PX = 2.0
EXPECTED = json.loads((PARITY_FIXTURES / "results_mlx.json").read_text())


@pytest.fixture(scope="module")
def published_mlx():
    mx = pytest.importorskip("mlx.core")
    from dexter_server.mlx_runner import MlxRunner  # noqa: PLC0415

    hub.HF_HUB_OFFLINE = False
    return MlxRunner.load(download_model_dir(), mx.bfloat16, CAPTURE_SIZES)


@pytest.mark.slow
@MAC
@pytest.mark.parametrize(
    "index", range(len(EXPECTED)), ids=[want["instruction"] for want in EXPECTED]
)
def test_an_mlx_bf16_fire_of_the_published_model_acts_as_its_recorded_run(
    published_mlx, index
):
    want = EXPECTED[index]
    fire = load_parity_fire(index)
    got = asyncio.run(published_mlx.fire(fire))
    _, height, width = decode_jpeg_chw(fire.jpegs[-1]).shape
    gap = np.abs(np.asarray(got.pointer_xy) - np.asarray(want["pointer_xy"])) * (
        width,
        height,
    )
    assert gap.max() <= POINTER_PX
    assert np.argmax(got.task_status) == np.argmax(want["task_status"])
    np.testing.assert_array_equal(
        np.asarray(got.actions)[:, 2:], np.asarray(want["actions"])[:, 2:]
    )

