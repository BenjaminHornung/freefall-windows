"""CPU-only tests for the portable fixture path of ``ground-bench``.

The benchmark screenshots are captures of a real demo UI and never lived in the
checkout, so the directory has to come from the environment or from the
checkout itself - never from a hardcoded user profile. Nothing here loads a
grounding model: the missing-fixture check runs before the runner is built.
"""

from pathlib import Path

import pytest

from dexter_server import ground_bench


def test_the_default_is_the_fixtures_folder_of_the_checkout(monkeypatch):
    monkeypatch.delenv(ground_bench.FIXTURES_VARIABLE, raising=False)
    default = ground_bench.default_fixtures_dir()
    checkout = Path(ground_bench.__file__).resolve().parents[2]
    assert default == checkout / "tests" / "fixtures" / "ground"
    assert default == ground_bench.SCREENSHOT_DIR


def test_the_environment_variable_wins(monkeypatch, tmp_path):
    monkeypatch.setenv(ground_bench.FIXTURES_VARIABLE, str(tmp_path))
    assert ground_bench.default_fixtures_dir() == tmp_path


def test_the_environment_variable_is_expanded(monkeypatch):
    monkeypatch.setenv(ground_bench.FIXTURES_VARIABLE, "~/ground-shots")
    assert ground_bench.default_fixtures_dir() == Path.home() / "ground-shots"


def test_a_blank_environment_variable_falls_back(monkeypatch):
    monkeypatch.setenv(ground_bench.FIXTURES_VARIABLE, "   ")
    assert ground_bench.default_fixtures_dir() == ground_bench.SCREENSHOT_DIR


def test_a_missing_fixture_names_the_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ground_bench.FIXTURES_VARIABLE, str(tmp_path))
    with pytest.raises(FileNotFoundError) as caught:
        ground_bench.run_ground_bench(fixtures_dir=None)
    message = str(caught.value)
    assert "fixtures missing" in message
    assert str(tmp_path) in message
    assert ground_bench.FIXTURES_VARIABLE in message


def test_the_command_line_takes_a_fixtures_dir(tmp_path):
    with pytest.raises(FileNotFoundError) as caught:
        ground_bench.run_ground_bench(fixtures_dir=tmp_path)
    assert str(tmp_path) in str(caught.value)
