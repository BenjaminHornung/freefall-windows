"""Tests for `freefall install-mcp` config updates and doctor lane checks."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

import freefall.cli as cli
from freefall.cli import main
from freefall.config import Config
from freefall.mcp.installer import (
    InstallOptions,
    InstallerError,
    build_env,
    install_mcp,
    resolve_freefall_command,
)


@pytest.mark.parametrize("client", ["claude", "project"])
def test_json_install_preserves_servers_backs_up_and_dry_run_writes_nothing(
    client, tmp_path, capsys
):
    config_path = tmp_path / f"{client}.json"
    original_payload = {
        "theme": "dark",
        "numStartups": 4,
        "mcpServers": {
            "github": {
                "command": "gh-mcp",
                "args": ["serve"],
                "env": {"GITHUB_TOKEN": "fixture-secret-value"},
            },
            "freefall": {
                "command": "C:/old/freefall.exe",
                "args": ["old"],
                "env": {"OLD_FLAG": "1"},
            },
        },
    }
    original_text = json.dumps(original_payload, indent=4) + "\n"
    config_path.write_text(original_text, encoding="utf-8")

    args = [
        "install-mcp",
        "--client",
        client,
        "--target-path",
        str(config_path),
        "--approval-mode",
        "auto",
        "--microplanner-url",
        "http://127.0.0.1:8082",
        "--ground-url",
        "http://127.0.0.1:8771",
        "--tts",
        "local:sapi",
        "--lang",
        "en",
    ]
    assert main(args) == 0
    install_output = capsys.readouterr().out
    assert "updated" in install_output
    assert "fixture-secret-value" not in install_output

    updated = json.loads(config_path.read_text(encoding="utf-8"))
    assert updated["theme"] == "dark"
    assert updated["numStartups"] == 4
    assert updated["mcpServers"]["github"] == original_payload["mcpServers"]["github"]
    entry = updated["mcpServers"]["freefall"]
    assert entry["command"] == resolve_freefall_command()
    assert entry["args"] == ["mcp"]
    assert entry["env"] == {
        "FREEFALL_DECIDER": "local",
        "FREEFALL_POINTER": "auto",
        "FREEFALL_APPROVAL_MODE": "auto",
        "FREEFALL_MICROPLANNER_URL": "http://127.0.0.1:8082",
        "FREEFALL_GROUND_URL": "http://127.0.0.1:8771",
        "FREEFALL_TTS": "local:sapi",
        "FREEFALL_VOICE_LANG": "en",
    }
    backup = config_path.with_name(config_path.name + ".bak")
    assert backup.read_text(encoding="utf-8") == original_text

    # Re-running with the same options is a no-op and keeps the original backup.
    assert main(args) == 0
    assert "unchanged" in capsys.readouterr().out
    assert json.loads(config_path.read_text(encoding="utf-8")) == updated
    assert backup.read_text(encoding="utf-8") == original_text

    # Dry-run on an existing config prints the planned entry without writing.
    before_dry = config_path.read_bytes()
    backup_before_dry = backup.read_bytes()
    dry_args = [
        "install-mcp",
        "--client",
        client,
        "--target-path",
        str(config_path),
        "--approval-mode",
        "per-task",
        "--dry-run",
    ]
    assert main(dry_args) == 0
    dry_output = capsys.readouterr().out
    assert "dry-run" in dry_output and "would update" in dry_output
    assert '"freefall"' in dry_output and "per-task" in dry_output
    assert "fixture-secret-value" not in dry_output
    assert config_path.read_bytes() == before_dry
    assert backup.read_bytes() == backup_before_dry

    # Dry-run on a missing config creates neither the file nor its parent.
    missing_path = tmp_path / "missing" / ".mcp.json"
    assert main([
        "install-mcp",
        "--client",
        "project",
        "--target-path",
        str(missing_path),
        "--dry-run",
    ]) == 0
    missing_output = capsys.readouterr().out
    assert "would create" in missing_output and '"freefall"' in missing_output
    assert not missing_path.exists()
    assert not missing_path.parent.exists()


def test_codex_toml_update_preserves_comments_providers_and_is_idempotent(
    tmp_path, capsys
):
    config_path = tmp_path / "config.toml"
    original_text = (
        "# Codex user config - keep this comment\n"
        'model = "gpt-5"\n'
        'approval_policy = "on-request"\n'
        "\n"
        "[model_providers.local]\n"
        "# Provider comment must remain\n"
        'name = "Local"\n'
        'base_url = "http://localhost:8080/v1"\n'
        "\n"
        "[mcp_servers.other]\n"
        "# Another MCP server comment\n"
        'command = "other-mcp"\n'
        'args = ["serve", "--flag"]\n'
        "\n"
        "[mcp_servers.other.env]\n"
        'SECRET_TOKEN = "fixture-secret-value"\n'
        "\n"
        "[mcp_servers.freefall]\n"
        'command = "C:\\\\old\\\\freefall.exe"\n'
        'args = ["old-arg"]\n'
        'unrelated_old_key = "remove-me"\n'
        "\n"
        "[mcp_servers.freefall.env]\n"
        'FREEFALL_DECIDER = "old"\n'
        "\n"
        "# trailing comment after old freefall block\n"
        "[profiles.fast]\n"
        'model = "gpt-5-mini"\n'
    )
    config_path.write_text(original_text, encoding="utf-8")

    args = [
        "install-mcp",
        "--client",
        "codex",
        "--target-path",
        str(config_path),
        "--approval-mode",
        "per-task",
        "--microplanner-url",
        "http://127.0.0.1:8082",
        "--ground-url",
        "http://127.0.0.1:8771",
        "--tts",
        "local:sapi",
        "--lang",
        "de",
    ]
    assert main(args) == 0
    first_output = capsys.readouterr().out
    assert "updated" in first_output
    assert "fixture-secret-value" not in first_output

    rendered = config_path.read_text(encoding="utf-8")
    for comment in (
        "# Codex user config - keep this comment",
        "# Provider comment must remain",
        "# Another MCP server comment",
        "# trailing comment after old freefall block",
    ):
        assert comment in rendered
    assert "old-arg" not in rendered
    assert "remove-me" not in rendered
    assert "C:\\\\old\\\\freefall.exe" not in rendered
    assert rendered.count("[mcp_servers.freefall]") == 1
    assert rendered.count("[mcp_servers.freefall.env]") == 1

    parsed = tomllib.loads(rendered)
    assert parsed["model"] == "gpt-5"
    assert parsed["approval_policy"] == "on-request"
    assert parsed["model_providers"]["local"] == {
        "name": "Local",
        "base_url": "http://localhost:8080/v1",
    }
    assert parsed["mcp_servers"]["other"] == {
        "command": "other-mcp",
        "args": ["serve", "--flag"],
        "env": {"SECRET_TOKEN": "fixture-secret-value"},
    }
    assert parsed["profiles"]["fast"] == {"model": "gpt-5-mini"}
    freefall = parsed["mcp_servers"]["freefall"]
    assert freefall["command"] == resolve_freefall_command()
    assert freefall["args"] == ["mcp"]
    assert "unrelated_old_key" not in freefall
    assert freefall["env"] == {
        "FREEFALL_DECIDER": "local",
        "FREEFALL_POINTER": "auto",
        "FREEFALL_APPROVAL_MODE": "per-task",
        "FREEFALL_MICROPLANNER_URL": "http://127.0.0.1:8082",
        "FREEFALL_GROUND_URL": "http://127.0.0.1:8771",
        "FREEFALL_TTS": "local:sapi",
        "FREEFALL_VOICE_LANG": "de",
    }
    backup = config_path.with_name("config.toml.bak")
    assert backup.read_text(encoding="utf-8") == original_text

    # Re-running must not duplicate tables or alter backup/content.
    assert main(args) == 0
    assert "unchanged" in capsys.readouterr().out
    assert config_path.read_text(encoding="utf-8") == rendered
    assert backup.read_text(encoding="utf-8") == original_text
    assert tomllib.loads(config_path.read_text(encoding="utf-8")) == parsed

    # Appending to a config without a Freefall table also preserves user content.
    append_path = tmp_path / "append.toml"
    append_original = (
        "# append case comment\n"
        'model = "gpt-5"\n'
        "\n"
        "[mcp_servers.other]\n"
        'command = "other"\n'
    )
    append_path.write_text(append_original, encoding="utf-8")
    assert main([
        "install-mcp",
        "--client",
        "codex",
        "--target-path",
        str(append_path),
    ]) == 0
    capsys.readouterr()
    appended = append_path.read_text(encoding="utf-8")
    assert "# append case comment" in appended
    assert appended.count("[mcp_servers.freefall]") == 1
    append_parsed = tomllib.loads(appended)
    assert append_parsed["mcp_servers"]["other"] == {"command": "other"}
    assert append_parsed["mcp_servers"]["freefall"]["args"] == ["mcp"]
    assert append_path.with_name("append.toml.bak").read_text(encoding="utf-8") == append_original


def test_invalid_approval_mode_rejected_without_writing(tmp_path, capsys):
    with pytest.raises(InstallerError):
        build_env(InstallOptions(approval_mode="always"))

    config_path = tmp_path / "existing.json"
    original_text = '{"mcpServers": {"other": {"command": "keep"}}}\n'
    config_path.write_text(original_text, encoding="utf-8")
    with pytest.raises(InstallerError):
        install_mcp(
            "claude",
            target_path=config_path,
            options=InstallOptions(approval_mode="not-a-mode"),
        )
    assert config_path.read_text(encoding="utf-8") == original_text
    assert not config_path.with_name(config_path.name + ".bak").exists()

    with pytest.raises(SystemExit) as exc_info:
        main([
            "install-mcp",
            "--client",
            "claude",
            "--target-path",
            str(tmp_path / "never.json"),
            "--approval-mode",
            "always",
        ])
    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "invalid choice" in stderr and "always" in stderr
    assert not (tmp_path / "never.json").exists()


def test_opencode_json_install_uses_mcp_local_schema(tmp_path, capsys):
    config_path = tmp_path / "opencode.json"
    original_payload = {
        "$schema": "https://opencode.ai/config.json",
        "mcp": {
            "other": {
                "type": "local",
                "command": ["other-mcp"],
                "environment": {"OTHER_VAR": "keep"},
            },
            "freefall": {
                "type": "local",
                "command": ["/old/freefall", "mcp"],
                "environment": {"OLD_FLAG": "1"},
            },
        },
    }
    original_text = json.dumps(original_payload, indent=2) + "\n"
    config_path.write_text(original_text, encoding="utf-8")

    args = [
        "install-mcp",
        "--client",
        "opencode",
        "--target-path",
        str(config_path),
        "--approval-mode",
        "per-task",
        "--ground-url",
        "http://127.0.0.1:8771",
    ]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "updated" in out

    updated = json.loads(config_path.read_text(encoding="utf-8"))
    assert updated["$schema"] == "https://opencode.ai/config.json"
    assert "mcpServers" not in updated
    assert updated["mcp"]["other"] == original_payload["mcp"]["other"]
    entry = updated["mcp"]["freefall"]
    assert entry == {
        "type": "local",
        "command": [resolve_freefall_command(), "mcp"],
        "environment": {
            "FREEFALL_DECIDER": "local",
            "FREEFALL_POINTER": "auto",
            "FREEFALL_APPROVAL_MODE": "per-task",
            "FREEFALL_GROUND_URL": "http://127.0.0.1:8771",
        },
    }
    assert config_path.with_name("opencode.json.bak").read_text(encoding="utf-8") == original_text

    assert main(args) == 0
    assert "unchanged" in capsys.readouterr().out

    from freefall.mcp.installer import default_client_path

    assert default_client_path("opencode", home=tmp_path) == (
        tmp_path / ".config" / "opencode" / "opencode.json"
    )


def test_doctor_reports_optional_lanes_and_voice_summary_without_secrets(
    monkeypatch, capsys
):
    cfg = Config(
        decider="local",
        pointer="dexter",
        voice_tts="local:sapi",
        voice_lang="en",
        approval_mode="auto",
        stt="local:whisper",
    )
    secret = "sk-doctor-fixture-secret"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setattr(cli, "_config_from_args", lambda args: cfg)
    monkeypatch.setattr(cli, "_perm_checks", lambda: [("Screen capture", "ok", "test")])
    monkeypatch.setattr(
        cli, "_windows_capabilities", lambda: [("Windows UIA", "ok", "test")]
    )
    monkeypatch.setattr(cli, "pointer_check", lambda cfg: ("off (test)", None))

    async def fake_local_servers(_cfg):
        return []

    monkeypatch.setattr(cli, "_local_servers", fake_local_servers)
    from freefall.types import DisplayGeometry

    monkeypatch.setattr(
        "freefall.capture.displays.list_displays",
        lambda: [DisplayGeometry(1, 0, 0, 1920, 1080, 1.0)],
    )
    monkeypatch.setattr("freefall.capture.displays.cursor_position", lambda: (10, 20))

    probed: list[int] = []

    def fake_port_open(host: str, port: int) -> bool:
        assert host == "127.0.0.1"
        probed.append(port)
        return port in {8765, 8082, 8782}

    monkeypatch.setattr(cli, "_port_open", fake_port_open)
    assert main(["doctor"]) == 0
    captured = capsys.readouterr()
    output = captured.out
    assert {8082, 8771, 8782} <= set(probed)
    assert "microplanner" in output and "127.0.0.1:8082 reachable" in output
    assert "grounder" in output and "127.0.0.1:8771 not reachable" in output
    assert "verifier" in output and "127.0.0.1:8782 reachable" in output
    assert "voice_tts=local:sapi" in output
    assert "voice_lang=en" in output
    assert "stt=local:whisper" in output
    assert "approval_mode=auto" in output
    assert secret not in output + captured.err
