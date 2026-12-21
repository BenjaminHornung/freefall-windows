"""High-value 80/20 tests for the 3 Paint live-test findings (Approval env, UIA wrapper, guardrails)."""
from __future__ import annotations

import os
from pathlib import Path

from freefall.config import load_config
from freefall.server.dispatch import _match_ui_detailed


def test_freefall_approval_mode_env_loads_while_cwd_toml_stays_untrusted(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text('approval_mode = "auto"\n', encoding="utf-8")
    monkeypatch.delenv("FREEFALL_APPROVAL_MODE", raising=False)

    # Untrusted repo-local freefall.toml must NEVER escalate approval_mode to auto.
    cfg_untrusted = load_config()
    assert cfg_untrusted.approval_mode != "auto"

    # Explicit environment variable from the user/launcher IS honored.
    monkeypatch.setenv("FREEFALL_APPROVAL_MODE", "auto")
    cfg_env = load_config()
    assert cfg_env.approval_mode == "auto"


def test_uia_overlapping_listitem_wrapper_disambiguates_to_actionable_button() -> None:
    # Exact Windows 11 Paint toolbar pattern observed live for "Linie".
    elements = [
        {"id": "e24", "role": "ListItem", "title": "Linie", "box": [394, 65, 20, 20]},
        {
            "id": "e25",
            "role": "Button",
            "title": "Linie",
            "box": [395, 66, 18, 18],
            "value": "unchecked",
            "patterns": ["toggle"],
        },
    ]
    winner, err_code, _ = _match_ui_detailed(elements, "Linie", frame_h=1140)
    assert err_code is None
    assert winner is not None
    assert winner["id"] == "e25"


def test_uia_non_overlapping_duplicates_and_destructive_titles_stay_ambiguous() -> None:
    separate = [
        {"id": "e1", "role": "ListItem", "title": "Linie", "box": [100, 65, 20, 20]},
        {"id": "e2", "role": "Button", "title": "Linie", "box": [400, 65, 20, 20], "patterns": ["toggle"]},
    ]
    winner, err_code, _ = _match_ui_detailed(separate, "Linie", frame_h=1140)
    assert winner is None
    assert err_code == "ambiguous"

    destructive = [
        {"id": "e10", "role": "ListItem", "title": "Delete", "box": [394, 65, 20, 20]},
        {"id": "e11", "role": "Button", "title": "Delete", "box": [395, 66, 18, 18], "patterns": ["invoke"]},
    ]
    winner2, err_code2, _ = _match_ui_detailed(destructive, "Delete", frame_h=1140)
    assert winner2 is None
    assert err_code2 == "ambiguous"
