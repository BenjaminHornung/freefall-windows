import pytest

from dexter_model.episode import format_task_prompt as episode_format_task_prompt
from dexter_model.episode import normalize_instruction as episode_normalize_instruction
from dexter_model.prompt import format_task_prompt, normalize_instruction


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Click Save", "Click Save"),
        ("Left-click Save", "Click Save"),
        ("left-click Save", "click Save"),
        ("Left click on OK", "Click on OK"),
        ("left   click the tab", "click the tab"),
        ('Click the "Left-click" button', 'Click the "Left-click" button'),
        ("Type 'left-click now' then Left-click Submit", "Type 'left-click now' then Click Submit"),
        ("Don't left-click Cancel", "Don't click Cancel"),
        ("Double-click the folder and Right-click inside", "Double-click the folder and Right-click inside"),
    ],
)
def test_normalize_instruction(raw: str, expected: str):
    assert normalize_instruction(raw) == expected
    assert episode_normalize_instruction(raw) == expected


def test_format_task_prompt_canonicalizes_and_preserves_device():
    assert (
        format_task_prompt("Left-click Save", "pc", 1366, 768)
        == "Device: pc. Screen: 1366x768. Task: Click Save"
    )
    assert (
        episode_format_task_prompt("Device: mac. Left-click File", None, 1280, 800)
        == "Device: mac. Screen: 1280x800. Task: Click File"
    )
    assert (
        format_task_prompt('Type "Left-click" and left-click OK', "pc", 1024, 768)
        == 'Device: pc. Screen: 1024x768. Task: Type "Left-click" and click OK'
    )
