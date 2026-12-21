"""Native window maximize/restore forwarding and the local-model hardware profiles."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from freefall.cli import recommend_hardware_profile
from freefall.config import Config
from freefall.mcp import build
from freefall.server.session import Session

START_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "start-local-models.ps1"


class _SessionBridge:
    def __init__(self, session: Session):
        self.session = session

    async def call(self, op, **args):
        return await self.session.call(op, **args)


def _drive_session_with_remote_client(requests: list[tuple[str, float, dict]]) -> Session:
    """Session whose `window.op` requests are answered like the native client."""
    sess = Session(Config(decider="local", log_sessions=False))
    sess.local = False
    sess.mode = "drive"
    sess.capabilities = {"window.op"}

    async def _request(key, kind, timeout, **data):
        requests.append((kind, timeout, data))
        return {
            "ok": True,
            "error": "",
            "data": {
                "title": "Unbenannt - Paint",
                "focused": True,
                "hwnd": 4242,
                "maximized": data["op"] == "maximize",
                "display_id": 1,
                "display_switched": False,
            },
        }

    sess.request = _request  # type: ignore[method-assign]
    return sess


@pytest.mark.parametrize("subop", ["maximize", "restore"])
@pytest.mark.parametrize("tool", ["freefall_window", "freefall_run"])
def test_maximize_and_restore_reach_the_native_client(tool, subop):
    window_args = {"op": subop, "target": "Paint"}
    tool_args = (
        window_args
        if tool == "freefall_window"
        else {"steps": [{"op": "window", "args": window_args}], "return_final": "none"}
    )

    async def _run():
        requests: list[tuple[str, float, dict]] = []
        sess = _drive_session_with_remote_client(requests)
        # `call_tool` also validates the `op` literal of the public tool schema.
        reply = await build(_SessionBridge(sess)).call_tool(tool, tool_args)
        await sess.close()

        assert len(requests) == 1
        kind, timeout, data = requests[0]
        assert kind == "window.op"
        assert (data["op"], data["target"]) == (subop, "Paint")
        # The client may show its pre-drive confirmation first; the 5 s default of
        # passive window ops would report a timeout while the user still reads it.
        assert timeout == 60.0
        assert "4242" in str(reply)

    asyncio.run(_run())


INTEL_IGPU = {"Name": "Intel(R) Iris(R) Xe Graphics", "AdapterRAM": 1073741824}
RTX_4GB = {"Name": "NVIDIA GeForce RTX 3050 Laptop GPU", "AdapterRAM": 4293918720}
NVIDIA_2GB = {"Name": "NVIDIA GeForce MX450", "AdapterRAM": 2147483648}

PROFILE_CASES = [
    ([], "cpu-only"),
    # Fallback and virtual display adapters are not usable GPUs.
    ([{"Name": "Microsoft Basic Display Adapter", "AdapterRAM": None}], "cpu-only"),
    ([{"Name": "Virtual Display Driver", "AdapterRAM": 0}], "cpu-only"),
    ([INTEL_IGPU], "igpu"),
    ([{"Name": "AMD Radeon(TM) Graphics", "AdapterRAM": 536870912}], "igpu"),
    ([INTEL_IGPU, RTX_4GB], "rtx4gb"),
    # Too little VRAM for the resident RTX stack.
    ([NVIDIA_2GB, INTEL_IGPU], "igpu"),
    ([NVIDIA_2GB], "cpu-only"),
]


def test_recommend_hardware_profile_classifies_laptop_gpus():
    recommendations = [recommend_hardware_profile(gpus) for gpus, _expected in PROFILE_CASES]
    assert [item["profile"] for item in recommendations] == [
        expected for _gpus, expected in PROFILE_CASES
    ]
    assert all(item["reason"] for item in recommendations)


def test_start_script_parses_and_auto_picks_the_profile_doctor_recommends(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell executable is not available")
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"gpus": gpus} for gpus, _expected in PROFILE_CASES]))
    probe = tmp_path / "probe.ps1"
    # Loads only the profile picker and its name patterns, so no model server starts.
    probe.write_text(
        """param([string]$Script, [string]$Cases)
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Script, [ref]$null, [ref]$errors)
if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Output "$_" }; exit 1 }
$isPicker = {
    param($node)
    ($node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-RecommendedProfile') -or
    ($node -is [System.Management.Automation.Language.AssignmentStatementAst] -and $node.Left.Extent.Text -like '$*NamePattern')
}
foreach ($part in $ast.FindAll($isPicker, $true)) { . ([scriptblock]::Create($part.Extent.Text)) }
foreach ($case in (Get-Content -Raw $Cases | ConvertFrom-Json)) { Write-Output (Get-RecommendedProfile $case.gpus) }
"""
    )
    done = subprocess.run(
        [
            shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(probe), "-Script", str(START_SCRIPT), "-Cases", str(cases),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.split() == [expected for _gpus, expected in PROFILE_CASES]
