"""Native window maximize/restore forwarding and the local-model hardware profiles."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from freefall import cli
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
    assert all(item["reason"] and item["resident"] for item in recommendations)
    rtx = recommend_hardware_profile([INTEL_IGPU, RTX_4GB])
    assert "micro-planner opt-in" in rtx["resident"]


def test_rtx4gb_default_plan_leaves_microplanner_opt_in(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell executable is not available")
    probe = tmp_path / "probe_plan.ps1"
    probe.write_text(
        """param([string]$Script)
$ErrorActionPreference = "Stop"
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Script, [ref]$null, [ref]$null)
$isPlan = { param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-ProfilePlan' }
foreach ($part in $ast.FindAll($isPlan, $true)) { . ([scriptblock]::Create($part.Extent.Text)) }
[ordered]@{
    rtx4gb   = Get-ProfilePlan "rtx4gb"
    igpu     = Get-ProfilePlan "igpu"
    cpu_only = Get-ProfilePlan "cpu-only"
} | ConvertTo-Json -Depth 4
"""
    )
    done = subprocess.run(
        [
            shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(probe), "-Script", str(START_SCRIPT),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    plans = json.loads(done.stdout)
    assert plans["rtx4gb"]["Grounder"] is True
    assert plans["rtx4gb"]["Verifier"] is True
    assert plans["rtx4gb"]["MicroPlanner"] is False
    assert plans["igpu"]["MicroPlanner"] is False
    assert plans["cpu_only"]["MicroPlanner"] is False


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


@pytest.mark.skipif(sys.platform != "win32", reason="Windows searches the working directory")
def test_doctor_never_runs_a_powershell_from_the_working_directory(tmp_path, monkeypatch):
    for name in ("pwsh.exe", "pwsh.cmd", "powershell.exe"):
        (tmp_path / name).write_text("planted")
    monkeypatch.chdir(tmp_path)
    started: list[str] = []

    def _record(argv, **_kwargs):
        started.append(argv[0])
        raise OSError("not started in this test")

    monkeypatch.setattr(cli.subprocess, "run", _record)
    assert cli._probe_video_controllers() is None
    assert len(started) == 1
    assert started[0].lower().endswith(r"\system32\windowspowershell\v1.0\powershell.exe")
    assert Path(started[0]).is_absolute()


def test_start_script_pairs_the_projector_and_never_kills_a_reused_pid(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell executable is not available")
    v3 = tmp_path / "grounder-v3"
    other = tmp_path / "other"
    empty = tmp_path / "empty"
    for folder in (v3, other, empty):
        folder.mkdir()
    (v3 / "a-mmproj.gguf").touch()
    (v3 / "mmproj-F16.gguf").touch()
    (v3 / "REJECTED-grounder-v3-Q8_0-sft.gguf").touch()
    (v3 / "grounder-v3-Q8_0-sft.gguf").touch()
    v2 = tmp_path / "grounder-v2"
    v2.mkdir()
    (v2 / "grounder-Q8_0-a0.7.gguf").touch()
    (other / "model-mmproj-Q8.gguf").touch()
    probe = tmp_path / "probe.ps1"
    # Loads only the helper functions, so no model server starts or stops.
    probe.write_text(
        """param([string]$Script, [string]$Root)
$ErrorActionPreference = "Stop"
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Script, [ref]$null, [ref]$null)
$isFunction = { param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] }
foreach ($part in $ast.FindAll($isFunction, $true)) { . ([scriptblock]::Create($part.Extent.Text)) }
$PidFile = Join-Path $Root "pids.json"
Save-ServerPid "microplanner" 111
Save-ServerPid "grounder_v2" 222
$saved = Read-ServerPids
[ordered]@{
    sibling  = Resolve-GrounderMmproj "" (Join-Path $Root "grounder-v3/model.gguf")
    pattern  = Resolve-GrounderMmproj "" (Join-Path $Root "other/model.gguf")
    fallback = Resolve-GrounderMmproj "" (Join-Path $Root "empty/model.gguf")
    explicit = Resolve-GrounderMmproj "D:\\mine.gguf" (Join-Path $Root "grounder-v3/model.gguf")
    v3_model = Resolve-GrounderModel "" "Q8_0" $Root
    pids     = "$($saved['microplanner']),$($saved['grounder_v2'])"
    unrelated_process_is_server = [bool](Get-ModelServerProcess $PID)
} | ConvertTo-Json
"""
    )
    done = subprocess.run(
        [
            shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(probe), "-Script", str(START_SCRIPT), "-Root", str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(done.stdout)
    assert result == {
        "sibling": str(v3 / "mmproj-F16.gguf"),
        "pattern": str(other / "model-mmproj-Q8.gguf"),
        "fallback": r"C:\IFI_SourceCode\models\grounder-v2\mmproj-F16.gguf",
        "explicit": r"D:\mine.gguf",
        "v3_model": str(v3 / "grounder-v3-Q8_0-sft.gguf"),
        "pids": "111,222",
        "unrelated_process_is_server": False,
    }
