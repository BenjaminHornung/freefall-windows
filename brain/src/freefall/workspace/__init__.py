"""Windows virtual-display and live Picture-in-Picture workspace package."""
from __future__ import annotations

from .pip import (
    PipPreviewWindow,
    VirtualWorkspaceManager,
    compute_aspect_fit_rect,
    compute_offscreen_origin,
    compute_pip_layout,
    format_pip_window_title,
)
from .rdp_child import (
    RdpChildSessionWindow,
    probe_mstscax_control_creation,
)
from .vdd import (
    DisplayDeviceInfo,
    RdpChildSessionStatus,
    classify_virtual_adapter,
    detect_displays,
    detect_mstscax_progid,
    detect_rdp_child_session_support,
    detect_vdd_displays,
    workspace_status,
)

_default_manager: VirtualWorkspaceManager | None = None


def get_default_manager() -> VirtualWorkspaceManager:
    """Return the process-wide default workspace manager (created lazily)."""
    global _default_manager
    if _default_manager is None:
        _default_manager = VirtualWorkspaceManager()
    return _default_manager


__all__ = [
    "DisplayDeviceInfo",
    "RdpChildSessionStatus",
    "RdpChildSessionWindow",
    "PipPreviewWindow",
    "VirtualWorkspaceManager",
    "compute_aspect_fit_rect",
    "compute_offscreen_origin",
    "compute_pip_layout",
    "format_pip_window_title",
    "classify_virtual_adapter",
    "detect_displays",
    "detect_mstscax_progid",
    "detect_vdd_displays",
    "detect_rdp_child_session_support",
    "probe_mstscax_control_creation",
    "workspace_status",
    "get_default_manager",
]
