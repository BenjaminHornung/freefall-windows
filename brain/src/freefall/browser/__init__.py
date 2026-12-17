"""Lightweight native Chrome DevTools Protocol (CDP) browser lane."""
from __future__ import annotations

from .cdp import CdpBrowser, validate_cdp_url, validate_navigation_url

__all__ = ["CdpBrowser", "validate_cdp_url", "validate_navigation_url"]
