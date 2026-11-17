# =============================================================================
# core/power.py
# -----------------------------------------------------------------------------
# Answers "is this PC plugged in?" using Windows itself (no extra packages).
# A desktop has no battery, so it always counts as plugged in.
#
#   status()               -> (plugged_in, battery_percent or None)
#   heavy_work_allowed()   -> may the watcher run the LLM work right now?
#   battery_ok()           -> may a manual scan run? (plugged, or battery high enough)
#
# Test: python -m core.power
# =============================================================================

import ctypes
import os

import config


class _PowerStatus(ctypes.Structure):
    """Windows SYSTEM_POWER_STATUS structure."""
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),        # 0 battery, 1 plugged, 255 unknown
        ("BatteryFlag", ctypes.c_ubyte),         # bit 128 = no battery installed
        ("BatteryLifePercent", ctypes.c_ubyte),  # 0-100, 255 unknown
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def status() -> tuple[bool, int | None]:
    """Return (plugged_in, battery_percent). Unknown cases count as plugged in."""
    if os.name != "nt":
        return True, None

    s = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return True, None                        # could not ask: do not block

    no_battery = bool(s.BatteryFlag & 128)
    plugged = no_battery or s.ACLineStatus != 0  # only a clear "0" means battery
    percent = None if s.BatteryLifePercent == 255 else s.BatteryLifePercent
    return plugged, percent


def heavy_work_allowed() -> bool:
    """Should the watcher run LLM work right now, given config.SCAN_MODE?"""
    if config.SCAN_MODE == "auto":
        return True
    if config.SCAN_MODE == "plugged":
        return status()[0]
    return False                                 # manual: watcher does not run


def battery_ok() -> bool:
    """For manual scans: fine if plugged in, or battery above the minimum."""
    plugged, percent = status()
    return plugged or percent is None or percent >= config.MIN_BATTERY_PERCENT


if __name__ == "__main__":
    plugged, percent = status()
    print(f"Plugged in: {plugged}   Battery: {percent}%")
    print("Heavy work allowed:", heavy_work_allowed())