# =============================================================================
# core/notify.py
# -----------------------------------------------------------------------------
# Shows a small Windows pop-up (system tray balloon). Uses PowerShell, so no
# extra packages. Best effort: if it fails, the message still goes to the log.
#
#   notify("Title", "Message")
# =============================================================================

import os
import subprocess

import config
from core.logger import get_logger

log = get_logger(__name__)


def notify(title: str, message: str):
    log.info("%s: %s", title, message)       # always in the log too
    if not config.NOTIFY or os.name != "nt":
        return

    # Single quotes inside PowerShell strings are escaped by doubling them
    t, m = title.replace("'", "''"), message.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Windows.Forms, System.Drawing;"
        "$n = New-Object System.Windows.Forms.NotifyIcon;"
        "$n.Icon = [System.Drawing.SystemIcons]::Information;"
        "$n.Visible = $true;"
        f"$n.ShowBalloonTip(5000, '{t}', '{m}', 'Info');"
        "Start-Sleep -Seconds 7; $n.Dispose()"
    )
    try:
        subprocess.Popen(                     # does not wait for the pop-up
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script],
            creationflags=0x08000000,         # CREATE_NO_WINDOW
        )
    except Exception as e:
        log.debug("notification failed: %s", e)