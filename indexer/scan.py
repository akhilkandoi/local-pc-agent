# =============================================================================
# indexer/scan.py
# -----------------------------------------------------------------------------
# One command that does a full update: find changed files, then process them.
# This is what scan.bat runs, and what the web UI's "Scan now" button will call.
#
# On battery it refuses to start below MIN_BATTERY_PERCENT, and pauses if the
# battery drops below it mid-scan. Waiting files keep their place.
#
# Usage: python -m indexer.scan
# =============================================================================

from core import power
from core.logger import get_logger
from core.notify import notify
from indexer import crawler, pipeline

log = get_logger(__name__)


def scan_now():
    if not power.battery_ok():
        notify("PC Agent", "Battery is low. Plug in the charger, then scan again.")
        return

    notify("PC Agent", "Scan started...")
    crawler.crawl()
    try:
        pipeline.run(keep_going=power.battery_ok)
    except SystemExit as e:
        notify("PC Agent", f"Scan stopped: {e}")
        return
    notify("PC Agent", "Scan finished.")


if __name__ == "__main__":
    scan_now()