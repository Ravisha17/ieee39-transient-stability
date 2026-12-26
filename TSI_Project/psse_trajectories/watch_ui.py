"""Watch the UI and make PSS/E rotor-angle + speed-deviation plots for EVERY prediction it shows.

Start everything with start_ui_with_psse.bat (UI + this watcher). Or by hand:

    set TSI_PSSE_QUEUE=<this folder>\\queue        (before starting the UI: the UI then drops one JSON per prediction)
    ..\\.venv\\Scripts\\python.exe watch_ui.py

Every new JSON in the queue folder is simulated in PSS/E and plotted into output\\<scenario>\\. The plots are
only saved (pass --open to also open summary.png each time). Scenarios simulated before are not
re-run in PSS/E; their plots are just redrawn with the latest UI result.

--downloads also picks up files saved with the UI's "Export JSON" button (stability_*.json in Downloads),
which works even when the UI was started with the normal start_ui.bat.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import config as C
from run_scenario import process


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--open", action="store_true", help="also open summary.png after each scenario")
    ap.add_argument("--downloads", action="store_true", help="also watch Downloads for UI 'Export JSON' files")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between checks")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)      # show progress immediately, also when redirected

    queue = Path(C.QUEUE_DIR)
    queue.mkdir(parents=True, exist_ok=True)
    watch = [(queue, "*.json", True)]
    if a.downloads:
        watch.append((Path.home() / "Downloads", "stability_*.json", False))
    started = time.time()
    seen: set[str] = set()
    print("Watching for UI predictions:")
    for d, pat, _ in watch:
        print(f"   {d}\\{pat}")
    print(f"Plots go to {C.OUTPUT_DIR}\\<scenario>\\   (Ctrl+C to stop)\n")

    while True:
        try:
            for folder, pattern, delete_after in watch:
                files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
                for f in files:
                    key = f"{f}|{f.stat().st_mtime}"
                    if key in seen or (not delete_after and f.stat().st_mtime < started):
                        continue
                    seen.add(key)
                    try:
                        ui = json.loads(f.read_text(encoding="utf-8"))
                        process(ui=ui, open_png=a.open)
                    except Exception as e:
                        print(f"  ERROR for {f.name}: {e}")
                        if not isinstance(e, RuntimeError):
                            traceback.print_exc()
                    if delete_after:
                        f.unlink(missing_ok=True)
            time.sleep(a.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
            return


if __name__ == "__main__":
    main()
