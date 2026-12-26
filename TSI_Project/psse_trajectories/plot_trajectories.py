"""Draw rotor-angle and speed-deviation plots for one simulated scenario (runs in the project .venv).

Input folder (written by psse_sim.py):  trajectories.csv, psse_result.json and, optionally, ui_result.json
(the UI's prediction for the same scenario, i.e. the JSON the UI's "Export JSON" button saves).

Output in the same folder:
  rotor_angle.png            G30_ANG..G39_ANG exactly as PSS/E plots them (absolute angles, one colour per channel)
  speed_deviation.png        G30_SPD..G39_SPD exactly as PSS/E plots them
  rotor_angle_relative.png   angle minus G39 (what TSI is computed from), green = stable, red = unstable
  summary.png                the two PSS/E-style charts + a table: ML prediction (UI) vs PSS/E result per generator
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# UI light-theme tokens (ml_tsi/ui/static/style.css)
STABLE, MARGINAL, UNSTABLE = "#0fa05a", "#e08600", "#e0294a"
TRIPPED, REF = "#9aa6b8", "#16243a"
TEXT, TEXT_DIM, GRID, SURFACE = "#16243a", "#4f6280", "#e3e8f0", "#ffffff"
FAULT_BAND = "#fde7eb"
GENS = list(range(30, 40))
ANGLE_CAP = 720.0          # angle axis is clipped here so stable swings stay readable

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9.5, "axes.edgecolor": "#c9d2e0",
    "axes.labelcolor": TEXT_DIM, "xtick.color": TEXT_DIM, "ytick.color": TEXT_DIM,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlesize": 11,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


# ------------------------------------------------------------------------------------------------ data
def load(out_dir: Path):
    traj = pd.read_csv(out_dir / "trajectories.csv")
    psse = json.loads((out_dir / "psse_result.json").read_text())
    ui_path = out_dir / "ui_result.json"
    ui = json.loads(ui_path.read_text(encoding="utf-8")) if ui_path.exists() else None
    return traj, psse, ui


def generator_status(psse: dict, ui: dict | None) -> dict:
    """Per generator: out of service?, PSS/E verdict, ML verdict/probability (if the UI result is known)."""
    ui_g = {g["gen"]: g for g in (ui or {}).get("generators", [])}
    loc = psse["scenario"]["ContingencyLocation"]
    tripped_by_event = {f"G{n}" for n in loc.split("_")[1:]} if loc.startswith("GEN_") else set()
    out = {}
    for g in GENS:
        name = f"G{g}"
        u = ui_g.get(name, {})
        off = bool(u.get("tripped")) or name in tripped_by_event
        p = psse["generators"][name]
        out[name] = {
            "reference": g == 39, "off": off,
            "reason": u.get("trip_reason") or ("unit tripped" if name in tripped_by_event else None),
            "psse_unstable": p["unstable"], "tsi": p["tsi"], "max_angle": p["max_angle"],
            "ml_flag": u.get("flag"), "ml_p": u.get("probability"), "ml_level": u.get("level"),
            "ml_thr": u.get("threshold"),
        }
    return out


def colour_of(s: dict) -> str:
    if s["reference"]:
        return REF
    if s["off"]:
        return TRIPPED
    return UNSTABLE if s["psse_unstable"] else STABLE


# ------------------------------------------------------------------------------------------------ helpers
def _spread(ys, gap, lo, hi):
    """Push label y-positions apart so they don't overlap (keeps the order of the curves)."""
    order = np.argsort(ys)
    pos = np.array(ys, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    if len(pos) and pos[-1] > hi:
        pos -= pos[-1] - hi
        for i in range(len(pos) - 2, -1, -1):
            pos[i] = min(pos[i], pos[i + 1] - gap)
    pos = np.maximum(pos, lo)
    res = np.empty_like(pos)
    res[order] = pos
    return res


def _events(ax, timing):
    t_f, t_c = timing["fault_time"], timing.get("clear_time")
    if t_c:
        ax.axvspan(t_f, t_c, color=FAULT_BAND, zorder=0, lw=0)
    ax.axvline(t_f, color=TEXT_DIM, lw=1, ls=(0, (4, 3)), zorder=1)
    if t_c:
        ax.axvline(t_c, color=TEXT_DIM, lw=1, ls=(0, (1, 2)), zorder=1)


def _event_labels(ax, timing, kind):
    t_f, t_c = timing["fault_time"], timing.get("clear_time")
    y = ax.get_ylim()[1]
    first = {"LINE": "3-phase fault", "BUS": "load bus trip", "GEN": "generator trip"}[kind]
    ax.text(t_f, y, f" {first} {t_f:g} s", va="top", ha="left", fontsize=8, color=TEXT_DIM)
    if t_c:
        ax.text(t_c, y, f"\n line tripped {t_c:g} s", va="top", ha="left", fontsize=8, color=TEXT_DIM)


def _direct_labels(ax, t, series, status, cap=None):
    """Label each curve at its right end (or where it leaves a clipped axis) with the generator name."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    inside, edge = [], []
    for name, y in series.items():
        if cap is not None and np.nanmax(np.abs(y)) > cap:
            k = int(np.argmax(np.abs(y) > cap))
            edge.append((name, t[k], hi if y[k] > 0 else lo))
        else:
            inside.append((name, y[-1]))
    if inside:
        ys = _spread([v for _, v in inside], span * 0.045, lo + span * 0.02, hi - span * 0.02)
        x_end = t[-1]
        for (name, y_end), y_lab in zip(inside, ys):
            ax.plot([x_end, x_end + 0.06], [y_end, y_lab], color=colour_of(status[name]), lw=0.8, clip_on=False)
            tag = name + (" (ref)" if status[name]["reference"] else "") + (" off" if status[name]["off"] else "")
            ax.text(x_end + 0.08, y_lab, tag, va="center", ha="left", fontsize=8, color=TEXT, clip_on=False)
    by_side = {}
    for name, x, y in edge:
        by_side.setdefault(y, []).append((x, name))
    for y, items in by_side.items():
        items.sort()
        names = ", ".join(n for _, n in items)
        ax.annotate(f"{names}  {'↑' if y == hi else '↓'} beyond ±{cap:g}°", xy=(items[0][0], y),
                    xytext=(4, -10 if y == hi else 10), textcoords="offset points", fontsize=8, color=TEXT,
                    va="center", bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec=GRID, lw=0.8))


# ------------------------------------------------------------------------------------------------ charts
def angle_chart(ax, traj, psse, status):
    t = traj["time"].to_numpy()
    series = {}
    lim = 0.0
    for g in GENS[:-1]:                                     # G39 is the reference: its relative angle is 0
        name = f"G{g}"
        y = traj[f"{name}_ANG_REL"].to_numpy()
        s = status[name]
        if s["off"] and psse["scenario"]["contingency"] == "GEN":
            y = np.where(t <= psse["timing"]["fault_time"], y, np.nan)    # tripped machine: no meaning after trip
        ax.plot(t, y, color=colour_of(s), lw=2 if not s["off"] else 1.4, ls="--" if s["off"] else "-",
                zorder=3 if s["psse_unstable"] and not s["off"] else 2)
        series[name] = y
        lim = max(lim, np.nanmax(np.abs(y)))
    cap = ANGLE_CAP if lim > ANGLE_CAP else None
    top = min(lim, ANGLE_CAP) * 1.08
    lows = [np.nanmin(y) for y in series.values() if not np.isnan(y).all()]
    ax.set_ylim(max(min(min(lows) * 1.08, -20), -top if cap else -1e9), top)
    for v in (360, -360):
        if ax.get_ylim()[0] < v < ax.get_ylim()[1]:
            ax.axhline(v, color=UNSTABLE, lw=0.9, ls=(0, (2, 2)), alpha=.7, zorder=1)
            ax.text(t[0] + 0.05, v, " |δ| = 360°  →  TSI = 0 (stability limit)", fontsize=7.5, color=TEXT_DIM,
                    va="bottom" if v > 0 else "top")
    _events(ax, psse["timing"])
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel("rotor angle relative to G39 (deg)")
    ax.set_xlabel("time (s)")
    ax.set_title("Rotor angle")
    _label_all(ax, t, series, status, cap)
    _event_labels(ax, psse["timing"], psse["scenario"]["contingency"])


def _label_all(ax, t, series, status, cap=None):
    """Full curves get right-end labels; a tripped machine's curve stops at the trip and is labelled there."""
    full = {k: v for k, v in series.items() if not np.isnan(v).any()}
    _direct_labels(ax, t, full, status, cap)
    for k, v in series.items():
        if k not in full:
            i = np.where(~np.isnan(v))[0][-1]
            ax.annotate(f"{k} tripped", (t[i], v[i]), xytext=(5, 6), textcoords="offset points",
                        fontsize=8, color=TEXT)


def speed_chart(ax, traj, psse, status):
    t = traj["time"].to_numpy()
    series = {}
    for g in GENS:
        name = f"G{g}"
        y = traj[f"{name}_SPD"].to_numpy()
        s = status[name]
        if s["off"] and psse["scenario"]["contingency"] == "GEN":
            y = np.where(t <= psse["timing"]["fault_time"], y, np.nan)
        ax.plot(t, y, color=colour_of(s), lw=2 if not (s["off"] or s["reference"]) else 1.4,
                ls="--" if s["off"] else ("-." if s["reference"] else "-"),
                zorder=3 if s["psse_unstable"] and not s["off"] else 2)
        series[name] = y
    ax.axhline(0, color="#c9d2e0", lw=1, zorder=1)
    _events(ax, psse["timing"])
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel("speed deviation (pu)")
    ax.set_xlabel("time (s)")
    ax.set_title("Speed deviation")
    _label_all(ax, t, series, status)
    _event_labels(ax, psse["timing"], psse["scenario"]["contingency"])


# PSS/E-style view: the raw channels exactly as PSS/E's Plot Book draws them (one colour per channel)
PSSE_COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def psse_chart(ax, traj, psse, status, quantity):
    """quantity 'ANG' -> Gnn_ANG channels (deg), 'SPD' -> Gnn_SPD channels (pu); nothing re-referenced."""
    t = traj["time"].to_numpy()
    for i, g in enumerate(GENS):
        name = f"G{g}"
        s = status[name]
        tag = "  TRIPPED" if s["off"] else ("  ref" if s["reference"] else
                                            ("  UNSTABLE" if s["psse_unstable"] else "  stable"))
        ax.plot(t, traj[f"{name}_{quantity}"].to_numpy(), color=PSSE_COLOURS[i], lw=1.4,
                ls="--" if s["off"] else "-", label=f"{name}_{quantity}{tag}")
    if quantity == "ANG":
        ax.axhline(0, color="#d62728", lw=0.8, alpha=.6, zorder=1)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#555555")
    ax.grid(True, ls=":", color="#b0b0b0", lw=0.8)
    _events(ax, psse["timing"])
    ax.set_xlim(t[0], t[-1])
    ax.set_xticks(np.arange(0, t[-1] + 1e-9, 0.2))
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("rotor angle, PSS/E channel (deg)" if quantity == "ANG" else "speed deviation (pu)")
    ax.set_title("Rotor angle  (G30_ANG … G39_ANG, as in PSS/E)" if quantity == "ANG"
                 else "Speed deviation  (G30_SPD … G39_SPD, as in PSS/E)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8, labelcolor=TEXT,
              handlelength=2.2)
    _event_labels(ax, psse["timing"], psse["scenario"]["contingency"])


def legend(ax):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=STABLE, lw=2, label="stable (PSS/E TSI ≥ 0)"),
         Line2D([], [], color=UNSTABLE, lw=2, label="unstable (PSS/E TSI < 0)"),
         Line2D([], [], color=TRIPPED, lw=1.4, ls="--", label="tripped / islanded (not judged)"),
         Line2D([], [], color=REF, lw=1.4, ls="-.", label="G39 reference")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, -0.13 if ax.get_xlabel() else -0.06), ncol=4,
              frameon=False, fontsize=8.5, labelcolor=TEXT)


# ------------------------------------------------------------------------------------------------ table
def comparison(status, ui):
    rows, n_match, n_cmp = [], 0, 0
    for g in GENS[:-1]:
        s = status[f"G{g}"]
        ps = "TRIPPED" if s["off"] else ("UNSTABLE" if s["psse_unstable"] else "STABLE")
        if s["ml_flag"] is None:
            ml, prob, match = "–", "–", "–"
        elif s["off"]:
            ml, prob, match = "TRIPPED", f"{s['ml_p']:.2f}", "not compared"
        else:
            ml = "UNSTABLE" if s["ml_flag"] else "STABLE"
            prob = f"{s['ml_p']:.2f}  (thr {s['ml_thr']:.2f})"
            ok = bool(s["ml_flag"]) == bool(s["psse_unstable"])
            n_cmp += 1
            n_match += ok
            match = "✔ agree" if ok else "✘ differ"
        rows.append([f"G{g}", prob, ml, f"{s['max_angle']:.1f}°", f"{s['tsi']:.1f}", ps, match])
    return rows, n_match, n_cmp


def table(ax, status, ui):
    ax.axis("off")
    rows, n_match, n_cmp = comparison(status, ui)
    cols = ["Gen", "ML P(unstable)", "ML (UI)", "PSS/E max |δ|", "PSS/E TSI", "PSS/E", "match"]
    tb = ax.table(cellText=rows, colLabels=cols, bbox=[0, 0.12, 1, 0.86], cellLoc="center", colLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tint = {"STABLE": "#e3f5eb", "UNSTABLE": "#fbe3e7", "TRIPPED": "#eef1f5"}
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(TEXT)
        if r == 0:
            cell.set_facecolor("#f4f6fb")
            cell.get_text().set_weight("bold")
        elif c in (2, 5):
            cell.set_facecolor(tint.get(cell.get_text().get_text(), SURFACE))
    return n_match, n_cmp


# ------------------------------------------------------------------------------------------------ main
def make_plots(out_dir) -> dict:
    out_dir = Path(out_dir)
    traj, psse, ui = load(out_dir)
    status = generator_status(psse, ui)
    sc = psse["scenario"]
    label = (ui or {}).get("scenario", {}).get("location_label") or sc["ContingencyLocation"]
    ctype = (ui or {}).get("scenario", {}).get("type_label") or sc["contingency"].title()
    head = f"{sc['LoadLevel']:g} % load · {sc['DispatchCategory']} · {ctype}: {label}"
    live = [s for s in status.values() if not s["reference"] and not s["off"]]
    n_uns = sum(s["psse_unstable"] for s in live)
    psse_verdict = f"PSS/E: {'UNSTABLE' if n_uns else 'STABLE'} ({n_uns} of {len(live)} in-service generators)"
    if ui:
        sysr = ui["system"]
        ml_verdict = f"ML (UI): {sysr['status']} ({sysr['n_unstable']} of {sysr['n_modelled']})"
    else:
        ml_verdict = "ML prediction not available"

    files = {}
    # rotor_angle.png / speed_deviation.png: the PSS/E channels as PSS/E plots them.
    # rotor_angle_relative.png: angle minus G39 (what TSI is computed from), coloured by stability.
    for name, draw, psse_style in (
            ("rotor_angle.png", lambda ax: psse_chart(ax, traj, psse, status, "ANG"), True),
            ("speed_deviation.png", lambda ax: psse_chart(ax, traj, psse, status, "SPD"), True),
            ("rotor_angle_relative.png", lambda ax: angle_chart(ax, traj, psse, status), False)):
        fig, ax = plt.subplots(figsize=(12, 5.2))
        draw(ax)
        if not psse_style:
            legend(ax)
        fig.suptitle(head, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
        fig.text(0.01, 0.905, f"{psse_verdict}   |   {ml_verdict}", fontsize=9.5, color=TEXT_DIM)
        fig.subplots_adjust(left=0.07, right=0.8 if psse_style else 0.9, top=0.82, bottom=0.2)
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
        files[name] = str(out_dir / name)

    fig = plt.figure(figsize=(12, 13.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.66], hspace=0.38)
    a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    psse_chart(a1, traj, psse, status, "ANG")
    psse_chart(a2, traj, psse, status, "SPD")
    n_match, n_cmp = table(a3, status, ui)
    agree = f"   |   agreement: {n_match}/{n_cmp} generators" if n_cmp else ""
    a3.set_title("ML prediction (UI) vs PSS/E time-domain simulation", loc="left")
    fig.suptitle(head, x=0.01, ha="left", fontsize=13.5, fontweight="bold", color=TEXT, y=0.985)
    fig.text(0.01, 0.958, f"{psse_verdict}   |   {ml_verdict}{agree}", fontsize=10, color=TEXT_DIM)
    fig.text(0.01, 0.008, "PSS/E run reproduces the dataset setup: contingency at 1.0 s (line faults cleared by "
             "tripping the line at 1.3 s), TSI = (360 − max|δ|)/(360 + max|δ|)·100 over 1–5 s. "
             f"Channel file: {psse['outx']}", fontsize=7.5, color=TEXT_DIM)
    fig.subplots_adjust(left=0.07, right=0.8, top=0.92, bottom=0.015)
    fig.savefig(out_dir / "summary.png", dpi=150)
    plt.close(fig)
    files["summary.png"] = str(out_dir / "summary.png")
    files["agreement"] = (n_match, n_cmp)
    return files


if __name__ == "__main__":
    import sys
    print(make_plots(sys.argv[1]))
