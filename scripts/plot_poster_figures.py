"""Regenerate the poster's figures from saved project results (no training).

Save as scripts/plot_poster_figures.py and run from the repository root:
    python scripts/plot_poster_figures.py

Dependencies: matplotlib, numpy (already in the project's requirements).
Outputs: results/figures/poster/*.png, *.pdf and sources.json.
Use --formats svg for editable vector artwork, or --out to choose a folder.
These are Matplotlib versions of the poster figures, with the same source data;
the PowerPoint version uses editable native charts and shapes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np

NAVY, BLUE, ORANGE = "#17334b", "#68a9d4", "#b65b32"
GRAY, BURGUNDY, PALE = "#4e616e", "#7c1636", "#eff4f8"
MODELS = [
    ("fd1_cnn_gru_cw_none", "CNN-GRU"),
    ("fd1_cnn_causal_la1_rot90_noise", "CNN + augmentation"),
    ("fd1_cnn_cw_none", "CNN"),
    ("fd1_transformer_cw_none", "Transformer"),
]
Q5 = "results/runs/fd1_personalization_cnn_7fold_foldnorm_v1/personalization.json"
TRIAL = "results/watch_trials/2026-12-12-clemson/summary.json"
STRESS = "results/noise_stress_validation.json"
BREAKDOWN = "results/runs/clemson_cnn_pw_none/meal_breakdown_test.json"
PROFILES = "config/live_profiles.json"
MEAL_CONFIG = "results/runs/clemson_cnn_pw_none/config.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, help="Default: REPO/results/figures/poster")
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"], default=["png", "pdf"])
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = (args.out or repo / "results/figures/poster").resolve()
    if not (repo / "results/runs").is_dir():
        parser.error("Run from the project repository root, or pass --repo PATH.")
    out.mkdir(parents=True, exist_ok=True)
    source_files, figures = {}, {}

    def read(relative):
        raw = (repo / relative).read_bytes()
        source_files[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw.decode("utf-8-sig"))

    def save(fig, name, sources, meaning):
        for fmt in args.formats:
            fig.savefig(out / f"{name}.{fmt}", dpi=300, bbox_inches="tight", pad_inches=.2)
        plt.close(fig)
        figures[name] = {"sources": sources, "meaning": meaning}

    def axes_style(ax, title):
        ax.set_title(title, fontsize=26, fontweight="bold", color=BURGUNDY, loc="left", pad=22)
        for edge in ["top", "right"]:
            ax.spines[edge].set_visible(False)
        ax.spines["left"].set_color("#cbd5de")
        ax.spines["bottom"].set_color("#cbd5de")
        ax.set_axisbelow(True)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 18, "text.color": NAVY, "axes.labelcolor": NAVY,
        "xtick.color": NAVY, "ytick.color": NAVY,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.unicode_minus": False,
    })

    # 1. Same held-out test configurations; context is read from each config.
    names, bites, sips, sources = [], [], [], []
    for run, label in MODELS:
        mp, cp = f"results/runs/{run}/metrics.json", f"results/runs/{run}/config.json"
        events, config = read(mp)["test"]["events"], read(cp)
        seconds = config["lookahead_seconds"]
        names.append(f"{label} ({seconds:.1f} s)".replace(".0 s", " s"))
        bites.append(events["eating"]["f1"])
        sips.append(events["drinking"]["f1"])
        sources.extend([mp, cp])
    fig, ax = plt.subplots(figsize=(12, 5.6), layout="constrained")
    y = np.arange(len(names))
    for delta, values, color, label in [(-.18, bites, NAVY, "Bite"), (.18, sips, BLUE, "Sip")]:
        bars = ax.barh(y + delta, values, height=.32, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=5, fontsize=18)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("Event F1"); ax.xaxis.grid(True, color="#e4e9ed")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), frameon=False, ncol=2)
    axes_style(ax, "Gesture test comparison")
    ax.set_title("Gesture test comparison", fontsize=26, fontweight="bold", color=BURGUNDY, loc="left", pad=64)
    save(fig, "01_gesture_comparison", sources,
         "Test event F1; parentheses are future context. Selected configurations differ in architecture and augmentation.")

    # 2. Duration-group recall: all counts come from meal_breakdown_test.json.
    breakdown = read(BREAKDOWN)
    by_group = {row["group"]: row for row in breakdown["by_event"]["duration"]}
    order = ["under 5 min", "5-15 min", "15-30 min", "30+ min"]
    rows = [by_group[key] for key in order]
    rates = [r["detected"] / r["events"] for r in rows]
    fig, ax = plt.subplots(figsize=(12, 5.1), layout="constrained")
    bars = ax.barh(np.arange(4), rates, color=[ORANGE, BLUE, BLUE, BLUE], height=.55)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in rates], padding=6, fontsize=18)
    ax.set_yticks(np.arange(4), [f"{r['group']} (n={r['events']})" for r in rows])
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Logged episodes detected"); ax.xaxis.grid(True, color="#e4e9ed")
    axes_style(ax, "Clemson: short episodes are harder")
    save(fig, "02_clemson_duration_recall", [BREAKDOWN],
         "Detected/logged episodes in each independent duration group; n is the number of true logged episodes.")

    # 3. Stress results are saved perturbed-validation scores, not clean-test scores.
    stress = read(STRESS)
    fig, ax = plt.subplots(figsize=(12, 5.4), layout="constrained")
    for run, label, color, marker in [
        ("fd1_cnn_causal_la1_rot90", "Rotation only", NAVY, "s"),
        ("fd1_cnn_causal_la1_rot90_noise", "Rotation + noise", BLUE, "o"),
    ]:
        selected = sorted((r for r in stress["rows"] if r["run"] == run), key=lambda r: r["angle_degrees"])
        if not selected:
            raise ValueError(f"Missing stress data for {run}")
        ax.plot([r["angle_degrees"] for r in selected], [r["bite_f1"] for r in selected],
                label=label, color=color, marker=marker, linewidth=2.5, markersize=7)
    ax.set_ylim(0, 1); ax.set_xlim(0, 185)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel("Applied rotation (degrees)"); ax.set_ylabel("Bite event F1")
    ax.yaxis.grid(True, color="#e4e9ed"); ax.legend(frameon=False)
    axes_style(ax, "Rotation and noise stress test")
    save(fig, "03_rotation_noise_stress", [STRESS],
         f"Validation stress: {stress['recordings']} recordings, {stress['repeats']} repeats. Angles use a numeric axis.")

    # 4. Q5 table: all budgets, both tuning modes; population SD across users.
    q5 = read(Q5); participants = q5["per_participant"]
    values = []
    for prefix in ["all", "head"]:
        keys = ["base"] + [f"{prefix}_{budget}min" for budget in [1, 2, 5]]
        row = []
        for key in keys:
            scores = [p[key]["bite_f1"] for p in participants]
            row.append(f"{statistics.mean(scores):.3f} ± {statistics.pstdev(scores):.3f}")
        values.append(row)
    fig, ax = plt.subplots(figsize=(14, 3.6), layout="constrained"); ax.axis("off")
    cells = [["Whole-model F1", *values[0]], ["Final-layer F1", *values[1]]]
    table = ax.table(cellText=cells, colLabels=["Labelled minutes", "0", "1", "2", "5"],
                     cellLoc="center", colWidths=[.24, .19, .19, .19, .19], loc="center")
    table.auto_set_font_size(False); table.set_fontsize(18); table.scale(1, 2.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5de"); cell.set_linewidth(.6)
        cell.set_facecolor("#eee6eb" if r == 0 else PALE if r % 2 else "white")
        cell.set_text_props(color=BURGUNDY if r == 0 else NAVY, weight="bold" if r == 0 or c == 0 else "normal")
    ax.set_title("Personalization: mean bite F1 ± SD", loc="left", color=BURGUNDY, fontsize=26, fontweight="bold")
    save(fig, "04_q5_personalization", [Q5],
         f"Mean ± population SD across {len(participants)} users. 0 minutes is the unadapted baseline; separate seven-fold protocol.")

    # 5. Timeline: model intervals and approximate wearer-reported activity.
    trial = read(TRIAL)
    activity, events = trial["reported_activity"], trial["gesture_results"]["events"]
    start, stop = activity["start_s_approx"], activity["last_bite_s_approx"]
    fig, ax = plt.subplots(figsize=(12, 3.8), layout="constrained")
    ax.axvspan(start, stop, color="#e5eef4", zorder=0, label="Reported eating period (approx.)")
    for kind, lane, color in [("bite", 1, ORANGE), ("sip", 0, NAVY)]:
        intervals = [(e["start"], e["end"] - e["start"]) for e in events if e["type"] == kind]
        ax.broken_barh(intervals, (lane-.18, .36), facecolors=color)
    counts = trial["gesture_results"]["counts"]
    ax.set_yticks([0, 1], [f"Sips ({counts['sip']})", f"Bites ({counts['bite']})"])
    ax.set_ylim(-.5, 1.9); ax.set_xlim(start-15, stop+15)
    ax.set_xticks(np.arange(start-15, stop+16, 15))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{int(t)//60}:{int(t)%60:02d}"))
    ax.set_xlabel("Recording time (min:sec)"); ax.legend(loc="upper right", frameon=False)
    axes_style(ax, "Watch: predicted bite and sip events")
    save(fig, "05_watch_gesture_timeline", [TRIAL],
         "Bars are model predictions. Shading is approximate wearer-reported eating/drinking, not independent annotations.")

    # 6. Use smoothed decision scores, never raw window outputs, for the threshold plot.
    meal = trial["clemson_results"]; windows = meal["window_scores"]
    times = [w["available_after_sample_s"] / 60 for w in windows]
    scores = [w["smoothed_probability"] for w in windows]
    fig, ax = plt.subplots(figsize=(12, 4.4), layout="constrained")
    ax.plot(times, scores, color=NAVY, marker="o", linewidth=2.5, label="Decision score")
    ax.axhline(meal["start_threshold"], color=ORANGE, linestyle="--", linewidth=2,
               label=f"Start threshold ({meal['start_threshold']:g})")
    ax.set_ylim(0, .6); ax.set_xticks([6, 9, 12, 15, 18])
    ax.set_xlabel("Recording time (min)"); ax.set_ylabel("Clemson score")
    ax.yaxis.grid(True, color="#e4e9ed")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2)
    axes_style(ax, "Watch: no eating episode declared")
    ax.set_title("Watch: no eating episode declared", fontsize=26, fontweight="bold", color=BURGUNDY, loc="left", pad=64)
    save(fig, "06_watch_clemson_scores", [TRIAL],
         "Used decision scores at their actual availability times; peak remained below the saved start threshold.")

    # 7. Schematic of implemented data flow, not a measured experiment figure.
    profiles, meal_config = read(PROFILES), read(MEAL_CONFIG)
    fd_rate = profiles["targets"]["fd1"]["rate_hz"]
    meal_rate = profiles["targets"]["clemson"]["rate_hz"]
    window = meal_config["window_samples"] / meal_rate / 60
    stride = meal_config["stride_samples"] / meal_rate / 60
    fig, ax = plt.subplots(figsize=(13, 6.7), layout="constrained")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    def box(x, y, w, h, text):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", facecolor=PALE,
                                    edgecolor="#cbd5de", linewidth=1.2))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=18, color=NAVY)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle":"->", "color":GRAY, "lw":2})

    box(.01, .78, .23, .12, "Apple Watch")
    box(.37, .78, .26, .12, "Paired iPhone")
    box(.76, .78, .23, .12, "Computer / server")
    arrow(.24, .84, .37, .84); arrow(.63, .84, .76, .84)
    box(.12, .50, .76, .16, "3-axis acceleration + rotation\nUnit conversion, resampling and training-set normalization")
    arrow(.87, .78, .87, .66)
    box(.01, .06, .46, .29, f"Gesture models ({fd_rate:g} Hz)\nCNN / CNN-GRU / Transformer\nBites, sips, counts and eating pace")
    box(.53, .06, .46, .29, f"Episode CNN ({meal_rate:g} Hz)\n{window:g}-min windows; {stride:g}-min updates\nEating fraction → thresholds → episodes")
    arrow(.24, .50, .24, .35); arrow(.76, .50, .76, .35)
    ax.set_title("System pipeline", loc="left", color=BURGUNDY, fontsize=26, fontweight="bold")
    save(fig, "07_system_pipeline", [PROFILES, MEAL_CONFIG],
         "Illustration of the implemented live workflow; inference runs on a computer/server, not on the watch.")

    manifest = {"description":"Poster figures redrawn from saved repository results; no new training or evaluation.",
                "source_sha256":source_files, "figures":figures}
    (out / "sources.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated {len(figures)} figures in {out}")


if __name__ == "__main__":
    main()
