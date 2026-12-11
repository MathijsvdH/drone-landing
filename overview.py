import argparse
import datetime
import html
import math
import subprocess
from pathlib import Path

import pandas as pd

# One page with every result table, built from the evaluation CSVs (never typed over from the logs), so it can be
# shown as is and regenerated after every new test: uv run overview.py

FAST_PID = "results/pid/eval/pid_ff_rate0.08_vmax10_accelobs_guard2_gains_"
CAM_PID = FAST_PID + "cam_{level}_filter_seed{seed}_n{n}_pad4-6.94_drag_follow_pps_sens-{sens}_egain{gain}.csv"
RUN20 = ["results/20_fast_25kmh", "results/20_fast_25kmh_seed1", "results/20_fast_25kmh_seed2"]
RUN20_CHOSEN = ["4000k", "4000k", "2700k"]

INTRO = """
A landing counts when the touchdown speed is below 0.5 m/s and the drone is within 10 cm of the pad centre.
The agent (PPO) and the PID always fly the same episodes: the same seed gives the same start position, pad speed and
heading (and, in stage cam, the same sensor errors). <b>Validation</b> seeds are used to choose things (a checkpoint, a
gain); <b>test</b> seeds are fresh, reserved per stage, and each test is run once. Success has a 95% Wilson interval:
0 failures in 10,000 episodes still only shows a failure rate below 0.04%.
"""

SECTIONS = [
    {
        "title": "Stage slow: pad at 0.2-0.5 m/s",
        "kind": "test",
        "note": "Run 8, three training seeds, chosen checkpoints, 10,000 test episodes each.",
        "rows": [
            ("Run 8, seed 0 (3.0M)", "final/tests/slow/run08_seed0_3000k_seed40000_n10000.csv.gz"),
            ("PID", "final/tests/slow/pid_seed40000_n10000.csv.gz"),
            ("Run 8, seed 1 (4.2M)", "final/tests/slow/run08_seed1_4200k_seed50000_n10000.csv.gz"),
            ("Run 8, seed 2 (3.9M)", "final/tests/slow/run08_seed2_3900k_seed50000_n10000.csv.gz"),
        ],
    },
    {
        "title": "Stage fast: vehicle at 4-25 km/h, landing guard v2",
        "kind": "test",
        "note": "Run 20, three training seeds. The PID flies through the same rate limiter and landing guard.",
        "rows": [
            ("Run 20, seed 0 (4.0M)", "final/tests/fast_25kmh/run20_seed0_4000k_seed220000_n10000.csv.gz"),
            ("PID", "final/tests/fast_25kmh/pid_guard2_seed220000_n10000.csv.gz"),
            ("Run 20, seed 1 (4.0M)", "final/tests/fast_25kmh/run20_seed1_4000k_seed230000_n10000.csv.gz"),
            ("Run 20, seed 2 (2.7M)", "final/tests/fast_25kmh/run20_seed2_2700k_seed230000_n10000.csv.gz"),
            ("PID", "final/tests/fast_25kmh/pid_guard2_seed230000_n10000.csv.gz"),
        ],
    },
    {
        "title": "Stage fast at 30 km/h (closed, kept as a finding)",
        "kind": "test",
        "note": "At the Crazyflie's top speed the agent keeps a tail of failures; the PID does not.",
        "rows": [
            ("Run 14, no guard (4.4M)", "final/tests/fast_30kmh/run14_4400k_seed60000_n10000_noguard.csv.gz"),
            ("PID, no guard", "final/tests/fast_30kmh/pid_seed60000_n10000_noguard.csv.gz"),
            ("Run 19, guard v2 (4.1M)", "final/tests/fast_30kmh/run19_4100k_seed160000_n10000_guard2.csv.gz"),
            ("PID, guard v2", "final/tests/fast_30kmh/pid_guard2_seed160000_n10000.csv.gz"),
        ],
    },
    {
        "title": "Stage cam: test, realistic sensors, guard enforced (strict) with a 1.5x descent limit",
        "kind": "test",
        "note": "The landing guard's limit holds after the rate limiter for both controllers, and allows 1.5x its "
                "designed descent speed through the camera's blind zone (chosen on validation, 2026-12-11). Run 20 "
                "+ filter (gain 0.6) vs PID + filter (cam_realistic gains). Fresh seeds 240000-249999.",
        "rows": [
            ("Run 20 + filter, seed 0", "results/compare/2026-12-11_cam_test_guard15/run20_seed0.csv"),
            ("Run 20 + filter, seed 1", "results/compare/2026-12-11_cam_test_guard15/run20_seed1.csv"),
            ("Run 20 + filter, seed 2", "results/compare/2026-12-11_cam_test_guard15/run20_seed2.csv"),
            ("PID + filter", "results/compare/2026-12-11_cam_test_guard15/pid.csv"),
        ],
    },
    {
        "title": "Stage cam: first test, realistic sensors, guard as designed (not enforced after the rate limiter)",
        "kind": "test",
        "note": "Run 20 (trained with perfect information) gets the same filtered position estimate as the PID "
                "(filter gain 0.6). Reserved cam seeds 80000-89999. The agent's advantage here came from descending "
                "through the blind zone faster than the guard's limit (experiments.md 2026-12-11).",
        "rows": [
            ("Run 20 + filter, seed 0", f"{RUN20[0]}/eval/4000k_filter_seed80000_n10000_sens-realistic_egain0.6.csv"),
            ("Run 20 + filter, seed 1", f"{RUN20[1]}/eval/4000k_filter_seed80000_n10000_sens-realistic_egain0.6.csv"),
            ("Run 20 + filter, seed 2", f"{RUN20[2]}/eval/2700k_filter_seed80000_n10000_sens-realistic_egain0.6.csv"),
            ("PID + filter", CAM_PID.format(level="realistic", seed=80000, n=10000, sens="realistic", gain=0.6)),
        ],
    },
    {
        "title": "Stage cam: robustness without training, per sensor level",
        "kind": "validation",
        "note": "1000 validation episodes (seeds 100000-100999), run 20 seed 0. \"Raw fix\": the agent sees the "
                "last camera position, which freezes when the marker is lost. \"+ filter\": it sees the PID's "
                "filtered estimate. Filter gains chosen per level on seeds 500-599.",
        "rows": [
            ("mild: run 20, raw fix", f"{RUN20[0]}/eval/4000k_seed100000_n1000_sens-mild_egain1.csv"),
            ("mild: run 20 + filter", f"{RUN20[0]}/eval/4000k_filter_seed100000_n1000_sens-mild_egain1.csv"),
            ("mild: PID + filter", CAM_PID.format(level="mild", seed=100000, n=1000, sens="mild", gain=0.3)),
            ("realistic: run 20, raw fix", f"{RUN20[0]}/eval/4000k_seed100000_n1000_sens-realistic_egain0.3.csv"),
            ("realistic: run 20 + filter", f"{RUN20[0]}/eval/4000k_filter_seed100000_n1000_sens-realistic_egain0.6.csv"),
            ("realistic: PID + filter",
             CAM_PID.format(level="realistic", seed=100000, n=1000, sens="realistic", gain=0.6)),
            ("harsh: run 20, raw fix", f"{RUN20[0]}/eval/4000k_seed100000_n1000_sens-harsh_egain0.1.csv"),
            ("harsh: run 20 + filter", f"{RUN20[0]}/eval/4000k_filter_seed100000_n1000_sens-harsh_egain1.csv"),
            ("harsh: PID + filter", CAM_PID.format(level="harsh", seed=100000, n=1000, sens="harsh", gain=0.6)),
        ],
    },
    {
        "title": "Stage cam: which sensor hurts (realistic, one error source at a time)",
        "kind": "validation",
        "note": "Same 1000 validation episodes; the other two sensors are perfect.",
        "rows": [
            ("camera: run 20, raw fix", f"{RUN20[0]}/eval/4000k_seed100000_n1000_sens-realistic-camera_egain0.3.csv"),
            ("camera: run 20 + filter",
             f"{RUN20[0]}/eval/4000k_filter_seed100000_n1000_sens-realistic-camera_egain0.6.csv"),
            ("camera: PID + filter",
             CAM_PID.format(level="realistic", seed=100000, n=1000, sens="realistic-camera", gain=0.6)),
            ("datalink: run 20, raw fix",
             f"{RUN20[0]}/eval/4000k_seed100000_n1000_sens-realistic-datalink_egain0.3.csv"),
            ("datalink: PID + filter",
             CAM_PID.format(level="realistic", seed=100000, n=1000, sens="realistic-datalink", gain=0.6)),
            ("own velocity: run 20, raw fix",
             f"{RUN20[0]}/eval/4000k_seed100000_n1000_sens-realistic-own_velocity_egain0.3.csv"),
            ("own velocity: PID + filter",
             CAM_PID.format(level="realistic", seed=100000, n=1000, sens="realistic-own_velocity", gain=0.6)),
        ],
    },
]

# Checkpoint choice: every saved checkpoint from 2.5M to 5M on the validation seeds; the outlined one was tested.
CHECKPOINT_RUNS = [
    {
        "title": "Run 8 (stage slow), 100 episodes on seeds 500-599",
        "seeds": [(f"seed {i}", f"results/{run}/val/model_{{k}}000_steps.csv", chosen)
                  for i, (run, chosen) in enumerate(zip(["08_slow_soft", "08_slow_soft_seed1", "08_slow_soft_seed2"],
                                                        [3000, 4200, 3900]))],
    },
    {
        "title": "Run 20 (stage fast, 25 km/h), 1000 episodes on seeds 100000-100999",
        "seeds": [(f"seed {i}", f"{run}/val/{{k}}k_seed100000_n1000.csv", int(chosen[:-1]))
                  for i, (run, chosen) in enumerate(zip(RUN20, RUN20_CHOSEN))],
    },
]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    ok = int(df["success"].sum())
    low, high = wilson(ok, n)
    failures = df.loc[~df["success"], "outcome"].value_counts()
    touched = df[df["outcome"].isin(["landed", "bad_landing"])]
    landed = df[df["success"]]
    # Two decimals from 10,000 episodes on, or 2 failures in 10,000 would print as 100.0%
    pct = ".2%" if n >= 10000 else ".1%"
    row = {
        "seeds": f"{df['seed'].min()}-{df['seed'].max()}",
        "n": f"{n:,}",
        "success": f"{ok / n:{pct}}",
        "ci": f"{low:{pct}}-{high:{pct}}",
        "fail": f"{n - ok}",
        "why": ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in failures.items()),
        "v_med": f"{touched['touchdown_speed'].median():.2f}",
        "v_p99": f"{touched['touchdown_speed'].quantile(0.99):.2f}",
        "v_max": f"{touched['touchdown_speed'].max():.2f}",
        "off_med": f"{touched['touchdown_offset'].median() * 100:.1f}",
        "off_max": f"{touched['touchdown_offset'].max() * 100:.1f}",
        "time": f"{landed['duration_s'].median():.1f}",
        "rate": ok / n,
    }
    # Only stage cam CSVs have the estimate columns; NaN elsewhere (perfect information)
    if "estimate_error_end" in df and df["estimate_error_end"].notna().any():
        row["est"] = f"{df['estimate_error_end'].median() * 100:.1f}"
    return row


def read(path: str) -> pd.DataFrame | None:
    return pd.read_csv(path) if Path(path).exists() else None


COLUMNS = [
    ("", "label"), ("Seeds", "seeds"), ("Episodes", "n"), ("Success", "success"), ("95% interval", "ci"),
    ("Failures", "fail"), ("Failure types", "why"), ("Touchdown m/s<br>median", "v_med"), ("p99", "v_p99"),
    ("max", "v_max"), ("Offset cm<br>median", "off_med"), ("max", "off_max"), ("Time s<br>median", "time"),
    ("Estimate error<br>at touchdown, cm", "est"),
]


def rate_class(rate: float) -> str:
    if rate >= 1.0:
        return "good"
    return "ok" if rate >= 0.95 else "bad"


def section_html(section: dict) -> str:
    rows = []
    for label, path in section["rows"]:
        df = read(path)
        if df is None:
            rows.append({"label": label, "missing": path})
            continue
        rows.append({"label": label, "path": path, **summarize(df)})
    has_est = any("est" in r for r in rows)
    columns = [c for c in COLUMNS if has_est or c[1] != "est"]
    head = "".join(f"<th>{name}</th>" for name, _ in columns)
    body = []
    for r in rows:
        is_pid = "PID" in r["label"]
        if "missing" in r:
            body.append(f'<tr class="pending"><td>{html.escape(r["label"])}</td>'
                        f'<td colspan="{len(columns) - 1}">not run yet</td></tr>')
            continue
        cells = []
        for _, key in columns:
            value = html.escape(str(r.get(key, ""))) if key != "label" else html.escape(r["label"])
            cls = f' class="{rate_class(r["rate"])}"' if key in ("success", "fail") else ""
            title = f' title="{html.escape(r["path"])}"' if key == "label" else ""
            cells.append(f"<td{cls}{title}>{value}</td>")
        body.append(f'<tr class="{"pid" if is_pid else "agent"}">' + "".join(cells) + "</tr>")
    badge = f'<span class="badge {section["kind"]}">{section["kind"]}</span>'
    return (f'<section><h2>{html.escape(section["title"])} {badge}</h2><p class="note">{html.escape(section["note"])}'
            f'</p><div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'
            f"</div></section>")


def checkpoint_html(run: dict) -> str:
    grid = {}
    for name, pattern, chosen in run["seeds"]:
        for k in range(2500, 5001, 100):
            df = read(pattern.format(k=k))
            if df is not None:
                grid.setdefault(name, {})[k] = (df["success"].mean(), int((~df["success"]).sum()), k == chosen)
    if not grid:
        return ""
    ks = sorted({k for cells in grid.values() for k in cells})
    head = "".join(f"<th>{k / 1000:g}</th>" for k in ks)
    body = []
    for name, cells in grid.items():
        tds = []
        for k in ks:
            if k not in cells:
                tds.append("<td></td>")
                continue
            rate, failures, chosen = cells[k]
            # Failures, not success: at 99.9% the differences that decide the choice are in the failure count
            tds.append(f'<td class="{rate_class(rate)}{" chosen" if chosen else ""}" '
                       f'title="{k / 1000:g}M: {rate:.1%} success">{failures}</td>')
        body.append(f"<tr><th>{name}</th>{''.join(tds)}</tr>")
    return (f'<h3>{html.escape(run["title"])}</h3><div class="scroll"><table class="grid"><thead><tr><th>checkpoint '
            f"(M steps)</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>")


STYLE = """
body { font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: #1d2433; background: #f6f7f9;
       margin: 0; padding: 32px; }
main { max-width: 1280px; margin: 0 auto; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 0 0 4px; display: flex; align-items: center; gap: 10px; }
h3 { font-size: 14px; margin: 18px 0 6px; }
.meta { color: #6b7385; margin: 0 0 16px; }
.intro, section { background: #fff; border: 1px solid #e2e5eb; border-radius: 8px; padding: 18px 22px;
                  margin-bottom: 18px; }
.note { color: #4a5266; margin: 0 0 12px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; white-space: nowrap; }
th, td { padding: 5px 10px; text-align: right; border-bottom: 1px solid #edf0f4; }
th { font-weight: 600; color: #4a5266; font-size: 12px; vertical-align: bottom; }
td:first-child, th:first-child { text-align: left; }
tr.pid td:first-child { color: #6a3fb5; }
tr.pending td { color: #9aa1b0; font-style: italic; }
td.good { color: #18794e; font-weight: 600; }
td.ok { color: #a35c00; font-weight: 600; }
td.bad { color: #c22f2f; font-weight: 600; }
.grid td { min-width: 34px; text-align: center; font-size: 12px; padding: 4px 3px; }
.grid td.good { background: #e3f4ea; }
.grid td.ok { background: #fdf1dc; }
.grid td.bad { background: #fbe2e2; }
.grid td.chosen { outline: 2px solid #1d2433; outline-offset: -2px; }
.badge { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; padding: 2px 7px;
         border-radius: 4px; }
.badge.test { background: #e0ebff; color: #1f4fae; }
.badge.validation { background: #efe7fb; color: #6a3fb5; }
@media print { body { background: #fff; padding: 0; } section, .intro { break-inside: avoid; } }
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build results/overview.html from the evaluation CSVs.")
    parser.add_argument("--out", type=Path, default=Path("results/overview.html"))
    args = parser.parse_args()

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    checkpoints = "".join(checkpoint_html(run) for run in CHECKPOINT_RUNS)
    page = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Drone landing: results</title>'
        f"<style>{STYLE}</style></head><body><main>"
        f"<h1>Drone landing on a moving platform: PPO vs PID</h1>"
        f'<p class="meta">Generated {stamp} from the evaluation CSVs (commit {commit}) by overview.py. '
        f"Hover a row label to see its CSV.</p>"
        f'<div class="intro">{INTRO}</div>'
        + "".join(section_html(s) for s in SECTIONS)
        + f'<section><h2>Checkpoint choice <span class="badge validation">validation</span></h2>'
        f'<p class="note">Failures of every checkpoint on the validation seeds (hover for the success rate); the '
        f"outlined one was chosen and tested. Rule: highest success, then lowest max touchdown speed.</p>"
        f"{checkpoints}</section>"
        f"</main></body></html>"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
