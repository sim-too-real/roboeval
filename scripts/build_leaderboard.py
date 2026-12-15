"""Generate a static HTML leaderboard from results/*.json.

Reads every ``results/*.json`` file that validates against the roboeval
schema, groups by suite, sorts by ``success_rate`` (or the suite's first
``higher_is_better=True`` metric), and writes a single self-contained
``leaderboard.html`` to the repo root.

No JS frameworks, no external CDNs, no DB. Open the file in a browser
or publish it to GitHub Pages.

Usage::

    python scripts/build_leaderboard.py
    python scripts/build_leaderboard.py --out site/index.html
"""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from roboeval.hashing import content_hash
from roboeval.schema import EvalResult


def _load_results(
    results_dir: Path, include_dummy: bool = False
) -> list[tuple[Path, EvalResult]]:
    out: list[tuple[Path, EvalResult]] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            result = EvalResult.model_validate(data)
        except Exception as e:  # noqa: BLE001 — we want to surface bad files, not crash
            print(f"[skip] {path.name}: {e}")
            continue
        if not include_dummy and result.suite_id == "dummy":
            continue
        out.append((path, result))
    return out


def _primary_metric(result: EvalResult) -> tuple[str, float, str, bool] | None:
    """Pick the metric to sort by. Prefers ``success_rate``."""
    metrics = list(result.metrics)
    if not metrics:
        return None
    for m in metrics:
        if m.name == "success_rate":
            return (m.name, float(m.value), m.unit, m.higher_is_better)
    m = metrics[0]
    return (m.name, float(m.value), m.unit, m.higher_is_better)


def _row(path: Path, result: EvalResult) -> dict[str, Any]:
    pm = _primary_metric(result)
    return {
        "policy": result.policy_id,
        "policy_revision": result.policy_revision,
        "suite": result.suite_id,
        "suite_revision": result.suite_revision,
        "n_episodes": len(result.episodes),
        "primary_metric": pm,
        "all_metrics": [
            {
                "name": m.name,
                "value": float(m.value),
                "unit": m.unit,
                "higher_is_better": m.higher_is_better,
            }
            for m in result.metrics
        ],
        "wallclock_s": result.wallclock_s,
        "started_at": result.started_at,
        "git_commit": (result.manifest.git_commit or "")[:8] if result.manifest else "",
        "gpu": (result.manifest.gpu_model or "") if result.manifest else "",
        "content_hash": content_hash(result),
        "result_file": path.name,
    }


def _fmt(v: float, unit: str) -> str:
    if unit == "fraction":
        return f"{v * 100:.1f}%"
    if unit == "steps":
        return f"{v:.1f}"
    return f"{v:.3g}"


def _render_html(rows_by_suite: dict[str, list[dict[str, Any]]]) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sections: list[str] = []
    for suite in sorted(rows_by_suite):
        rows = rows_by_suite[suite]
        # Sort by primary metric, respecting higher_is_better.
        def sort_key(r: dict[str, Any]) -> float:
            pm = r["primary_metric"]
            if pm is None:
                return float("-inf")
            value = pm[1]
            return -value if pm[3] else value  # negate so descending puts best first
        rows = sorted(rows, key=sort_key)

        body_rows: list[str] = []
        for rank, r in enumerate(rows, start=1):
            pm = r["primary_metric"]
            primary_str = _fmt(pm[1], pm[2]) if pm else "—"
            metrics_str = " · ".join(
                f"{html.escape(m['name'])}={_fmt(m['value'], m['unit'])}"
                for m in r["all_metrics"]
                if m["name"] != (pm[0] if pm else None)
            )
            body_rows.append(
                "<tr>"
                f"<td class='rank'>{rank}</td>"
                f"<td class='policy'><strong>{html.escape(r['policy'])}</strong>"
                f"<br><span class='rev'>{html.escape(r['policy_revision'])}</span></td>"
                f"<td class='primary'>{primary_str}</td>"
                f"<td class='n'>{r['n_episodes']}</td>"
                f"<td class='metrics'>{metrics_str}</td>"
                f"<td class='gpu'>{html.escape(r['gpu'])}</td>"
                f"<td class='hash'><code>{html.escape(r['content_hash'][:19])}…</code></td>"
                f"<td class='file'><a href='results/{html.escape(r['result_file'])}'>"
                f"{html.escape(r['result_file'])}</a></td>"
                "</tr>"
            )

        sections.append(
            f"<section><h2>{html.escape(suite)}</h2>"
            "<table>"
            "<thead><tr>"
            "<th>#</th><th>Policy</th><th>Score</th><th>n</th>"
            "<th>Other metrics</th><th>GPU</th><th>Content hash</th><th>Result</th>"
            "</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table></section>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>roboeval — leaderboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {{
    --fg: #1a1a1a; --muted: #666; --bg: #fafafa; --row: #fff;
    --border: #e5e5e5; --accent: #0b5fff;
  }}
  body {{ font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
         color: var(--fg); background: var(--bg); margin: 0;
         padding: 2rem 1rem; }}
  main {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ margin: 0 0 .25rem; font-size: 1.75rem; }}
  .sub {{ color: var(--muted); margin: 0 0 2rem; }}
  h2 {{ margin: 2rem 0 .5rem; font-size: 1.15rem;
        font-family: ui-monospace, "SF Mono", Menlo, monospace; }}
  table {{ width: 100%; border-collapse: collapse;
           background: var(--row); border: 1px solid var(--border);
           border-radius: 6px; overflow: hidden; }}
  th, td {{ padding: .55rem .75rem; text-align: left;
            border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ background: #f4f4f4; font-weight: 600; font-size: .85rem;
        text-transform: uppercase; letter-spacing: .03em; color: var(--muted); }}
  tr:last-child td {{ border-bottom: none; }}
  td.rank {{ width: 2.5rem; color: var(--muted); }}
  td.primary {{ font-weight: 700; font-size: 1.05rem; }}
  td.n {{ width: 3rem; color: var(--muted); }}
  td.metrics {{ color: var(--muted); font-size: .9rem; }}
  td.gpu {{ font-size: .85rem; color: var(--muted); white-space: nowrap; }}
  .rev {{ color: var(--muted); font-size: .8rem;
          font-family: ui-monospace, "SF Mono", Menlo, monospace;
          word-break: break-all; }}
  td.hash code {{ font-size: .8rem; color: var(--muted); }}
  td.file a {{ color: var(--accent); text-decoration: none; }}
  td.file a:hover {{ text-decoration: underline; }}
  footer {{ margin-top: 3rem; color: var(--muted); font-size: .85rem;
            text-align: center; }}
  footer a {{ color: var(--accent); }}
</style>
</head>
<body><main>
<h1>roboeval leaderboard</h1>
<p class="sub">
  Each row links to a JSON result file with a full reproducibility
  manifest (pip&nbsp;freeze, GPU, driver, seed, command, git&nbsp;SHA).
  Re-verify any number with
  <code>roboeval&nbsp;validate&nbsp;results/&lt;file&gt;</code>.
</p>
{''.join(sections)}
<footer>
  Generated {generated} ·
  <a href="https://github.com/ActuallyIR/roboeval">github.com/ActuallyIR/roboeval</a>
</footer>
</main></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing *.json result files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("leaderboard.html"),
        help="Where to write the leaderboard HTML.",
    )
    parser.add_argument(
        "--include-dummy",
        action="store_true",
        help="Include results from the synthetic 'dummy' suite (off by default).",
    )
    args = parser.parse_args()

    results = _load_results(args.results_dir, include_dummy=args.include_dummy)
    rows_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path, result in results:
        rows_by_suite[result.suite_id].append(_row(path, result))

    html_text = _render_html(rows_by_suite)
    args.out.write_text(html_text, encoding="utf-8")
    n = sum(len(v) for v in rows_by_suite.values())
    print(f"wrote {args.out} ({n} results across {len(rows_by_suite)} suite(s))")


if __name__ == "__main__":
    main()
