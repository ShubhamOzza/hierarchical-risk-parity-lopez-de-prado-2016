"""Write reports/card.json, the portfolio card, from results.json.

The thumbnail draws each method's variance relative to HRP's, in the simulation and on 49 industries, from the stored
results, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Reproduced Lopez de Prado's Hierarchical Risk Parity example to rounding and his Monte Carlo closely (minimum "
        "variance {{results.mc.cla_excess:.0%}} riskier than HRP), then tested it on the Kenneth French 10 and 49 industry "
        "portfolios. On real returns minimum variance had the lowest volatility ({{results.real.ind49.stats.cla.vol:.1%}} against "
        "HRP's {{results.real.ind49.stats.hrp.vol:.1%}} on 49 industries); a post hoc run shows the paper's one-day shocks drive "
        "its result. {{results.n_pass}} of {{results.n_claims}} pre-registered claims hold.")

COL = {"cla": "#f47230", "ivp": "#00b894", "hrp": "#257de0"}


def thumb(ctx: dict) -> str:
    r = ctx["results"]
    sim = {k: r["mc"]["var"][k] / r["mc"]["var"]["hrp"] for k in ("cla", "ivp", "hrp")}
    real = {k: r["real"]["ind49"]["stats"][k]["var_daily"] / r["real"]["ind49"]["stats"]["hrp"]["var_daily"] for k in ("cla", "ivp", "hrp")}
    top = max(list(sim.values()) + list(real.values()))
    y = lambda v: 140 - v / top * 100  # noqa: E731
    parts = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
             '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
             'text-anchor="middle">VARIANCE RELATIVE TO HRP</text>']
    for g, (lab, vals) in enumerate((("simulation", sim), ("49 industries", real))):
        x0 = 40 + g * 140
        for i, k in enumerate(("cla", "ivp", "hrp")):
            x = x0 + i * 32
            parts.append(f'<rect x="{x}" y="{y(vals[k]):.1f}" width="26" height="{140 - y(vals[k]):.1f}" rx="2" fill="{COL[k]}"/>')
            parts.append(f'<text x="{x + 13}" y="152" font-family="IBM Plex Mono,monospace" font-size="7" '
                         f'fill="rgba(20,30,20,.6)" text-anchor="middle">{k.upper()}</text>')
        parts.append(f'<text x="{x0 + 45}" y="30" font-family="IBM Plex Mono,monospace" font-size="7.5" '
                     f'fill="rgba(20,30,20,.6)" text-anchor="middle">{lab}</text>')
    parts.append(f'<line x1="30" y1="{y(1):.1f}" x2="300" y2="{y(1):.1f}" stroke="rgba(20,30,20,.35)" stroke-dasharray="3 3"/>')
    parts.append("</svg>")
    return "".join(parts)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Replication",
            "title": "Does Hierarchical Risk Parity Beat Minimum Variance? Replicating Lopez de Prado (2016)",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "SciPy", "hierarchical clustering", "Kenneth French data"],
            "page": "projects/hierarchical-risk-parity-lopez-de-prado-2016.html",
            "thumb": thumb(ctx)}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
