# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""A coaching report as one self-contained page: opens in any browser, prints to paper or PDF."""
from __future__ import annotations

from html import escape

CSS = """
*{box-sizing:border-box}body{margin:0;background:#eef1f3;color:#17212b;font:15px/1.5 system-ui,"Segoe UI",Roboto,sans-serif}
main{max-width:800px;margin:24px auto;background:#fff;padding:36px 42px;border-radius:10px}
h1{font-size:26px;line-height:1.2;margin:0}h2{font-size:18px;margin:28px 0 8px}h3{font-size:15px;margin:14px 0 2px}p{margin:0 0 8px}
.muted{color:#5b6975}.small{font-size:13px}.lead{font-size:18px;font-weight:600;margin:22px 0 6px}
.top{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}.grade{text-align:center;border:2px solid #17212b;border-radius:10px;padding:6px 16px}
.grade b{display:block;font-size:30px;line-height:1.2}.item{break-inside:avoid}.drill{border-left:3px solid #00806a;padding-left:10px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:6px 34px}
table{border-collapse:collapse;width:100%}td{padding:4px 0;border-bottom:1px solid #dde3e7}td:last-child{text-align:right;font-variant-numeric:tabular-nums}
svg{display:block;width:100%;max-width:340px;height:auto}button{font:inherit;padding:8px 16px;border-radius:7px;border:0;background:#00806a;color:#fff;cursor:pointer}
.bar{max-width:800px;margin:24px auto 0;display:flex;gap:12px;align-items:center}
@media(max-width:600px){main{padding:22px 18px;margin:12px 0}.bar{margin:12px}}
@media print{body{background:#fff}.bar{display:none}main{margin:0;padding:0;max-width:none}@page{margin:16mm}}
"""


def page(result: dict, player: str, report: dict, video: str, date: str) -> str:
    p = next(q for q in result["players"] if q["id"] == player)
    e = lambda v: escape(str(v))
    who = p["name"] or (f"#{p['number']}" if p["number"] else p["id"])
    facts = [f"#{p['number']}" if p["number"] and p["name"] else "", p["description"] if p["description"] != p["id"] else ""]
    grade = p["grade"]

    def items(title, rows):
        if not rows:
            return ""
        return f"<section><h2>{title}</h2>" + "".join(
            f'<div class="item"><h3>{e(r["title"])}</h3><p>{e(r["detail"])}</p>'
            + (f'<p class="drill"><b>Drill:</b> {e(r["drill"])}</p>' if r.get("drill") else "") + "</div>" for r in rows) + "</section>"

    parts = "".join(f"<tr><td>{e(q['name'])}<br><span class='muted small'>{e(q['why'])}</span></td><td>{e(q['letter'])} ({q['score']})</td></tr>"
                    for q in grade["parts"])
    chart = _chart(result, player)
    numbers = "".join(f"<tr><td>{k}</td><td>{e(v)}</td></tr>" for k, v in _numbers(p["stats"], result["solo"]))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Coaching report: {e(who)}</title><style>{CSS}</style></head><body>
<div class="bar"><button onclick="print()">Print or save as PDF</button></div>
<main><div class="top"><div><h1>{e(who)}</h1><p class="muted">{e(' · '.join(f for f in facts if f))}</p>
<p class="muted small">Coaching report · {e(video)}, {result['start']:.0f}–{result['end']:.0f} s · {e(date)}</p></div>
<div class="grade"><b>{e(grade['letter'])}</b><span class="small">{'provisional' if grade['provisional'] else 'grade'}</span></div></div>
<p class="lead">{e(report['headline'])}</p><p>{e(report['summary'])}</p>
{items('Strengths', report['strengths'])}{items('To improve', report['improvements'])}
<div class="two"><section class="item"><h2>Key numbers</h2><table>{numbers}</table></section>
{f'<section class="item"><h2>Shot chart</h2>{chart}<p class="muted small">● made&nbsp;&nbsp; ✕ missed</p></section>' if chart else ''}</div>
{f'<section><h2>How the grade was made</h2><table>{parts}</table></section>' if parts else ''}
<h2>Limits</h2><p>{e(report['caveats'])}</p>
<p class="muted small">Written by an AI model from measurements taken automatically from video. Positions, distances and angles are estimates.</p>
</main></body></html>
"""


def _numbers(s: dict, solo: bool) -> list[tuple[str, str]]:
    split = lambda x: f"{x['made']}/{x['attempts']} ({x['pct']:.0f}%)" if x["attempts"] else None
    unit = lambda v, u: None if v is None else f"{v}{u}"
    rows = [("Points", s["points"]), ("Field goals", split(s["fg"])), ("Three-pointers", split(s["three"])),
            ("Free throws", split(s["ft"])), ("Best streak", s["best_streak"] or None), ("Entry angle", unit(s["entry_angle"], "°")),
            ("Release angle", unit(s["release_angle"], "°"))]
    if not solo:
        rows += [("Assists", s["assists"]), ("Passes completed", s["passes"]), ("Rebounds", s["rebounds"]), ("Steals", s["steals"]),
                 ("Blocks", s["blocks"]), ("Turnovers", s["turnovers"])]
    rows += [("Distance covered", unit(s["distance_m"], " m")), ("Top speed", unit(s["top_speed"], " m/s")),
             ("Time with the ball", unit(s["possession_s"], " s")), ("Time on screen", unit(s["time_visible"], " s"))]
    return [(k, v) for k, v in rows if v is not None]


def _chart(result: dict, player: str) -> str:
    """The same view as on the page: y is flipped because it points away from the camera."""
    shots = [s for s in result["shots"] if s["player"] == player and s["court"]]
    if not shots or not result["calibration"]["ok"]:
        return ""
    c = result["court"]
    L, W = c["length"], c["width"]
    left = sum(s["court"][0] < L / 2 for s in shots)
    x0, w = (-1, L / 2 + 2) if left == len(shots) else (L / 2 - 1, L / 2 + 2) if left == 0 else (-1, L + 2)
    lines = "".join(f'<polyline points="{" ".join(f"{x:.2f},{W - y:.2f}" for x, y in line)}"/>' for line in c["lines"])
    marks = ""
    for s in shots:
        x, y = s["court"][0], W - s["court"][1]
        if s["result"] == "made":
            marks += f'<circle cx="{x:.2f}" cy="{y:.2f}" r=".32" fill="#078219"/>'
        else:
            color = "#c33" if s["result"] == "missed" else "#777"
            marks += f'<path d="M{x - .28:.2f} {y - .28:.2f}l.56 .56m0 -.56l-.56 .56" stroke="{color}" stroke-width=".18" stroke-linecap="round"/>'
    return (f'<svg viewBox="{x0} -1 {w} {W + 2}" role="img" aria-label="Shot chart"><g fill="none" stroke="#8a98a3" stroke-width=".07">'
            f"{lines}</g>{marks}</svg>")
