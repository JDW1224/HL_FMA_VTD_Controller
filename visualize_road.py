#!/usr/bin/env python3
"""Standalone single-road inspector -- plots ONE road's geometry with every
individual sample point hoverable (shows s, x, y, and what it is), so a
data defect like road 429's laneOffset jump can be pinpointed by literally
hovering over the two points on either side of it and reading their exact
coordinates off the tooltip.

Produces one self-contained interactive HTML file (Plotly) -- open it in
any browser, no server needed. Pan/zoom with the mouse, hover any point
for its exact numbers.

Usage:
    python3 visualize_road.py 429
    python3 visualize_road.py 429 --step 0.5 --out road429.html
    python3 visualize_road.py 72 --xodr data/HL_FMA_VTD_LivingLab.xodr

What's drawn (toggle any of these on/off by clicking its name in the
legend -- standard Plotly behavior):
  - lane fill polygons (real OpenDRIVE lane type -> driving/border/
    sidewalk/etc, light fill, no hover -- just visual context)
  - reference line: the road's OWN geometry, laneOffset NOT applied
    (this is what <planView><geometry> alone describes)
  - lane-offset-adjusted centerline: reference line shifted sideways by
    <laneOffset> at each s -- this is where the real lane set actually
    sits. Compare this trace against the reference line trace to see
    exactly where/how much the two diverge.
  - lane boundary marks: the actual painted lines (solid/broken,
    yellow/white), from OdrMap.sample_lane_boundaries -- same data the
    live debug viewer draws, just isolated to one road here.
  - critical-s markers: a few named s-values (road start/end, every
    laneSection boundary, every laneOffset breakpoint) as big diamonds,
    so you can jump straight to "the point where section 3 ends" etc.
    without hunting for it in the dense point cloud.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import plotly.graph_objects as go

from odr_map import OdrMap

GAP_BREAK_M = 2.5  # a jump bigger than this between consecutive samples is a
# real map defect, not normal point spacing -- see odr_map.py's removed
# bridge_xy_polyline_gaps for the same threshold. A plotted LINE straight
# across such a jump would visually paper over it exactly like the removed
# Hermite interpolation did, even though the underlying data is raw/exact --
# so the line is broken there (inserting a gap) while the two real points on
# either side stay, still hoverable with their exact coordinates.


def _break_on_gaps(xs, ys, texts, threshold=GAP_BREAK_M):
    """Insert a None between any two consecutive points farther apart than
    `threshold`, so Plotly draws no connecting segment across a real defect
    -- the points on both sides of the break are kept as-is."""
    out_x, out_y, out_t = [xs[0]], [ys[0]], [texts[0]]
    for i in range(1, len(xs)):
        if math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) > threshold:
            out_x.append(None); out_y.append(None); out_t.append("")
        out_x.append(xs[i]); out_y.append(ys[i]); out_t.append(texts[i])
    return out_x, out_y, out_t


LANE_TYPE_COLOR = {
    "driving": "rgba(56,73,94,0.55)",
    "border": "rgba(107,116,128,0.45)",
    "sidewalk": "rgba(79,74,56,0.45)",
    "parking": "rgba(51,69,90,0.45)",
    "none": "rgba(31,37,44,0.35)",
}
MARK_COLOR = {"yellow": "#e6c229", "standard": "#8fa0b3"}


def build_figure(m: OdrMap, road_id: str, step: float) -> go.Figure:
    road = m.roads[road_id]
    L = road.length
    fig = go.Figure()

    # ---- lane fill polygons: context only, no hover ----------------
    for lp in m.sample_lane_polygons(road_id, step=max(step, 1.0)):
        xs = [p[0] for p in lp["a"]] + [p[0] for p in reversed(lp["b"])]
        ys = [p[1] for p in lp["a"]] + [p[1] for p in reversed(lp["b"])]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, fill="toself", mode="none",
            fillcolor=LANE_TYPE_COLOR.get(lp["type"], LANE_TYPE_COLOR["none"]),
            hoverinfo="skip", showlegend=False,
        ))

    # ---- reference line vs. laneOffset-adjusted centerline ----------
    ss, ref_x, ref_y, off_x, off_y, off_val = [], [], [], [], [], []
    s = 0.0
    while s <= L + 1e-9:
        sc = min(s, L)
        x, y, hdg = road.xy_hdg(sc)
        off = road.lane_offset_at(sc)
        nx, ny = -math.sin(hdg), math.cos(hdg)
        ss.append(sc)
        ref_x.append(x); ref_y.append(y)
        off_x.append(x + nx * off); off_y.append(y + ny * off)
        off_val.append(off)
        s += step

    ref_hover = [f"reference line (laneOffset=0)<br>s={s_:.2f} m<br>x={x_:.3f}<br>y={y_:.3f}"
                 for s_, x_, y_ in zip(ss, ref_x, ref_y)]
    bx, by, bt = _break_on_gaps(ref_x, ref_y, ref_hover)
    fig.add_trace(go.Scatter(
        x=bx, y=by, mode="lines+markers", name="reference line (offset=0)",
        line=dict(color="#9aa4af", width=1.4, dash="dot"),
        marker=dict(size=4, color="#9aa4af"),
        text=bt, hoverinfo="text",
    ))
    off_hover = [f"lane-set centerline (laneOffset applied)<br>s={s_:.2f} m<br>"
                 f"x={x_:.3f}<br>y={y_:.3f}<br>laneOffset={o_:.3f} m"
                 for s_, x_, y_, o_ in zip(ss, off_x, off_y, off_val)]
    bx, by, bt = _break_on_gaps(off_x, off_y, off_hover)
    fig.add_trace(go.Scatter(
        x=bx, y=by, mode="lines+markers", name="lane-set centerline (laneOffset applied, gaps NOT bridged)",
        line=dict(color="#4ce0ea", width=2.2),
        marker=dict(size=5, color="#4ce0ea"),
        text=bt, hoverinfo="text",
    ))

    # ---- real painted lane-mark lines (solid/broken, yellow/white) --
    seen_legend = set()
    for b in m.sample_lane_boundaries(road_id, step=step):
        if b["type"] == "none" or len(b["pts"]) < 2:
            continue
        color = MARK_COLOR.get(b["color"], "#c7d2de")
        dash = "dot" if b["type"].startswith("broken") else "solid"
        key = (b["color"], b["type"])
        pts = b["pts"]
        # recover an approximate s per point by cumulative chord length --
        # sample_lane_boundaries doesn't carry s, only (x,y), since it's
        # built for rendering; this is good enough for a hover readout.
        cum = [0.0]
        for p0, p1 in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.hypot(p1[0]-p0[0], p1[1]-p0[1]))
        hover = [f"lane mark: {b['color']} {b['type']}<br>x={p[0]:.3f}<br>y={p[1]:.3f}<br>"
                 f"(~{c:.1f} m along this mark)" for p, c in zip(pts, cum)]
        bx, by, bt = _break_on_gaps([p[0] for p in pts], [p[1] for p in pts], hover)
        fig.add_trace(go.Scatter(
            x=bx, y=by,
            mode="lines+markers",
            line=dict(color=color, width=2.4, dash=dash),
            marker=dict(size=3.5, color=color),
            name=f"lane mark: {b['color']} {b['type']}",
            legendgroup=str(key),
            showlegend=key not in seen_legend,
            text=bt, hoverinfo="text",
        ))
        seen_legend.add(key)

    # ---- critical s-values: laneSection boundaries + laneOffset breaks
    critical_s = {0.0, L}
    for sec in road.lane_sections:
        critical_s.add(round(sec.s, 4))
    for lo in road.lane_offsets:
        critical_s.add(round(lo.s, 4))
    cx, cy, ctext = [], [], []
    for s_ in sorted(critical_s):
        x, y, hdg = road.xy_hdg(s_)
        off = road.lane_offset_at(s_)
        nx, ny = -math.sin(hdg), math.cos(hdg)
        cx.append(x + nx*off); cy.append(y + ny*off)
        ctext.append(f"<b>critical s={s_:.2f} m</b><br>x={x+nx*off:.3f}<br>y={y+ny*off:.3f}<br>"
                     f"laneOffset={off:.3f} m<br>(laneSection or laneOffset boundary)")
    fig.add_trace(go.Scatter(
        x=cx, y=cy, mode="markers+text", name="laneSection / laneOffset boundaries",
        marker=dict(size=12, color="#ff3bd6", symbol="diamond", line=dict(color="black", width=1)),
        text=[f"s={s_:.1f}" for s_ in sorted(critical_s)], textposition="top center",
        hovertext=ctext, hoverinfo="text",
    ))

    fig.update_layout(
        title=f"Road {road_id} -- length {L:.1f} m (hover any point for exact s/x/y)",
        xaxis_title="world X (m)", yaxis_title="world Y (m)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        width=1100, height=1000,
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)  # keep road shape undistorted
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("road_id", help="road id to visualize, e.g. 429")
    ap.add_argument("--xodr", default=str(Path(__file__).parent / "data" / "HL_FMA_VTD_LivingLab.xodr"))
    ap.add_argument("--step", type=float, default=1.0, help="sampling step in meters (smaller = more points)")
    ap.add_argument("--out", default=None, help="output HTML path (default: road_<id>.html)")
    args = ap.parse_args()

    out = args.out or f"road_{args.road_id}.html"
    m = OdrMap(args.xodr)
    if args.road_id not in m.roads:
        raise SystemExit(f"road {args.road_id} not found in {args.xodr}")
    fig = build_figure(m, args.road_id, args.step)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out} -- open it in a browser")


if __name__ == "__main__":
    main()
