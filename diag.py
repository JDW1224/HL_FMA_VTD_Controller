import math
from odr_map import OdrMap

m = OdrMap('data/HL_FMA_VTD_LivingLab.xodr')
road = m.roads['429']

out = []
open_by_expected = {}
for i, sec in enumerate(road.lane_sections):
    s_start = sec.s
    s_end = road.lane_sections[i+1].s if i+1 < len(road.lane_sections) else road.length
    if s_end <= s_start:
        continue
    section_lanes = {}
    for lid, lane in sec.lanes.items():
        if lid != 0 and lane.type != "driving" and lane.width_at(0.0) < 1.0:
            continue
        if not lane.road_marks:
            continue
        pts = []
        s = s_start
        while True:
            sc = min(s, s_end)
            x, y, hdg = road.xy_hdg(sc)
            t = road.lane_outer_offset(sc, lid, sec)
            nx, ny = -math.sin(hdg), math.cos(hdg)
            pts.append((x+nx*t, y+ny*t))
            if sc >= s_end:
                break
            s += 2.0
        mark = lane.mark_at(0.0) or lane.road_marks[0]
        section_lanes[lid] = {"pts": pts, "mark": mark, "succ": lane.succ_id, "tag": f"sec{i}(s={sec.s:.1f}) lane{lid}"}

    used = set()
    still_open = {}
    for expected_lid, open_poly in open_by_expected.items():
        cand = section_lanes.get(expected_lid)
        if cand is not None and open_poly["type"] == cand["mark"].type and open_poly["color"] == cand["mark"].color:
            open_poly["pts"].extend(cand["pts"])
            open_poly["tag"] += " -> " + cand["tag"]
            used.add(expected_lid)
            nxt = cand["succ"]
            if nxt is None:
                out.append(open_poly)
            else:
                still_open[nxt] = open_poly
        else:
            out.append(open_poly)
    open_by_expected = still_open

    for lid, entry in section_lanes.items():
        if lid in used:
            continue
        new_poly = {"pts": entry["pts"], "type": entry["mark"].type, "color": entry["mark"].color, "tag": entry["tag"]}
        if entry["succ"] is None:
            out.append(new_poly)
        else:
            open_by_expected[entry["succ"]] = new_poly
out.extend(open_by_expected.values())

for poly in out:
    if poly["color"] == "yellow":
        print(poly["tag"], "npts=", len(poly["pts"]), "start=", poly["pts"][0], "end=", poly["pts"][-1])
