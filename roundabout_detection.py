"""Recognize complete circular lane connections independently of route sweep."""
from __future__ import annotations

import math
from dataclasses import dataclass


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class RoundaboutRing:
    nodes: frozenset
    center_x: float
    center_y: float
    radius_m: float
    exits: frozenset


@dataclass(frozen=True)
class RoundaboutPass:
    entry_idx: int
    exit_idx: int
    end_idx: int
    previous_exit_idx: int
    ring_id: str


def _fit_circle(points):
    mean_x = sum(point[0] for point in points) / len(points)
    mean_y = sum(point[1] for point in points) / len(points)
    shifted = [(point[0] - mean_x, point[1] - mean_y) for point in points]
    sum_xx = sum(delta_x * delta_x for delta_x, delta_y in shifted)
    sum_xy = sum(delta_x * delta_y for delta_x, delta_y in shifted)
    sum_yy = sum(delta_y * delta_y for delta_x, delta_y in shifted)
    rhs_x = sum(delta_x * (delta_x ** 2 + delta_y ** 2) for delta_x, delta_y in shifted) / 2.0
    rhs_y = sum(delta_y * (delta_x ** 2 + delta_y ** 2) for delta_x, delta_y in shifted) / 2.0
    determinant = sum_xx * sum_yy - sum_xy ** 2
    if abs(determinant) < 1e-6:
        return None
    center_x = mean_x + (rhs_x * sum_yy - rhs_y * sum_xy) / determinant
    center_y = mean_y + (rhs_y * sum_xx - rhs_x * sum_xy) / determinant
    radii = [math.hypot(point[0] - center_x, point[1] - center_y) for point in points]
    radius = sum(radii) / len(radii)
    deviation = math.sqrt(sum((value - radius) ** 2 for value in radii) / len(radii))
    angles = [math.atan2(point[1] - center_y, point[0] - center_x) for point in points]
    steps = [_wrap(after - before) for before, after in zip(angles, angles[1:] + angles[:1])]
    if not (7.0 <= radius <= 40.0 and deviation <= radius * 0.18
            and math.radians(330.0) <= sum(steps) <= math.radians(390.0)
            and sum(steps) / max(sum(abs(value) for value in steps), 1e-6) >= 0.9):
        return None
    return center_x, center_y, radius


def find_roundabout_rings(map_data):
    cached = getattr(map_data, '_roundabout_rings', None)
    if cached is not None:
        return cached
    nodes = {}
    for road_id, road in map_data.roads.items():
        if road.length > 120.0:
            continue
        driving_lanes = road.driving_lane_ids(road.length / 2.0)
        if any(lane > 0 for lane in driving_lanes) and any(lane < 0 for lane in driving_lanes):
            continue
        for forward in (False, True):
            for lane_id in road.entry_lane_ids(forward):
                count = max(10, math.ceil(road.length / 2.0))
                samples = []
                entry_s = 0.0 if forward else road.length
                for index in range(count + 1):
                    distance = road.length * (index / count if forward else 1.0 - index / count)
                    current_lane = road.chained_lane_id(entry_s, lane_id, distance)
                    samples.append(road.point_at(distance, current_lane))
                headings = [math.atan2(after[1] - before[1], after[0] - before[0])
                            for before, after in zip(samples, samples[1:])]
                sweep = sum(_wrap(after - before) for before, after in zip(headings, headings[1:]))
                if sweep < -math.radians(12.0) or (abs(sweep) < math.radians(3.0) and road.length > 25.0):
                    continue
                nodes[(road_id, lane_id)] = (samples, road.length)
    all_neighbors = {node: [neighbor for neighbor, _ in map_data._lane_neighbors(node)
                            if neighbor[0] != node[0]] for node in nodes}
    neighbors = {}
    for node, choices in all_neighbors.items():
        neighbors[node] = [choice for choice in choices if choice in nodes
                           and math.dist(nodes[node][0][-1][:2], nodes[choice][0][0][:2]) <= 3.0]
    rings = []
    visited_cycles = set()

    def visit(start, chain, length):
        if len(chain) > 20 or length > 300.0:
            return
        for neighbor in neighbors[chain[-1]]:
            if neighbor == start and len(chain) >= 3:
                key = frozenset(chain)
                if key in visited_cycles:
                    continue
                visited_cycles.add(key)
                exits = frozenset(node for node in chain if any(choice not in key for choice in all_neighbors[node]))
                junctions = {map_data.roads[node[0]].junction for node in chain} - {'-1'}
                if len(exits) < 2 or len(junctions) < 2:
                    continue
                circle = _fit_circle([point for node in chain for point in nodes[node][0]])
                if circle is not None:
                    rings.append(RoundaboutRing(key, *circle, exits))
            elif neighbor not in chain and neighbor >= start:
                visit(start, chain + [neighbor], length + nodes[neighbor][1])

    for node in sorted(nodes):
        visit(node, [node], nodes[node][1])
    map_data._roundabout_rings = tuple(rings)
    return map_data._roundabout_rings


def roundabout_passes(map_data, segments, path, step):
    if len(path) < 3:
        return []
    spans = []
    offset = 0
    for road_id, start_s, end_s, lane_from, lane_to in segments:
        count = max(1, int(abs(end_s - start_s) / step)) + 1
        spans.append((offset, offset + count - 1, road_id, lane_from))
        offset += count
    if offset != len(path):
        return []
    distances = [0.0]
    for previous, current in zip(path, path[1:]):
        distances.append(distances[-1] + math.dist(previous[:2], current[:2]))
    headings = []
    for index, point in enumerate(path):
        before = max(0, index - 1)
        after = min(len(path) - 1, index + 1)
        while before > 0 and math.dist(path[before][:2], point[:2]) < 1e-3:
            before -= 1
        while after + 1 < len(path) and math.dist(path[after][:2], point[:2]) < 1e-3:
            after += 1
        headings.append(math.atan2(path[after][1] - path[before][1], path[after][0] - path[before][0]))
    passes = []
    for ring in find_roundabout_rings(map_data):
        junctions = {map_data.roads[road_id].junction for road_id, _ in ring.nodes} - {'-1'}
        related = [(first, last, road_id, lane_id) for first, last, road_id, lane_id in spans
                   if any(road_id == node[0] and lane_id * node[1] > 0 for node in ring.nodes)
                   or map_data.roads[road_id].junction in junctions]
        eligible = {index for first, last, _, _ in related for index in range(first, last + 1)}
        runs = []
        for index in sorted(eligible):
            point = path[index]
            radial_angle = math.atan2(point[1] - ring.center_y, point[0] - ring.center_x)
            radius = math.hypot(point[0] - ring.center_x, point[1] - ring.center_y)
            if (abs(radius - ring.radius_m) > max(1.2, ring.radius_m * 0.18)
                    or abs(_wrap(headings[index] - radial_angle - math.pi / 2.0)) > math.radians(25.0)):
                continue
            if runs and distances[index] - distances[runs[-1][-1]] <= 4.5:
                runs[-1].append(index)
            else:
                runs.append([index])
        for run in runs:
            if distances[run[-1]] - distances[run[0]] < 3.0:
                continue
            entry_idx = run[0]
            exit_idx = min(run[-1] + 1, len(path) - 1)
            entry_span = next(span for span in spans if span[0] <= entry_idx <= span[1])
            exit_span = next(span for span in spans if span[0] <= exit_idx <= span[1])
            if map_data.roads[entry_span[2]].junction in junctions:
                entry_idx = entry_span[0]
            end_idx = exit_span[1]
            if (exit_span[2], exit_span[3]) in ring.nodes:
                next_spans = [span for span in spans if span[0] > end_idx]
                if next_spans and map_data.roads[next_spans[0][2]].junction in junctions:
                    end_idx = next_spans[0][1]
            previous_exit_idx = entry_idx
            for first, last, road_id, lane_id in related:
                if ((road_id, lane_id) in ring.exits and entry_idx < last < exit_idx
                        and distances[exit_idx] - distances[last] > 4.0):
                    previous_exit_idx = max(previous_exit_idx, last + 1)
            if end_idx <= exit_idx or exit_idx <= entry_idx:
                continue
            passes.append(RoundaboutPass(entry_idx, exit_idx, end_idx, previous_exit_idx,
                                        '/'.join(f'{road_id}:{lane_id}' for road_id, lane_id in sorted(ring.nodes))))
    accepted = []
    for traversal in sorted(passes, key=lambda item: (item.entry_idx, -item.end_idx)):
        if accepted and traversal.entry_idx <= accepted[-1].end_idx:
            continue
        accepted.append(traversal)
    return accepted
