"""Shortest Dubins paths (CSC and CCC families) between two planar poses."""

import numpy as np

from roady.geometry import rotation


def _mod2pi(theta):
    return theta % (2 * np.pi)


def _lsl(alpha, beta, d):
    sa, sb, ca, cb, cab = np.sin(alpha), np.sin(beta), np.cos(alpha), np.cos(beta), np.cos(alpha - beta)
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 < 0:
        return None
    tmp = np.arctan2(cb - ca, d + sa - sb)
    return _mod2pi(-alpha + tmp), np.sqrt(p2), _mod2pi(beta - tmp)


def _rsr(alpha, beta, d):
    sa, sb, ca, cb, cab = np.sin(alpha), np.sin(beta), np.cos(alpha), np.cos(beta), np.cos(alpha - beta)
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 < 0:
        return None
    tmp = np.arctan2(ca - cb, d - sa + sb)
    return _mod2pi(alpha - tmp), np.sqrt(p2), _mod2pi(-beta + tmp)


def _lsr(alpha, beta, d):
    sa, sb, ca, cb, cab = np.sin(alpha), np.sin(beta), np.cos(alpha), np.cos(beta), np.cos(alpha - beta)
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 < 0:
        return None
    p = np.sqrt(p2)
    tmp = np.arctan2(-ca - cb, d + sa + sb) - np.arctan2(-2.0, p)
    return _mod2pi(-alpha + tmp), p, _mod2pi(-_mod2pi(beta) + tmp)


def _rsl(alpha, beta, d):
    sa, sb, ca, cb, cab = np.sin(alpha), np.sin(beta), np.cos(alpha), np.cos(beta), np.cos(alpha - beta)
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if p2 < 0:
        return None
    p = np.sqrt(p2)
    tmp = np.arctan2(ca + cb, d - sa - sb) - np.arctan2(2.0, p)
    return _mod2pi(alpha - tmp), p, _mod2pi(beta - tmp)


def _rlr(alpha, beta, d):
    sa, sb, ca, cb, cab = np.sin(alpha), np.sin(beta), np.cos(alpha), np.cos(beta), np.cos(alpha - beta)
    tmp = (6.0 - d * d + 2.0 * cab + 2.0 * d * (sa - sb)) / 8.0
    if abs(tmp) > 1.0:
        return None
    t2 = _mod2pi(2 * np.pi - np.arccos(tmp))
    t1 = _mod2pi(alpha - np.arctan2(ca - cb, d - sa + sb) + t2 / 2.0)
    return t1, t2, _mod2pi(alpha - beta - t1 + t2)


def _lrl(alpha, beta, d):
    sa, sb, ca, cb, cab = np.sin(alpha), np.sin(beta), np.cos(alpha), np.cos(beta), np.cos(alpha - beta)
    tmp = (6.0 - d * d + 2.0 * cab + 2.0 * d * (sb - sa)) / 8.0
    if abs(tmp) > 1.0:
        return None
    t2 = _mod2pi(2 * np.pi - np.arccos(tmp))
    t1 = _mod2pi(-alpha - np.arctan2(ca - cb, d + sa - sb) + t2 / 2.0)
    return t1, t2, _mod2pi(_mod2pi(beta) - alpha - t1 + t2)


WORDS = {"LSL": _lsl, "RSR": _rsr, "LSR": _lsr, "RSL": _rsl, "RLR": _rlr, "LRL": _lrl}


def _local_problem(start, goal, radius):
    delta = (np.asarray(goal[:2]) - np.asarray(start[:2])) @ rotation(start[2])
    d = np.hypot(*delta) / radius
    theta = _mod2pi(np.arctan2(delta[1], delta[0]))
    return _mod2pi(-theta), _mod2pi(goal[2] - start[2] - theta), d


def shortest_word(start, goal, radius):
    alpha, beta, d = _local_problem(start, goal, radius)
    best, best_cost = None, np.inf
    for word, solver in WORDS.items():
        seg = solver(alpha, beta, d)
        if seg is None:
            continue
        cost = sum(seg)
        if cost < best_cost:
            best, best_cost = (word, seg), cost
    return best


def _advance(origin, mode, u, radius):
    ox, oy, oyaw = origin
    if mode == "S":
        return ox + u * np.cos(oyaw), oy + u * np.sin(oyaw), oyaw + 0.0 * u
    sign = 1.0 if mode == "L" else -1.0
    yaw = oyaw + sign * u / radius
    return ox + sign * radius * (np.sin(yaw) - np.sin(oyaw)), oy - sign * radius * (np.cos(yaw) - np.cos(oyaw)), yaw


def dubins_length(start, goal, radius) -> float:
    best = shortest_word(start, goal, radius)
    return np.inf if best is None else float(sum(best[1]) * radius)


def dubins_path(start, goal, radius, step: float = 1.0):
    """Sample the shortest Dubins path. Returns (poses (N, 3), arc length per pose, total length)."""
    best = shortest_word(start, goal, radius)
    if best is None:
        return None, None, np.inf
    word, segments = best
    lengths = np.array(segments) * radius
    total = float(lengths.sum())
    s = np.arange(0.0, total, step)
    s = np.append(s, total)

    x, y, yaw = np.zeros_like(s), np.zeros_like(s), np.zeros_like(s)
    origin = (0.0, 0.0, 0.0)
    seg_start = 0.0
    for mode, seg_len in zip(word, lengths):
        mask = (s >= seg_start - 1e-9) & (s <= seg_start + seg_len + 1e-9)
        x[mask], y[mask], yaw[mask] = _advance(origin, mode, s[mask] - seg_start, radius)
        origin = _advance(origin, mode, seg_len, radius)
        seg_start += seg_len

    xy = np.column_stack([x, y]) @ rotation(start[2]).T + np.asarray(start[:2])
    poses = np.column_stack([xy, yaw + start[2]])
    return poses, s, total
