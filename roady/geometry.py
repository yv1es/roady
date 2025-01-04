import numpy as np
from scipy.spatial import cKDTree


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def box_corners(x, y, psi, length, width) -> np.ndarray:
    hl, hw = length / 2, width / 2
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    return local @ rotation(psi).T + np.array([x, y])


def boxes_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating axis test for two convex quads given as (4, 2) corner arrays."""
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        for ex, ey in edges:
            axis = np.array([-ey, ex])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


class Polyline:
    """Densely sampled planar curve with arc-length parametrisation and fast projection."""

    def __init__(self, xy: np.ndarray):
        self.xy = np.asarray(xy, dtype=float)
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.heading = np.arctan2(seg[:, 1], seg[:, 0])
        self.heading = np.append(self.heading, self.heading[-1])
        self.tree = cKDTree(self.xy)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def point_at(self, s):
        s = np.clip(s, 0.0, self.length)
        return np.stack([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])], axis=-1)

    def heading_at(self, s):
        idx = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        return self.heading[idx]

    def project(self, points):
        """Return arc length and signed lateral offset (left positive) for each point."""
        points = np.atleast_2d(points)
        _, idx = self.tree.query(points)
        idx = np.clip(idx, 1, len(self.xy) - 2)
        best_s = np.empty(len(points))
        best_d = np.empty(len(points))
        best_dist = np.full(len(points), np.inf)
        for i0 in (idx - 1, idx):
            p0 = self.xy[i0]
            seg = self.xy[i0 + 1] - p0
            seg_len = self.seg_len[i0]
            rel = points - p0
            t = np.clip(np.einsum("ij,ij->i", rel, seg) / seg_len**2, 0.0, 1.0)
            foot = p0 + t[:, None] * seg
            dist = np.hypot(*(points - foot).T)
            cross = seg[:, 0] * rel[:, 1] - seg[:, 1] * rel[:, 0]
            better = dist < best_dist
            best_dist[better] = dist[better]
            best_s[better] = self.s[i0][better] + t[better] * seg_len[better]
            best_d[better] = np.sign(cross[better]) * dist[better]
        return best_s, best_d


def resample_path(xy: np.ndarray, spacing: float) -> np.ndarray:
    line = Polyline(xy)
    s = np.arange(0.0, line.length, spacing)
    s = np.append(s, line.length)
    pts = line.point_at(s)
    seg = np.diff(pts, axis=0)
    yaw = np.arctan2(seg[:, 1], seg[:, 0])
    yaw = np.append(yaw, yaw[-1])
    return np.column_stack([pts, yaw])
