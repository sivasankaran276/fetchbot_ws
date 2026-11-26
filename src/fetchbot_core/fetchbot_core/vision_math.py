"""Pure-Python + NumPy vision and LiDAR target estimation math."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class VisualTarget:
    """Detected visual target in image coordinates and camera bearing."""

    detected: bool
    u: float
    v: float
    area_px: int
    bearing_rad: float


def _largest_connected_component(mask: np.ndarray) -> tuple[int, float, float]:
    """Find the largest 4-connected component in a 2D boolean mask.

    Uses horizontal run-length union-find so it stays fast in pure Python + NumPy
    even on full-resolution camera frames.

    Returns ``(area_px, sum_u, sum_v)`` for the largest component, or ``(0, 0.0, 0.0)``.
    """
    active_rows = np.flatnonzero(np.any(mask, axis=1))
    if active_rows.size == 0:
        return 0, 0.0, 0.0

    parent: list[int] = []
    run_area: list[int] = []
    run_sum_u: list[float] = []
    run_sum_v: list[float] = []

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    prev_row_idx = -2
    prev_runs: list[tuple[int, int, int]] = []  # (x_start, x_end_excl, run_id)

    for row_idx_np in active_rows:
        row_idx = int(row_idx_np)
        row = mask[row_idx]
        padded = np.empty(row.size + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = row
        padded[-1] = False

        starts = np.flatnonzero((~padded[:-1]) & padded[1:])
        ends = np.flatnonzero(padded[:-1] & (~padded[1:]))

        curr_runs: list[tuple[int, int, int]] = []
        for x0_np, x1_np in zip(starts, ends):
            x0 = int(x0_np)
            x1 = int(x1_np)
            run_id = len(parent)
            length = x1 - x0
            parent.append(run_id)
            run_area.append(length)
            run_sum_u.append(0.5 * length * (x0 + x1 - 1))
            run_sum_v.append(float(length * row_idx))
            curr_runs.append((x0, x1, run_id))

        if row_idx == prev_row_idx + 1 and prev_runs:
            i = 0
            j = 0
            n_prev = len(prev_runs)
            n_curr = len(curr_runs)
            while i < n_prev and j < n_curr:
                p0, p1, p_id = prev_runs[i]
                c0, c1, c_id = curr_runs[j]
                if p0 < c1 and c0 < p1:
                    union(p_id, c_id)
                if p1 <= c1:
                    i += 1
                else:
                    j += 1

        prev_row_idx = row_idx
        prev_runs = curr_runs

    comp_area: dict[int, int] = {}
    comp_sum_u: dict[int, float] = {}
    comp_sum_v: dict[int, float] = {}
    for run_id in range(len(parent)):
        root = find(run_id)
        comp_area[root] = comp_area.get(root, 0) + run_area[run_id]
        comp_sum_u[root] = comp_sum_u.get(root, 0.0) + run_sum_u[run_id]
        comp_sum_v[root] = comp_sum_v.get(root, 0.0) + run_sum_v[run_id]

    best_root = max(comp_area, key=comp_area.__getitem__)
    return comp_area[best_root], comp_sum_u[best_root], comp_sum_v[best_root]


def detect_red_target_rgb(
    rgb_image: np.ndarray,
    min_area_px: int = 120,
    hfov_rad: float = 1.0856,
) -> VisualTarget:
    """Detect the largest vibrant red target blob in an (H, W, 3) uint8 RGB image.

    Returns a ``VisualTarget`` with centroid ``(u, v)`` in pixels and horizontal
    bearing ``bearing_rad`` relative to image center (``+`` left, ``-`` right).
    """
    img = np.asarray(rgb_image)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f'rgb_image must have shape (H, W, 3), got {img.shape}')

    height, width, _ = img.shape
    if height == 0 or width == 0:
        return VisualTarget(False, 0.0, 0.0, 0, 0.0)

    r = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    b = img[:, :, 2].astype(np.float32)

    red_mask = (r > 140.0) & (r > 1.7 * g) & (r > 1.7 * b)
    if int(np.count_nonzero(red_mask)) < min_area_px:
        return VisualTarget(False, 0.0, 0.0, 0, 0.0)

    area_px, sum_u, sum_v = _largest_connected_component(red_mask)
    if area_px < min_area_px:
        return VisualTarget(False, 0.0, 0.0, 0, 0.0)

    u = sum_u / area_px
    v = sum_v / area_px

    cx = 0.5 * (width - 1)
    fx = (0.5 * width) / math.tan(0.5 * hfov_rad)
    bearing_rad = math.atan2(cx - u, fx)

    return VisualTarget(
        detected=True,
        u=float(u),
        v=float(v),
        area_px=int(area_px),
        bearing_rad=float(bearing_rad),
    )


def estimate_target_point_in_base(
    bearing_rad: float,
    scan_ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    standoff_m: float = 0.45,
) -> tuple[float, float] | None:
    """Estimate target approach point (x, y) in base_link frame using LiDAR ranges.

    Takes the median finite positive LiDAR range within ``+/-3 degrees`` of
    ``bearing_rad`` (handling 2*pi wraparound), subtracts ``standoff_m`` clamped
    to ``>= 0.0``, and returns ``(x, y)`` in ``base_link`` or ``None`` if no
    valid returns exist.
    """
    ranges = np.asarray(scan_ranges, dtype=np.float64)
    if ranges.ndim != 1 or ranges.size == 0 or angle_increment == 0.0:
        return None

    ray_angles = angle_min + np.arange(ranges.size, dtype=np.float64) * angle_increment
    angular_diff = np.abs(((ray_angles - bearing_rad + math.pi) % (2.0 * math.pi)) - math.pi)
    half_window_rad = math.radians(3.0) + 1e-9

    window_ranges = ranges[angular_diff <= half_window_rad]
    if window_ranges.size == 0:
        return None

    valid_ranges = window_ranges[np.isfinite(window_ranges) & (window_ranges > 0.0)]
    if valid_ranges.size == 0:
        return None

    median_range = float(np.median(valid_ranges))
    approach_dist = max(0.0, median_range - standoff_m)

    x = approach_dist * math.cos(bearing_rad)
    y = approach_dist * math.sin(bearing_rad)
    return float(x), float(y)
