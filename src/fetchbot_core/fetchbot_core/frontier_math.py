"""Pure-Python + NumPy frontier detection, clustering, and selection math."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

_NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass
class Frontier:
    """A clustered frontier region in world coordinates."""

    centroid_x: float
    centroid_y: float
    size: int
    distance: float


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a 2D boolean mask with a Chebyshev (square) kernel of given radius."""
    if radius <= 0 or not np.any(mask):
        return mask.copy()

    height, width = mask.shape
    padded = np.pad(
        mask.astype(np.int32),
        ((radius, radius), (radius, radius)),
        mode='constant',
        constant_values=0,
    )
    win = 2 * radius + 1

    # Separable 1D box sum along rows (axis 0)
    cs0 = np.zeros((padded.shape[0] + 1, padded.shape[1]), dtype=np.int32)
    np.cumsum(padded, axis=0, out=cs0[1:, :])
    row_sum = cs0[win:, :] - cs0[:-win, :]

    # Separable 1D box sum along columns (axis 1)
    cs1 = np.zeros((height, padded.shape[1] + 1), dtype=np.int32)
    np.cumsum(row_sum, axis=1, out=cs1[:, 1:])
    box_sum = cs1[:, win:] - cs1[:, :-win]

    return box_sum > 0


def detect_frontiers(
    grid: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    robot_x: float,
    robot_y: float,
    min_frontier_size: int = 5,
    obstacle_clearance_cells: int = 1,
) -> list[Frontier]:
    """Detect and cluster frontiers from a 2D ROS OccupancyGrid array.

    Grid convention: ``-1`` unknown, ``0`` free, ``>= 50`` occupied.
    Shape is ``(height, width)`` indexed as ``grid[row, col]`` where ``row``
    corresponds to world ``y`` and ``col`` corresponds to world ``x``.
    """
    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise ValueError(f'grid must be 2D, got shape {arr.shape}')
    height, width = arr.shape
    if height == 0 or width == 0:
        return []

    free_mask = arr == 0
    unknown_mask = arr == -1
    occupied_mask = arr >= 50

    has_unknown_neighbor = np.zeros((height, width), dtype=bool)
    if height > 1:
        has_unknown_neighbor[1:, :] |= unknown_mask[:-1, :]
        has_unknown_neighbor[:-1, :] |= unknown_mask[1:, :]
    if width > 1:
        has_unknown_neighbor[:, 1:] |= unknown_mask[:, :-1]
        has_unknown_neighbor[:, :-1] |= unknown_mask[:, 1:]

    near_obstacle = _dilate_mask(occupied_mask, obstacle_clearance_cells)
    frontier_mask = free_mask & has_unknown_neighbor & (~near_obstacle)

    frontier_coords = np.argwhere(frontier_mask)
    if frontier_coords.size == 0:
        return []

    unvisited = frontier_mask.copy()
    frontiers: list[Frontier] = []

    for start_r, start_c in frontier_coords:
        sr = int(start_r)
        sc = int(start_c)
        if not unvisited[sr, sc]:
            continue

        unvisited[sr, sc] = False
        queue: deque[tuple[int, int]] = deque([(sr, sc)])
        sum_r = 0
        sum_c = 0
        count = 0

        while queue:
            r, c = queue.popleft()
            sum_r += r
            sum_c += c
            count += 1

            for dr, dc in _NEIGHBORS_8:
                nr = r + dr
                nc = c + dc
                if 0 <= nr < height and 0 <= nc < width and unvisited[nr, nc]:
                    unvisited[nr, nc] = False
                    queue.append((nr, nc))

        if count < min_frontier_size:
            continue

        mean_col = sum_c / count
        mean_row = sum_r / count
        centroid_x = float(origin_x + (mean_col + 0.5) * resolution)
        centroid_y = float(origin_y + (mean_row + 0.5) * resolution)
        distance = float(math.hypot(centroid_x - robot_x, centroid_y - robot_y))

        frontiers.append(
            Frontier(
                centroid_x=centroid_x,
                centroid_y=centroid_y,
                size=count,
                distance=distance,
            )
        )

    frontiers.sort(key=lambda f: (f.distance, -f.size))
    return frontiers


def select_next_frontier(
    frontiers: list[Frontier],
    blacklist: list[tuple[float, float]] | None = None,
    blacklist_radius: float = 0.5,
) -> Frontier | None:
    """Select the highest-priority non-blacklisted frontier."""
    if not frontiers:
        return None

    ranked = sorted(frontiers, key=lambda f: (f.distance, -f.size))
    if not blacklist:
        return ranked[0]

    for frontier in ranked:
        is_blacklisted = any(
            math.hypot(frontier.centroid_x - bx, frontier.centroid_y - by) <= blacklist_radius
            for bx, by in blacklist
        )
        if not is_blacklisted:
            return frontier

    return None
