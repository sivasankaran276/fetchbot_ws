"""Unit tests for pure-NumPy frontier detection and selection."""

from __future__ import annotations

import math
import unittest

import numpy as np

from fetchbot_core.frontier_math import Frontier, detect_frontiers, select_next_frontier


class TestFrontierMath(unittest.TestCase):
    """Tests for detect_frontiers and select_next_frontier."""

    def test_single_frontier_world_coordinates(self) -> None:
        """Centroid world coordinates and distance match ROS OccupancyGrid conventions."""
        # 5x10 grid: left half free (cols 0..4), right half unknown (cols 5..9).
        # Exact vertical frontier strip is col=4, rows=0..4 (size 5).
        grid = np.full((5, 10), -1, dtype=np.int8)
        grid[:, :5] = 0

        resolution = 0.2
        origin_x = -1.0
        origin_y = 2.0
        robot_x = -0.5
        robot_y = 2.5

        frontiers = detect_frontiers(
            grid=grid,
            resolution=resolution,
            origin_x=origin_x,
            origin_y=origin_y,
            robot_x=robot_x,
            robot_y=robot_y,
            min_frontier_size=5,
            obstacle_clearance_cells=1,
        )

        self.assertEqual(len(frontiers), 1)
        f = frontiers[0]
        expected_x = origin_x + (4.0 + 0.5) * resolution  # -0.1
        expected_y = origin_y + (2.0 + 0.5) * resolution  # 2.5
        expected_dist = math.hypot(expected_x - robot_x, expected_y - robot_y)

        self.assertEqual(f.size, 5)
        self.assertAlmostEqual(f.centroid_x, expected_x, places=6)
        self.assertAlmostEqual(f.centroid_y, expected_y, places=6)
        self.assertAlmostEqual(f.distance, expected_dist, places=6)

    def test_min_frontier_size_noise_filtering(self) -> None:
        """Small frontier noise clusters below min_frontier_size are filtered out."""
        grid = np.zeros((20, 20), dtype=np.int8)
        # Small unknown pocket creating a 3-cell frontier cluster: (0,2), (1,0), (1,1)
        grid[0, 0:2] = -1
        # Larger unknown strip along right edge for rows 10..15 -> 8 frontier cells
        grid[10:16, 19] = -1

        filtered = detect_frontiers(
            grid=grid,
            resolution=0.1,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=0.0,
            robot_y=0.0,
            min_frontier_size=5,
            obstacle_clearance_cells=1,
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].size, 8)

        unfiltered = detect_frontiers(
            grid=grid,
            resolution=0.1,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=0.0,
            robot_y=0.0,
            min_frontier_size=3,
            obstacle_clearance_cells=1,
        )
        self.assertEqual(len(unfiltered), 2)
        self.assertEqual(sorted(f.size for f in unfiltered), [3, 8])

    def test_eight_connected_clustering_and_sorting(self) -> None:
        """Diagonally connected cells merge into one cluster, and sorting uses (distance, -size)."""
        # Pure diagonal frontier chain: cells (i, i) for i in 0..4 are free and border unknown (i, i+1),
        # while all other cells are occupied walls (100) so only those 5 diagonal cells are frontiers.
        diag_grid = np.full((6, 6), 100, dtype=np.int8)
        for i in range(5):
            diag_grid[i, i] = 0
            diag_grid[i, i + 1] = -1

        diag_frontiers = detect_frontiers(
            grid=diag_grid,
            resolution=0.5,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=0.0,
            robot_y=0.0,
            min_frontier_size=5,
            obstacle_clearance_cells=0,
        )
        self.assertEqual(len(diag_frontiers), 1)
        self.assertEqual(diag_frontiers[0].size, 5)

        # Sorting by (distance, -size): two clusters of different sizes equidistant from robot
        grid = np.zeros((21, 21), dtype=np.int8)
        grid[0, 8:13] = -1   # 7 frontier cells
        grid[20, 7:14] = -1  # 9 frontier cells

        initial = detect_frontiers(
            grid=grid,
            resolution=1.0,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=10.5,
            robot_y=10.5,
            min_frontier_size=5,
            obstacle_clearance_cells=0,
        )
        self.assertEqual(len(initial), 2)
        self.assertEqual({f.size for f in initial}, {7, 9})

        mid_x = 0.5 * (initial[0].centroid_x + initial[1].centroid_x)
        mid_y = 0.5 * (initial[0].centroid_y + initial[1].centroid_y)
        tied = detect_frontiers(
            grid=grid,
            resolution=1.0,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=mid_x,
            robot_y=mid_y,
            min_frontier_size=5,
            obstacle_clearance_cells=0,
        )
        self.assertAlmostEqual(tied[0].distance, tied[1].distance, places=6)
        self.assertEqual(tied[0].size, 9)
        self.assertEqual(tied[1].size, 7)

    def test_obstacle_clearance_filtering(self) -> None:
        """Frontier cells within obstacle_clearance_cells of occupied cells (>=50) are excluded."""
        # 7-row frontier at col 4 (rows 0..6) bordering unknown at col 5..9
        grid = np.full((7, 10), -1, dtype=np.int8)
        grid[:, :5] = 0
        # Place an occupied cell (threshold value 50) at (row=3, col=3), directly adjacent to (3, 4)
        grid[3, 3] = 50

        # With clearance=0: all 7 frontier cells at col=4 survive as one cluster
        f_zero = detect_frontiers(
            grid=grid,
            resolution=0.1,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=0.0,
            robot_y=0.0,
            min_frontier_size=1,
            obstacle_clearance_cells=0,
        )
        self.assertEqual(len(f_zero), 1)
        self.assertEqual(f_zero[0].size, 7)

        # With clearance=1: occupied (3,3) eliminates rows 2, 3, 4 at col 4, splitting into two 2-cell clusters
        f_one = detect_frontiers(
            grid=grid,
            resolution=0.1,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=0.0,
            robot_y=0.0,
            min_frontier_size=1,
            obstacle_clearance_cells=1,
        )
        self.assertEqual(len(f_one), 2)
        self.assertEqual(sorted(f.size for f in f_one), [2, 2])

        # With clearance=1 and min_frontier_size=3: both split clusters are too small -> empty
        f_one_filtered = detect_frontiers(
            grid=grid,
            resolution=0.1,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=0.0,
            robot_y=0.0,
            min_frontier_size=3,
            obstacle_clearance_cells=1,
        )
        self.assertEqual(f_one_filtered, [])

        # With clearance=2: occupied (3,3) eliminates rows 1..5 at col 4, leaving only rows 0 and 6
        f_two = detect_frontiers(
            grid=grid,
            resolution=0.1,
            origin_x=0.0,
            origin_y=0.0,
            robot_x=0.0,
            robot_y=0.0,
            min_frontier_size=1,
            obstacle_clearance_cells=2,
        )
        self.assertEqual(len(f_two), 2)
        self.assertEqual(sorted(f.size for f in f_two), [1, 1])

    def test_select_next_frontier_blacklist(self) -> None:
        """select_next_frontier skips blacklisted frontiers and returns None when none remain."""
        f_near = Frontier(centroid_x=1.0, centroid_y=0.0, size=10, distance=1.0)
        f_mid = Frontier(centroid_x=3.0, centroid_y=0.0, size=8, distance=3.0)
        f_far = Frontier(centroid_x=5.0, centroid_y=0.0, size=12, distance=5.0)
        frontiers = [f_near, f_mid, f_far]

        # No blacklist -> picks nearest
        self.assertEqual(select_next_frontier(frontiers), f_near)

        # Blacklist near f_near (within radius 0.5) -> skips f_near, picks f_mid
        selected = select_next_frontier(
            frontiers,
            blacklist=[(1.3, 0.2)],  # dist = hypot(0.3, 0.2) ~= 0.36 <= 0.5
            blacklist_radius=0.5,
        )
        self.assertEqual(selected, f_mid)

        # Blacklist point outside radius -> f_near still selected
        selected_outside = select_next_frontier(
            frontiers,
            blacklist=[(2.0, 0.0)],  # dist = 1.0 > 0.5
            blacklist_radius=0.5,
        )
        self.assertEqual(selected_outside, f_near)

        # Blacklist all frontiers -> returns None
        selected_none = select_next_frontier(
            frontiers,
            blacklist=[(1.0, 0.0), (3.0, 0.0), (5.0, 0.0)],
            blacklist_radius=0.5,
        )
        self.assertIsNone(selected_none)

    def test_fully_explored_and_empty_maps(self) -> None:
        """Fully explored, all-unknown, wall-sealed, and empty grids return [] and None."""
        # Fully explored (all free)
        fully_free = np.zeros((15, 15), dtype=np.int8)
        res_free = detect_frontiers(fully_free, 0.05, 0.0, 0.0, 0.5, 0.5)
        self.assertEqual(res_free, [])
        self.assertIsNone(select_next_frontier(res_free))

        # All unknown
        all_unknown = np.full((15, 15), -1, dtype=np.int8)
        self.assertEqual(detect_frontiers(all_unknown, 0.05, 0.0, 0.0, 0.5, 0.5), [])

        # Free space completely sealed from unknown space by a wall (100)
        sealed = np.full((10, 10), -1, dtype=np.int8)
        sealed[:, :4] = 0
        sealed[:, 4] = 100
        self.assertEqual(detect_frontiers(sealed, 0.05, 0.0, 0.0, 0.1, 0.1), [])

        # Empty 2D grid
        empty = np.empty((0, 0), dtype=np.int8)
        self.assertEqual(detect_frontiers(empty, 0.05, 0.0, 0.0, 0.0, 0.0), [])


if __name__ == '__main__':
    unittest.main()
