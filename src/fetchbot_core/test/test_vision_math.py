"""Unit tests for pure-NumPy visual target detection and LiDAR standoff math."""

from __future__ import annotations

import math
import unittest

import numpy as np

from fetchbot_core.vision_math import (
    VisualTarget,
    detect_red_target_rgb,
    estimate_target_point_in_base,
)


class TestVisionMath(unittest.TestCase):
    """Tests for detect_red_target_rgb and estimate_target_point_in_base."""

    def test_centered_red_target(self) -> None:
        """A centered red rectangle produces bearing_rad ~ 0 and exact area/centroid."""
        img = np.full((120, 160, 3), 40, dtype=np.uint8)
        # Centered 20x20 red block: rows 50..69, cols 70..89 -> center (79.5, 59.5)
        img[50:70, 70:90] = (220, 30, 30)

        target = detect_red_target_rgb(img, min_area_px=120, hfov_rad=1.0856)

        self.assertTrue(target.detected)
        self.assertEqual(target.area_px, 400)
        self.assertAlmostEqual(target.u, 79.5, places=6)
        self.assertAlmostEqual(target.v, 59.5, places=6)
        self.assertAlmostEqual(target.bearing_rad, 0.0, places=6)

    def test_left_and_right_bearing_signs(self) -> None:
        """Left target yields positive bearing (+Y left); right target yields negative bearing."""
        hfov = 1.0856
        img_left = np.zeros((120, 160, 3), dtype=np.uint8)
        img_left[40:60, 20:40] = (230, 20, 20)  # u = 29.5 (left of cx=79.5)

        img_right = np.zeros((120, 160, 3), dtype=np.uint8)
        img_right[40:60, 120:140] = (230, 20, 20)  # u = 129.5 (right of cx=79.5)

        t_left = detect_red_target_rgb(img_left, min_area_px=120, hfov_rad=hfov)
        t_right = detect_red_target_rgb(img_right, min_area_px=120, hfov_rad=hfov)

        self.assertTrue(t_left.detected)
        self.assertTrue(t_right.detected)
        self.assertGreater(t_left.bearing_rad, 0.0)
        self.assertLess(t_right.bearing_rad, 0.0)
        self.assertAlmostEqual(t_left.bearing_rad, -t_right.bearing_rad, places=6)
        self.assertLess(abs(t_left.bearing_rad), 0.5 * hfov)

    def test_small_noise_rejection_and_largest_blob_selection(self) -> None:
        """Blobs smaller than min_area_px are rejected; largest 4-connected blob wins."""
        # Single small noise patch (10x10 = 100 px < 120)
        img_noise = np.zeros((100, 100, 3), dtype=np.uint8)
        img_noise[10:20, 10:20] = (255, 0, 0)

        res_noise = detect_red_target_rgb(img_noise, min_area_px=120)
        self.assertEqual(res_noise, VisualTarget(False, 0.0, 0.0, 0, 0.0))

        # Two disconnected red patches totaling 200 px, each 100 px < 120 -> rejected
        img_split = np.zeros((100, 100, 3), dtype=np.uint8)
        img_split[10:20, 10:20] = (255, 0, 0)
        img_split[60:70, 60:70] = (255, 0, 0)
        self.assertEqual(
            detect_red_target_rgb(img_split, min_area_px=120),
            VisualTarget(False, 0.0, 0.0, 0, 0.0),
        )

        # Small red noise + large red target -> centroid comes strictly from large blob
        img_two = np.zeros((120, 160, 3), dtype=np.uint8)
        img_two[5:15, 5:15] = (255, 10, 10)  # 100 px distractor
        img_two[40:60, 100:120] = (210, 20, 20)  # 400 px target, centroid (109.5, 49.5)

        res_two = detect_red_target_rgb(img_two, min_area_px=120)
        self.assertTrue(res_two.detected)
        self.assertEqual(res_two.area_px, 400)
        self.assertAlmostEqual(res_two.u, 109.5, places=6)
        self.assertAlmostEqual(res_two.v, 49.5, places=6)

    def test_distractor_colors_ignored(self) -> None:
        """Blue, green, white, yellow, magenta, and dark-red objects are not detected."""
        img = np.zeros((120, 240, 3), dtype=np.uint8)
        img[10:50, 10:50] = (20, 220, 30)     # Bright green
        img[10:50, 60:100] = (20, 30, 230)    # Bright blue
        img[10:50, 110:150] = (240, 240, 240) # White
        img[10:50, 160:200] = (240, 230, 20)  # Yellow
        img[60:100, 10:50] = (230, 20, 220)   # Magenta
        img[60:100, 60:100] = (130, 10, 10)   # Too dark (R <= 140)

        res = detect_red_target_rgb(img, min_area_px=120)
        self.assertEqual(res, VisualTarget(False, 0.0, 0.0, 0, 0.0))

    def test_estimate_target_point_standoff_and_nan_inf_filtering(self) -> None:
        """Median valid LiDAR range within +/-3 deg filters NaN/inf and applies standoff."""
        # 360-degree scan from -pi to +pi at 1-degree resolution
        num_rays = 360
        angle_min = -math.pi
        angle_inc = math.radians(1.0)
        ranges = np.full(num_rays, 5.0, dtype=np.float32)

        bearing_deg = 20.0
        bearing_rad = math.radians(bearing_deg)
        center_idx = int(round((bearing_rad - angle_min) / angle_inc))  # 200

        # Populate +/-3 deg window (7 rays: indices 197..203) with valid + invalid returns
        ranges[center_idx - 3] = np.nan
        ranges[center_idx - 2] = np.inf
        ranges[center_idx - 1] = 2.0
        ranges[center_idx] = 2.2
        ranges[center_idx + 1] = 2.6
        ranges[center_idx + 2] = -np.inf
        ranges[center_idx + 3] = 0.0

        # Median of valid [2.0, 2.2, 2.6] is 2.2; minus 0.45 standoff = 1.75 m
        point = estimate_target_point_in_base(
            bearing_rad=bearing_rad,
            scan_ranges=ranges,
            angle_min=angle_min,
            angle_increment=angle_inc,
            standoff_m=0.45,
        )
        self.assertIsNotNone(point)
        assert point is not None
        expected_dist = 2.2 - 0.45
        self.assertAlmostEqual(point[0], expected_dist * math.cos(bearing_rad), places=5)
        self.assertAlmostEqual(point[1], expected_dist * math.sin(bearing_rad), places=5)
        self.assertGreater(point[0], 0.0)
        self.assertGreater(point[1], 0.0)

        # Close target (< standoff_m) clamps distance to 0.0 -> (0.0, 0.0)
        ranges[center_idx - 1 : center_idx + 2] = 0.30
        clamped = estimate_target_point_in_base(
            bearing_rad=bearing_rad,
            scan_ranges=ranges,
            angle_min=angle_min,
            angle_increment=angle_inc,
            standoff_m=0.45,
        )
        self.assertEqual(clamped, (0.0, 0.0))

        # All invalid inside +/-3 deg window -> None
        ranges[center_idx - 3 : center_idx + 4] = np.nan
        self.assertIsNone(
            estimate_target_point_in_base(
                bearing_rad=bearing_rad,
                scan_ranges=ranges,
                angle_min=angle_min,
                angle_increment=angle_inc,
                standoff_m=0.45,
            )
        )

    def test_estimate_target_point_360_wraparound(self) -> None:
        """Handles TurtleBot3 [0, 2*pi) LiDAR scans for negative and zero bearings."""
        num_rays = 360
        angle_min = 0.0
        angle_inc = math.radians(1.0)
        ranges = np.full(num_rays, np.inf, dtype=np.float32)

        # Bearing = -10 deg corresponds to 350 deg on a [0, 2*pi) scan
        bearing_rad = math.radians(-10.0)
        ranges[348:353] = [1.8, 1.9, 2.0, 2.1, 2.2]  # median = 2.0

        point = estimate_target_point_in_base(
            bearing_rad=bearing_rad,
            scan_ranges=ranges,
            angle_min=angle_min,
            angle_increment=angle_inc,
            standoff_m=0.45,
        )
        self.assertIsNotNone(point)
        assert point is not None
        expected_dist = 2.0 - 0.45
        self.assertAlmostEqual(point[0], expected_dist * math.cos(bearing_rad), places=5)
        self.assertAlmostEqual(point[1], expected_dist * math.sin(bearing_rad), places=5)
        self.assertGreater(point[0], 0.0)
        self.assertLess(point[1], 0.0)


if __name__ == '__main__':
    unittest.main()
