"""Reproduce two RS return paths whose final J2 value tripped the servo guard."""
import unittest

import numpy as np

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.motion import JointTrajectorySegment, _build_corner_blend_knots


class SplineLimits(unittest.TestCase):
    def test_stop_is_exact_when_time_law_rounds_up(self):
        path = np.array([[1.80752, 1.64755, .25369, -.20045, 1.26156, -1.47582],
                         [1.90415408, 1.69007759, .47533349, .02426004, 1.22830067, -1.3778864],
                         np.zeros(6)])
        segment = JointTrajectorySegment(_build_corner_blend_knots(path, .3), .25, parameterization="chord")
        before_end = np.nextafter(segment.duration, 0.)
        np.testing.assert_array_equal(segment._nominal_q(before_end), path[-1])

    def test_between_sample_dip_is_rejected_and_reblended(self):
        geometry = PolicyIK(config_path="rebotarm_rs.yaml")._geometry
        path = np.array([[1.80752, 1.64755, .25369, -.20045, 1.26156, -1.47582],
                         [1.80245879, 1.35699534, .25126089, -.21992843, 1.13778328, -1.32291794],
                         [.00246375, .08197724, .30566802, .06980739, .12316217, .04794508],
                         np.zeros(6)])
        knots = _build_corner_blend_knots(path, .3)
        self.assertFalse(geometry.verify_spline(knots, parameterization="chord"))
        safe = geometry.smooth_path(path)
        self.assertIsNotNone(safe)
        self.assertTrue(geometry.verify_spline(safe, parameterization="chord"))
