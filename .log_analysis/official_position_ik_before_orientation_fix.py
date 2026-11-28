"""Position-only adapter around RealMan's official full-pose IK and FK.

The SDK has no fixed-J6/position-only flag. Orientation is an internal free
variable refreshed from FK, never a commanded TCP orientation. Every SDK
candidate has J6 restored to the independently requested wrist step, then its
XYZ is re-evaluated with official FK. Off-axis tools require further correction;
overwriting the wrist without this check would not preserve TCP position.
There is no local numerical-IK fallback.
"""

import math
import numpy as np

from teleop.rm65_decoupled_ik import (
    IKOptions, IKResult, _joint_limits, _transform, _vector,
    transform_from_xyz_euler, position_jacobian,
)


class OfficialPositionIK:
    MAX_SDK_CALLS = 8

    def __init__(self, backend, *, tcp_transform=None, joint_limits_rad=None, options=None):
        for name in ("official_forward_kinematics", "official_inverse_kinematics"):
            if not callable(getattr(backend, name, None)):
                raise ValueError(f"official IK backend requires {name}")
        self.backend = backend
        self.tcp_transform = _transform(tcp_transform if tcp_transform is not None else np.eye(4))
        self._limits = _joint_limits(joint_limits_rad)
        self.options = options or IKOptions()

    @property
    def joint_limits_rad(self):
        return self._limits.copy()

    def forward_kinematics(self, joints):
        return transform_from_xyz_euler(self.backend.official_forward_kinematics(joints))

    def solve(self, target_position_m, seed_joints_rad, *,
              wrist_joint_6_target_rad=None, posture_reference_rad=None):
        del posture_reference_rad  # SDK seed, not a fixed orientation, selects the local branch.
        target = _vector(target_position_m, 3, "target_position_m")
        seed = _vector(seed_joints_rad, 6, "seed_joints_rad")
        if np.any(seed < self._limits[:, 0]) or np.any(seed > self._limits[:, 1]):
            raise ValueError("seed_joints_rad violates the configured joint limits")
        wrist = seed[5] if wrist_joint_6_target_rad is None else float(wrist_joint_6_target_rad)
        if not math.isfinite(wrist) or not self._limits[5, 0] <= wrist <= self._limits[5, 1]:
            raise ValueError("invalid independent J6 target")
        commanded_wrist = seed[5] + np.clip(wrist - seed[5],
                                          -self.options.max_wrist_step_rad,
                                          self.options.max_wrist_step_rad)
        lower = np.maximum(self._limits[:5, 0] + self.options.joint_limit_margin_rad,
                           seed[:5] - self.options.max_solution_delta_rad)
        upper = np.minimum(self._limits[:5, 1] - self.options.joint_limit_margin_rad,
                           seed[:5] + self.options.max_solution_delta_rad)
        if np.any(lower > upper):
            raise ValueError("seed outside the usable joint margin")
        best = seed.copy()
        best[5] = commanded_wrist
        pose = _vector(self.backend.official_forward_kinematics(best), 6, "official FK pose")
        error = float(np.linalg.norm(target - pose[:3]))
        attempts = 0
        status = "official_ik_position_not_reached"
        budget = min(self.options.max_iterations, self.MAX_SDK_CALLS)
        while error > self.options.position_tolerance_m and attempts < budget:
            # Continue from the last accepted orientation. Discrete +/-J4/J5
            # orientation trials can alternate between equally valid postures
            # on adjacent frames and create wrist chatter during fast motion.
            desired_pose = _vector(self.backend.official_forward_kinematics(best),
                                   6, "official FK pose")
            desired_pose[:3] = target
            code, output = self.backend.official_inverse_kinematics(best, desired_pose)
            attempts += 1
            improved = False
            if code == 0:
                candidate = _vector(output, 6, "official IK joints")
                # Resolve equivalent SDK angle representations near the seed.
                candidate[:5] += 2 * math.pi * np.round((seed[:5] - candidate[:5]) / (2 * math.pi))
                delta = candidate[:5] - seed[:5]
                largest = float(np.max(np.abs(delta)))
                if largest > self.options.max_solution_delta_rad:
                    delta *= self.options.max_solution_delta_rad / largest
                candidate[:5] = np.clip(seed[:5] + delta, lower, upper)
                candidate[5] = commanded_wrist
                for scale in (1.0, 0.5, 0.25, 0.125):
                    trial = best + scale * (candidate - best)
                    trial[5] = commanded_wrist
                    trial_pose = _vector(self.backend.official_forward_kinematics(trial),
                                         6, "official FK pose")
                    trial_error = float(np.linalg.norm(target - trial_pose[:3]))
                    if trial_error < error - 1e-9:
                        best, pose, error = trial, trial_pose, trial_error
                        improved = True
                        break
            else:
                status = f"official_ik_code_{code}"
            if not improved:
                break
        converged = error <= self.options.position_tolerance_m
        minimum = float(np.linalg.svd(position_jacobian(best, self.tcp_transform)[:, :5],
                                      compute_uv=False)[-1])
        return IKResult(
            joints_rad=best.copy(), converged=converged, iterations=attempts,
            position_error_m=error, minimum_singular_value=minimum, damping=0.0,
            status="official_ik_converged" if converged else status,
            wrist_target_reached=math.isclose(best[5], wrist, abs_tol=1e-12))
