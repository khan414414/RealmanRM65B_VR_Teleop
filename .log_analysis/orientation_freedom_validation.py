import json
import math
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_official_position_ik import offline_robot
from teleop.vr_tracker import VRTracker, TeleoperationSafetyWarning

fixture = json.loads((ROOT / '.log_analysis/tcp_reachability_review.json').read_text())
results = []
for mode, ticks in [('step', 300), ('round_trip', 500)]:
    if len(sys.argv) > 1 and mode != sys.argv[1]:
        continue
    seed = np.radians(fixture['sampled_joints_deg'])
    goal = np.array(fixture['orientation_restriction_counterexample']['target_flange_xyz_m'])
    robot = offline_robot()
    robot._joint_limits = tuple(map(tuple, np.radians(fixture['controller_joint_limits_deg'])))
    robot._sim = seed.copy()
    robot.get_joint_values = lambda: robot._sim.copy()
    robot.get_joint_limits = lambda: robot._joint_limits
    robot.get_active_tool_frame_pose_euler = lambda: [0] * 6

    def servo(q, **kwargs):
        robot._sim = np.asarray(q).copy()
        return 0

    robot.servo_joint = servo
    clock = [0.0]
    joints, positions, timings, warnings = [seed.copy()], [], [], []
    with patch('teleop.vr_tracker.time.monotonic', lambda: clock[0]):
        tracker = VRTracker(robot, None, rate=.01, smooth_step=.15, wrist_smooth_step=.15)
        tracker.resume([0, 0, 0, 0, 0, 0, 1])
        origin = tracker.target_position.copy()
        for tick in range(1, ticks + 1):
            clock[0] = tick * .01
            native = math.floor(clock[0] * 72) / 72
            fraction = 1 if mode == 'step' else .5 * (1 - math.cos(2 * math.pi * min(native, 4) / 4))
            hand = (goal - origin) * fraction / 1.5
            started = time.perf_counter()
            try:
                tracker.track([*hand, 0, 0, 0, 1])
            except TeleoperationSafetyWarning as exc:
                warnings.append(str(exc))
            timings.append((time.perf_counter() - started) * 1000)
            joints.append(tracker.command_joints.copy())
            positions.append(tracker.target_position.copy())
    velocity = np.diff(np.degrees(joints), axis=0) / .01
    acceleration = np.diff(velocity, axis=0) / .01
    target = goal if mode == 'step' else origin
    ai, aj = np.unravel_index(np.argmax(np.abs(acceleration)), acceleration.shape)
    results.append({
        'mode': mode, 'final_error_mm': float(np.linalg.norm(tracker.target_position - target) * 1000),
        'near_goal_error_at_2s_mm': float(np.linalg.norm(positions[199] - goal) * 1000),
        'j6_error_rad': float(tracker.command_joints[5] - seed[5]),
        'final_joints_deg': np.degrees(tracker.command_joints).tolist(),
        'max_joint_step_deg': float(np.max(np.abs(np.diff(np.degrees(joints), axis=0)))),
        'max_acceleration_deg_s2': float(np.max(np.abs(acceleration))),
        'max_acceleration_by_joint': np.max(np.abs(acceleration), axis=0).tolist(),
        'peak': {'tick': int(ai + 2), 'joint': int(aj + 1),
                 'q_deg': np.degrees(joints)[max(0, ai-2):ai+5, aj].tolist(),
                 'xyz_steps_mm': (1000*np.linalg.norm(np.diff(positions, axis=0), axis=1))[max(0, ai-2):ai+4].tolist()},
        'warnings': warnings[:2], 'warning_count': len(warnings),
        'median_tick_ms': statistics.median(timings),
        'p95_tick_ms': float(np.quantile(timings, .95)), 'max_tick_ms': max(timings),
    })
(ROOT / '.log_analysis/orientation_freedom_validation.json').write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
