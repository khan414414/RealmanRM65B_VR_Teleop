import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_official_position_ik import offline_robot
from teleop.vr_tracker import VRTracker, TeleoperationSafetyWarning
from teleop.rm65_decoupled_ik import position_jacobian

data = json.loads((ROOT / '.log_analysis/tcp_reachability_review.json').read_text())
seed = np.radians(data['sampled_joints_deg'])
limits = np.radians(data['controller_joint_limits_deg'])
robot = offline_robot()
robot._joint_limits = tuple(map(tuple, limits))
origin = np.array(robot.official_forward_kinematics(seed)[:3])
rng = np.random.default_rng(671)
goals = []
for _ in range(300):
    q = seed + np.radians(rng.uniform([-8, -20, 10, -25, -35, 0], [8, 20, 55, 25, 35, 0]))
    goal = np.array(robot.official_forward_kinematics(q)[:3])
    if not 0.025 < np.linalg.norm(goal - origin) < 0.22:
        continue
    valid = True
    for alpha in np.linspace(0, 1, 21):
        sample = seed + alpha * (q - seed)
        try:
            robot.validate_joint_target(sample)
        except (ValueError, RuntimeError):
            valid = False
            break
        if np.linalg.svd(position_jacobian(sample)[:, :5], compute_uv=False)[-1] < 0.01:
            valid = False
            break
    if valid:
        goals.append((q, goal))
    if len(goals) == 8:
        break

results = []
for goal_joints, goal in goals:
    robot._sim = seed.copy()
    robot.get_joint_values = lambda: robot._sim.copy()
    robot.get_joint_limits = lambda: robot._joint_limits
    robot.get_active_tool_frame_pose_euler = lambda: [0] * 6

    def servo(q, **kwargs):
        robot._sim = np.array(q).copy()
        return 0

    robot.servo_joint = servo
    clock = [0.0]
    warnings = []
    with patch('teleop.vr_tracker.time.monotonic', lambda: clock[0]):
        tracker = VRTracker(robot, None, rate=.01, smooth_step=.15, wrist_smooth_step=.15)
        tracker.ik.max_solve_time_s = None
        tracker.resume([0, 0, 0, 0, 0, 0, 1])
        hand = (goal - origin) / 1.5
        for tick in range(1, 351):
            clock[0] = tick * .01
            try:
                tracker.track([*hand, 0, 0, 0, 1])
            except TeleoperationSafetyWarning as exc:
                warnings.append(str(exc))
            if np.linalg.norm(tracker.target_position - goal) < 2e-5:
                break
    results.append({'goal_xyz_m': goal.tolist(),
                    'known_joints_deg': np.degrees(goal_joints).tolist(),
                    'final_error_mm': float(np.linalg.norm(tracker.target_position - goal) * 1000),
                    'ticks': tick, 'warnings': len(warnings), 'last_warning': warnings[-1:]})
report = {'cases': results, 'reached': sum(x['final_error_mm'] < .02 for x in results)}
(ROOT / '.log_analysis/orientation_workspace_check.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
