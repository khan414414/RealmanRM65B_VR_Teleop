from pathlib import Path
import hashlib
import json
import subprocess

root = Path(__file__).resolve().parents[2]
target = root / '.log_analysis/branch_sync/RM65_6F_V'
source_readme = (root / 'README.md').read_text(encoding='utf-8')
dest_readme = (target / 'README.md').read_text(encoding='utf-8')
paragraph = next(line for line in source_readme.splitlines()
                 if line.startswith('三轴正方向必须以机器人基坐标为准'))
needle = '标定矩阵是正交旋转矩阵，因此标定步骤本身不改变'
assert dest_readme.count(needle) == 1
position = dest_readme.index(needle)
dest_readme = dest_readme[:position] + paragraph + '\n\n' + dest_readme[position:]
diagnostics = source_readme.split('## 手柄位移比例排查\n', 1)[1].split('## RM65BI 分支验证\n', 1)[0]
assert dest_readme.count('## 参考资料\n') == 1
dest_readme = dest_readme.replace('## 参考资料\n', '## 手柄位移比例排查\n' + diagnostics + '## 参考资料\n', 1)
(target / 'README.md').write_text(dest_readme, encoding='utf-8', newline='\n')

protected = [
    'Realman_Control/realman_control.py', 'Realman_Control/rm65_state_logger.py',
    'teleop/vr_tracker.py', 'teleop/rm65_decoupled_ik.py',
    'tests/test_realman_control.py', 'tests/test_rm65_decoupled_ik.py',
]
subprocess.run(['git', '-C', str(target), 'diff', '--exit-code', 'HEAD', '--', *protected], check=True)
allowed = [
    '.gitignore', 'README.md', 'teleop/vr_calibration.py',
    'teleop/vr_protocol.py', 'teleop/vr_pose_diagnostics.py', 'teleop/vr_teleop.py',
    'tests/test_vr_calibration.py', 'tests/test_vr_pose_diagnostics.py',
    'tests/test_vr_input_validity.py', 'VR-Teleop/Assets/Scripts/SendVRControllerData.cs',
]
manifest = {
    'branch': 'RM65_6F_V',
    'base_commit': subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip(),
    'allowed_changed_paths': allowed,
    'protected_files': {name: hashlib.sha256((target / name).read_bytes()).hexdigest() for name in protected},
}
(root / '.log_analysis/branch_sync/rm65_6f_v_scope.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('Calibration docs copied; protected SDK, J6, kinematics, and speed files are unchanged.')
