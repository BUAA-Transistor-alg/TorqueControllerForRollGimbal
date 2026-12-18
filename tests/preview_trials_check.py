"""离线验证连续预览目标的行程和跨圈方向。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from acquisition.preview_trials import TURN_DISTANCE, TURN_DURATION, pitch_poses, turn_targets, wrap_targets
from mpc.ui_mpc_config import TARGET_BOUNDS


def check(origin):
    t = np.arange(-.2, 2*TURN_DURATION+.25, .005)
    path = turn_targets(origin, t)
    sent = wrap_targets(path)
    assert np.all(sent >= np.array(TARGET_BOUNDS)[:, 0]) and np.all(sent <= np.array(TARGET_BOUNDS)[:, 1])
    np.testing.assert_allclose(np.unwrap(sent[:, 0]), path[:, 0], atol=1.e-12)
    middle = np.argmin(abs(t-TURN_DURATION))
    assert abs(path[middle, 0]-origin[0]-TURN_DISTANCE) < 1.e-12
    assert np.all(np.diff(path[:middle+1, 0]) >= -1.e-12)
    assert np.all(np.diff(path[middle:, 0]) <= 1.e-12)
    np.testing.assert_allclose(path[[0, -1]], [origin, origin], atol=1.e-12)
    speed = np.diff(path, axis=0)/.005
    accel = np.diff(speed, axis=0)/.005
    assert np.all(abs(speed) < [2.3, 2., 1.8]) and np.all(abs(accel) < [10., 14., 14.])
    for pose, torque in pitch_poses(origin):
        target = wrap_targets(pose)
        assert np.all(target >= np.array(TARGET_BOUNDS)[:, 0]) and np.all(target <= np.array(TARGET_BOUNDS)[:, 1])
        assert abs(np.unwrap([origin[0], target[0]])[1]-pose[0]) < 1.e-12
        assert (pose[2]-origin[2])*torque < 0.


if __name__ == '__main__':
    for big in (-2.38, 0., 2.38):
        for small in (-.035, .035):
            for pitch in (-.29, -.23):
                check(np.array([big, small, pitch]))
    print('多圈轨迹和双 yaw 位姿测试通过')
