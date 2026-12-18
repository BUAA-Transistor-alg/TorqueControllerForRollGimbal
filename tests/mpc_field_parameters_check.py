"""核对独立 C++ 控制器的内置模型与现场界面参数。"""

import io
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import params
from mpc import ui_mpc_config as config


def main() -> None:
    with np.load(config.MODEL_PATH) as data:
        model = np.array(data["model"], dtype=np.float64)
    if config.INERTIA_SOURCE == "cad":
        model[16:40] = np.ravel(params.INERTIA)
    elif config.INERTIA_SOURCE != "identified":
        raise ValueError("未知的现场惯量来源")
    bounds = np.asarray(config.TARGET_BOUNDS)
    expected = np.concatenate((model, [params.GRAVITY], config.TORQUE_LIMIT,
                               bounds[:, 0], bounds[:, 1], [config.LIMIT_MARGIN,
                               config.BASE_MOTION_TIME_CONSTANT, config.ANGULAR_VELOCITY_LIMIT,
                               config.CONTROL_DT, config.HORIZON]))
    result = subprocess.check_output([sys.argv[1], "--field-parameters"])
    np.testing.assert_array_equal(np.loadtxt(io.BytesIO(result)), expected)


if __name__ == "__main__":
    main()
