"""校验 UI 的 MPC 模型惯量来源：默认取 CAD 先验，可切回纯辨识值。"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

import params
import ui
from mpc import ui_mpc_config as mpc_config

raw = np.load(mpc_config.MODEL_PATH)["model"]
hybrid = ui.load_mpc_model(mpc_config.MODEL_PATH)
identified = ui.load_mpc_model(mpc_config.MODEL_PATH, inertia="identified")

for joint in range(4):
    if abs(hybrid.mass[joint] - raw[joint]) > 1e-12:
        raise RuntimeError("默认 MPC 模型的质量没有取辨识值")
    if abs(identified.mass[joint] - raw[joint]) > 1e-12:
        raise RuntimeError("identified 模式的质量与模型文件不一致")
    for component in range(3):
        if abs(hybrid.com[joint][component] - raw[4 + 3 * joint + component]) > 1e-12:
            raise RuntimeError("默认 MPC 模型的质心没有取辨识值")
    for component in range(6):
        cad = params.INERTIA[joint][component]
        if abs(hybrid.inertia[joint][component] - cad) > 1e-12:
            raise RuntimeError("默认 MPC 模型的惯量没有取 CAD 先验")
        if abs(identified.inertia[joint][component] - raw[16 + 6 * joint + component]) > 1e-12:
            raise RuntimeError("identified 模式的惯量与模型文件不一致")
    if abs(hybrid.damping[joint] - raw[52 + joint]) > 1e-12:
        raise RuntimeError("默认 MPC 模型的阻尼没有取辨识值")
print("UI 的 MPC 模型惯量来源校验通过")
