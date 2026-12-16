"""校验结构模态陷波器的频响：模态频率处衰减，低频与高频基本直通。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

from controllers import _NotchBank
from mpc import ui_mpc_config as config


def gain(freq: float, bank: _NotchBank, dt: float = 0.01, seconds: float = 4.0) -> float:
    bank.reset()
    steps = int(round(seconds / dt))
    skip = int(round(1.0 / dt))
    amplitude = []
    for k in range(steps):
        x = np.sin(2.0 * np.pi * freq * k * dt)
        y = bank.step(np.array([x, x, x]))[0]
        if k >= skip:
            amplitude.append(y)
    response = np.asarray(amplitude)
    reference = np.sin(2.0 * np.pi * freq * np.arange(skip, steps) * dt)
    # 最小二乘投影到正弦与余弦，避免相位误差影响幅值
    basis = np.column_stack([reference, np.cos(2.0 * np.pi * freq * np.arange(skip, steps) * dt)])
    coef, *_ = np.linalg.lstsq(basis, response, rcond=None)
    return float(np.hypot(coef[0], coef[1]))


def main() -> None:
    bank = _NotchBank(config.NOTCH_FREQ_HZ, config.NOTCH_Q, 1.0 / config.CONTROL_DT,
                      config.NOTCH_DEPTH_DB)
    target = 10.0 ** (config.NOTCH_DEPTH_DB / 20.0)
    gains = {f: gain(f, bank) for f in config.NOTCH_FREQ_HZ}
    low = gain(1.0, bank)
    high = gain(20.0, bank)
    middle = gain(8.2, bank)
    print("陷波频响增益：", {round(f, 2): round(g, 4) for f, g in gains.items()},
          "1Hz", round(low, 4), "8.2Hz", round(middle, 4), "20Hz", round(high, 4))
    for freq, value in gains.items():
        if abs(value - target) > 0.06:
            raise RuntimeError(f"{freq:.2f} Hz 陷波增益偏离目标：{value:.4f} 对 {target:.4f}")
    if low < 0.95 or high < 0.95:
        raise RuntimeError(f"陷波器对通带影响过大：1Hz {low:.3f}, 20Hz {high:.3f}")
    if middle < 0.5:
        raise RuntimeError(f"陷波器带宽过宽，8.2 Hz 衰减过大：{middle:.3f}")
    bank.reset()
    if np.any(bank.filters[0][0].z != 0.0) or np.any(bank.filters[0][1].z != 0.0):
        raise RuntimeError("陷波器复位没有清除状态")
    print("结构模态陷波频响校验通过")


if __name__ == "__main__":
    main()
