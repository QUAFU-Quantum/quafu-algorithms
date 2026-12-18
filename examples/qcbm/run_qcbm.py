"""Fit a joint distribution and sample it with a quantum circuit Born machine."""

# 用合成的两站降雨频数拟合目标线路，并输出计数、实收次数和总变差距离。
# 默认在本地采样。显式传入 --backend Baihua 会提交新任务。

import argparse

from quafu_algorithms import qcbm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("simulator", "Baihua"), default="simulator")
    args = parser.parse_args()

    # 位串按 00、01、10、11 排列，左位对应 A 站，右位对应 B 站。
    daily_counts = (40, 10, 15, 35)
    # 用总天数归一化，拟合整个联合分布。
    target = [count / sum(daily_counts) for count in daily_counts]
    fit = qcbm(target, mode="train")
    # 两个后端采样时都用拟合后的原始角度。固定种子只用于本地模拟。
    measured = qcbm(fit.model, mode="sample", backend=args.backend, shots=1024, seed=7, timeout=600)
    print("Angles:", tuple(round(angle, 4) for angle in fit.model.angles))
    print("Ideal probabilities:", {bits: round(p, 6) for bits, p in fit.probabilities.items()})
    print("Counts:", measured.counts)
    print(f"Actual shots: {measured.shots_returned}; TVD: {measured.tvd:.4f}")


if __name__ == "__main__":
    main()
