"""Train a binary classifier and evaluate a held-out synthetic sample."""

# 用合成的双特征质检数据训练模型，再输出留出集准确率和单样本预测。
# 显式选择 --backend Baihua 时，用同一份样本和角度提交真机测量。

import argparse
from random import Random

from quafu_algorithms import VQCModel, vqc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("simulator", "Baihua"), default="simulator")
    args = parser.parse_args()

    rng = Random(42)
    features = [(rng.random(), rng.random()) for _ in range(120)]
    # 合成样本恰有一个特征达到各自门槛时，标为缺陷。
    rows = [(x, int((x[0] >= 0.58) != (x[1] >= 0.43))) for x in features]
    # 前 72 行用于训练，后 48 行仅用于评估。
    fit = vqc(rows[:72], mode="train")
    correct = sum(vqc(x, mode="predict", model=fit.model).label == label for x, label in rows[72:])
    print(f"Held-out accuracy: {correct}/48")

    # 复用历史实验的三位小数角度，保留训练时设定的分类阈值。
    model = VQCModel(tuple(round(angle, 3) for angle in fit.model.theta), threshold=fit.model.threshold)
    sample = (0.80, 0.30)
    ideal = vqc(sample, mode="predict", model=model)
    print(f"Angles: {model.theta}")
    print(f"Ideal prediction: label={ideal.label}, probability={ideal.probability:.6f}")

    if args.backend == "Baihua":
        # 显式选择 Baihua 后才提交新任务，沿用模拟时的输入和角度。
        live = vqc(sample, mode="predict", model=model, backend="Baihua", shots=1024, timeout=600)
        print(f"Actual shots: {live.shots_returned}; counts: {live.counts}")
        print(f"Baihua prediction: label={live.label}, frequency={live.probability:.6f}")


if __name__ == "__main__":
    main()
