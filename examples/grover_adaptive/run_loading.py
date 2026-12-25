"""Encode a four-item load and demonstrate adaptive and fixed-threshold search locally."""

import numpy as np

from quafu_algorithms import grover_adaptive_search


def main():
    weights = np.array([2, 3, 4, 5])
    values = np.array([3, 4, 5, 6])
    capacity = 5
    # Column i comes from bit i of the candidate number and selects cargo i.
    loads = (np.arange(16)[:, None] >> np.arange(4)) & 1
    # Negating feasible values turns maximization into a lower-is-better score.
    scores = np.where(loads @ weights <= capacity, -(loads @ values), 1)

    result = grover_adaptive_search(scores, max_failures=8, rng=np.random.default_rng(2))
    print(f"候选编号：{result.index}")
    print(f"装载方案：{loads[result.index].tolist()}")
    print(f"候选得分：{result.score:.1f}")
    print(f"门槛记录：{list(result.thresholds)}")

    # The best single item scores -6. Only loading the first two items improves it.
    check = grover_adaptive_search(
        scores, shots=1024, threshold=-6, iterations=2, max_rounds=1, rng=np.random.default_rng(2),
    )
    (round_,) = check.rounds
    print(f"固定门槛：{round_.threshold:g}，Grover 迭代：{round_.iterations} 次")
    print(f"本地实收：{round_.shots_returned}，命中：{round_.hits}，命中率：{round_.hit_rate:.2%}")


if __name__ == "__main__":
    main()
