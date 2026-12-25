"""Compare exact and sampled kernels for reference and query rows without a classifier."""

import numpy as np

from quafu_algorithms import fidelity_kernel


def main():
    reference = np.array([
        [1.384947521825619, 2.893917596310496],
        [1.4093625112960904, 0.8971339803897993],
    ])
    query = np.array([
        [0.9687867483326984, 3.157607252959812],
        [1.3284344595871562, 1.3428976653603335],
    ])
    bandwidth = 0.5
    exact = fidelity_kernel(query, reference, bandwidth=bandwidth)
    # Keep the feature map fixed and use one reproducible stream for both sampled matrices.
    rng = np.random.default_rng(2)
    sampled_reference = fidelity_kernel(reference, reference, bandwidth=bandwidth, shots=1024, rng=rng)
    sampled_query = fidelity_kernel(query, reference, bandwidth=bandwidth, shots=1024, rng=rng)

    print(f"精确查询核矩阵：{exact.kernel_matrix.round(4).tolist()}")
    print(f"采样参考核矩阵：{sampled_reference.kernel_matrix.round(4).tolist()}")
    print(f"采样查询核矩阵：{sampled_query.kernel_matrix.round(4).tolist()}")


if __name__ == "__main__":
    main()
