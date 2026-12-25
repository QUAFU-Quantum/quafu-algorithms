"""Run the eight-price European call example with the installed MLAE API.

This script supplies the option parameters, state preparation, and payoff
decoding. The default run reports the simulator fit and interval. Pass
--replay to fit archived Baihua flag counts offline instead.
"""

import argparse
from math import pi, sin

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation, UCRYGate, grover_operator

from quafu_algorithms import amplitude_estimation, estimate_amplitude


def decode_payoff(probability, scale, payoff_max):
    """Invert the first-order encoding for a fit within its flag probability range."""
    lower = sin(pi / 4 - scale / 2) ** 2
    upper = sin(pi / 4 + scale / 2) ** 2
    if not lower <= probability <= upper:
        raise ValueError(
            f"probability {probability:.5f} is outside the encoded range "
            f"[{lower:.5f}, {upper:.5f}]; payoff conversion skipped"
        )
    return payoff_max * (0.5 + (probability - 0.5) / scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Fit the public Baihua counts offline")
    args = parser.parse_args()

    # These model parameters match the eight-point QUAFU amplitude estimation page.
    spot, volatility, rate, time = 2.0, 0.4, 0.05, 40 / 365
    strike, scale = 1.896, 0.125
    mu = np.log(spot) + (rate - volatility**2 / 2) * time
    sigma = volatility * np.sqrt(time)
    mean = np.exp(mu + sigma**2 / 2)
    std = mean * np.sqrt(np.expm1(sigma**2))
    prices = np.linspace(max(0, mean - 3 * std), mean + 3 * std, 8)
    density = np.exp(-0.5 * ((np.log(prices) - mu) / sigma) ** 2) / prices
    weights = density / density.sum()
    payoff = np.maximum(prices - strike, 0)
    payoff_max = payoff.max()
    powers = (0, 1, 2)
    if args.replay:
        # Sum the published counts for each power. No circuit is submitted.
        zeros, hits = (551, 566, 544), (473, 458, 480)
        shots_returned = tuple(zero + hit for zero, hit in zip(zeros, hits))
        probability = estimate_amplitude(powers, hits, shots_returned)
        print(f"拟合概率 {probability:.5f}")
        try:
            decoded = decode_payoff(probability, scale, payoff_max)
        except ValueError as exc:
            print(exc)
        else:
            print(f"未折现到期收益的一阶估计 {decoded:.4f}")
        return

    angles = 2 * (np.pi / 4 + scale * (payoff / payoff_max - 0.5))

    # The price register carries square-root probabilities; q[0] carries the payoff flag.
    preparation = QuantumCircuit(4)
    preparation.append(StatePreparation(np.sqrt(weights)), [1, 2, 3])
    preparation.append(UCRYGate(angles.tolist()), [0, 1, 2, 3])
    oracle = QuantumCircuit(4)
    oracle.z(0)
    amplify = grover_operator(oracle, state_preparation=preparation)

    result = amplitude_estimation(
        preparation, amplify, objective_qubit=0, powers=powers, shots=1024, seed=3, confidence_level=0.95,
    )
    intervals = [(round(lo, 5), round(hi, 5)) for lo, hi in result.confidence_intervals]
    print(f"Grover 次数：{result.powers}")
    print(f"命中：{result.hits}，实收：{result.shots}")
    print(f"拟合概率：{result.amplitude:.5f}，近似 95% 区间：{intervals}")
    try:
        decoded = decode_payoff(result.amplitude, scale, payoff_max)
    except ValueError as exc:
        print(exc)
    else:
        print(f"未折现到期收益的一阶估计：{decoded:.4f}")
    print(f"离散模型的精确到期收益期望：{weights @ payoff:.4f}")


if __name__ == "__main__":
    main()
