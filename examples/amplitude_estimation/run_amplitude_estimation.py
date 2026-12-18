"""Run the eight-price European call example with the installed MLAE API.

This script supplies the option parameters, state preparation, and payoff
decoding. It reports the simulator fit and interval, then fits archived
Baihua flag counts offline. Both estimates use the ideal Grover model.
"""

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


def print_payoff(label, probability, scale, payoff_max):
    try:
        payoff = decode_payoff(probability, scale, payoff_max)
    except ValueError as exc:
        print(f"{label} {exc}")
    else:
        print(f"{label} probability {probability:.5f}, payoff estimate {payoff:.4f}")


def main():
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
    angles = 2 * (np.pi / 4 + scale * (payoff / payoff_max - 0.5))

    # The price register carries square-root probabilities; q[0] carries the payoff flag.
    preparation = QuantumCircuit(4)
    preparation.append(StatePreparation(np.sqrt(weights)), [1, 2, 3])
    preparation.append(UCRYGate(angles.tolist()), [0, 1, 2, 3])
    oracle = QuantumCircuit(4)
    oracle.z(0)
    amplify = grover_operator(oracle, state_preparation=preparation)

    powers = (0, 1, 2)
    result = amplitude_estimation(
        preparation, amplify, objective_qubit=0, powers=powers, seed=3, confidence_level=0.95,
    )
    print(f"Simulator hits {result.hits}, actual shots {result.shots}")
    print_payoff("Simulator", result.amplitude, scale, payoff_max)
    intervals = [(round(lo, 5), round(hi, 5)) for lo, hi in result.confidence_intervals]
    print(f"Approximate 95% likelihood-ratio intervals for the probability: {intervals}")
    print(f"Exact undiscounted payoff under the discrete model: {weights @ payoff:.4f}")

    # These aggregate flag counts are listed in the public Baihua experiment records.
    # Replay reads the numbers only. The likelihood assumes ideal Grover probabilities.
    probability = estimate_amplitude(powers, (473, 458, 480), (1024, 1024, 1024))
    print_payoff("Baihua replay", probability, scale, payoff_max)


if __name__ == "__main__":
    main()
