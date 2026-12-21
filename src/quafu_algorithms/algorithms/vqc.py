"""Public VQC API for training and prediction with an angle-encoded circuit.

This module validates normalized inputs, stores trained angles and the decision
threshold, and converts exact readout probabilities or backend counts to labels.
The Qiskit implementation constructs and trains the circuit. The shared sampler
handles finite-shot execution.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from math import isfinite, ulp
from numbers import Integral, Real
from typing import Optional, Union

import numpy as np
from qiskit import QuantumCircuit

from ..execution.backends import run_counts
from ..implementations.qiskit.vqc import classifier_circuit, parity_probability, positive_probability, train_classifier


def _angles(values):
    if isinstance(values, (Mapping, Set)):
        raise ValueError("Provide features or angles as an ordered sequence")
    try:
        angles = tuple(values)
    except TypeError as error:
        raise ValueError("Provide one finite angle per feature") from error
    if not angles or any(not isinstance(angle, Real) or not isfinite(angle) for angle in angles):
        raise ValueError("Provide one finite angle per feature")
    return tuple(map(float, angles))


def _features(values, width=None):
    features = _angles(values)
    if (width is not None and len(features) != width) or any(not 0 <= x <= 1 for x in features):
        raise ValueError("Provide one feature in [0, 1] per model qubit")
    return features


@dataclass(frozen=True)
class VQCModel:
    """Trained angles for the RY parity classifier, ordered by input feature."""

    theta: tuple[float, ...]
    threshold: float = 0.5

    def __post_init__(self):
        object.__setattr__(self, "theta", _angles(self.theta))
        if not isinstance(self.threshold, Real) or not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        object.__setattr__(self, "threshold", float(self.threshold))

    @property
    def n_features(self) -> int:
        return len(self.theta)


@dataclass(frozen=True)
class VQCTrainingResult:
    """Fitted model and mean squared training error before and after training."""

    model: VQCModel
    initial_loss: float
    loss: float
    steps: int


@dataclass(frozen=True)
class VQCPredictionResult:
    """Readout-one probability or frequency, predicted label and circuit."""

    probability: float
    label: int
    circuit: QuantumCircuit
    counts: Optional[dict[str, int]] = None
    record: Optional[dict] = None

    @property
    def shots_returned(self) -> Optional[int]:
        return None if self.counts is None else sum(self.counts.values())


def vqc(
    data,
    *,
    mode: str,
    model: Optional[VQCModel] = None,
    backend: str = "simulator",
    initial=None,
    threshold: float = 0.5,
    steps: int = 20,
    rate: float = 0.8,
    shots: Optional[int] = None,
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
) -> Union[VQCTrainingResult, VQCPredictionResult]:
    """Train a binary classifier or predict for one normalized feature vector.

    In train mode, provide nonempty (features, label) rows with a common width,
    feature values in [0, 1] and labels 0 or 1. The simulator starts with the
    supplied initial angles, if any, and updates them for the requested number
    of steps at the given learning rate. Read the fitted model and both
    training losses from VQCTrainingResult.

    In predict mode, provide one feature vector in the training order and the
    fitted model. The predicted class is 1 when the final-qubit probability
    reaches the stored threshold, including equality. Leave initial, threshold,
    steps and rate at their defaults when predicting. With no shots, local
    execution returns an exact probability up to floating-point roundoff.
    Finite sampling returns a frequency based on shots_returned. Device
    execution submits a new task and includes its receipt in record.
    """
    if mode == "train":
        if backend != "simulator" or model is not None or shots is not None:
            raise ValueError("Train locally with exact probabilities and without a fitted model")
        if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if isinstance(rate, bool) or not isinstance(rate, Real) or not isfinite(rate) or rate <= 0:
            raise ValueError("rate must be a finite positive number")
        try:
            training_rows = iter(data)
        except TypeError as error:
            raise ValueError("Provide training rows of (features, binary label)") from error
        # The first row fixes the feature width for the training set and fitted model.
        rows = []
        width = None
        for row in training_rows:
            try:
                values, label = row
            except (TypeError, ValueError) as error:
                raise ValueError("Provide training rows of (features, binary label)") from error
            features = _features(values, width)
            width = len(features)
            if not isinstance(label, (bool, np.bool_, Integral)) or label not in (0, 1):
                raise ValueError("Training labels must be 0 or 1")
            rows.append((features, int(label)))
        if not rows:
            raise ValueError("Provide at least one training row")
        # Preserve the archived two-feature starting point when using the default angles.
        start = VQCModel((0.55,) + (-0.5,) * (width - 1) if initial is None else initial, threshold)
        if start.n_features != width:
            raise ValueError("Provide one initial angle per feature")
        theta, initial_loss, loss = train_classifier(rows, start.theta, steps=steps, rate=rate)
        return VQCTrainingResult(VQCModel(theta, start.threshold), initial_loss, loss, int(steps))

    if mode != "predict":
        raise ValueError("mode must be 'train' or 'predict'")
    if not isinstance(model, VQCModel):
        raise ValueError("Prediction requires a trained VQCModel")
    if initial is not None or (threshold, steps, rate) != (0.5, 20, 0.8):
        raise ValueError("initial, threshold, steps and rate are training-only; prediction uses the fitted model")
    features = _features(data, model.n_features)
    if backend == "simulator" and shots is None:
        circuit = classifier_circuit(features, model.theta)
        probability = positive_probability(circuit)
        # Accumulated statevector error grows with circuit width. Near a fair
        # split, recompute the parity instead of snapping to a nearby threshold.
        if abs(probability - 0.5) <= 8 * model.n_features * ulp(1.0):
            probability = parity_probability(features, model.theta)
        elif abs(probability - model.threshold) <= 4 * ulp(model.threshold):
            probability = model.threshold
        return VQCPredictionResult(probability, int(probability >= model.threshold), circuit)

    circuit = classifier_circuit(features, model.theta, measure=True)
    (counts,), record = run_counts(
        [circuit], backend=backend, shots=1024 if shots is None else shots,
        seed=seed, timeout=timeout, task_name="QUAFU VQC prediction",
    )
    # A device may return fewer shots than requested, so use the readout total.
    probability = counts.get("1", 0) / sum(counts.values())
    return VQCPredictionResult(probability, int(probability >= model.threshold), circuit, counts, record)
