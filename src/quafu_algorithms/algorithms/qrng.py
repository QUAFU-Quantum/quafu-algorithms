"""Public QRNG sampling, ordered-bit extraction, and reproducible draws.

Sampling or replay produces a histogram. Toeplitz extraction consumes
ordered bits under a caller-validated source model. The draw protocol
commits a roster and histogram, then uses a separately published seed.
"""

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from json import dumps
from math import log2
from numbers import Integral
from typing import Optional

from qiskit import QuantumCircuit

from ..execution.backends import run_counts


@dataclass(frozen=True)
class QRNGResult:
    """Bit-string counts, measured marginals, and a descriptive histogram statistic."""

    backend: str
    n_qubits: int
    counts: dict[str, int]
    shots: int
    ones: tuple[float, ...]
    histogram_min_entropy: float
    record: Optional[dict]


@dataclass(frozen=True)
class FairDrawResult:
    """Verified commitment, supplied public seed, and IDs in selection order."""

    draw_id: str
    commitment: str
    public_seed: bytes
    selected: tuple[str, ...]


def _normalize_counts(counts, width=None):
    if not isinstance(counts, Mapping) or not counts:
        raise ValueError("Provide a nonempty histogram of fixed-width bit strings")
    normalized = {}
    for bits, count in counts.items():
        if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
            raise ValueError("Histogram keys must be binary bit strings")
        if width is None:
            width = len(bits)
        if len(bits) != width:
            raise ValueError("Histogram bit strings must match the expected width")
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError("Histogram counts must be nonnegative integers")
        if count:
            normalized[bits] = int(count)
    if not normalized:
        raise ValueError("Histogram contains no observed shots")
    return normalized


def qrng(
    n_qubits: int = 8,
    shots: int = 1024,
    *,
    backend: str = "simulator",
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
    counts: Optional[Mapping[str, int]] = None,
) -> QRNGResult:
    """Measure independent Hadamards, or read a histogram with backend='replay'.

    The sample uses n_qubits Hadamard measurements per shot. Choose the
    simulator or a fixed QUAFU backend and pass the requested shots. The
    simulator supports up to 20 qubits and uses a classical random generator
    controlled by seed. For cloud execution, timeout is the wait limit in
    seconds. Replay ignores shots and derives the actual shot total from
    the supplied counts. The n_qubits argument specifies the key width.

    The result gives counts, actual shots, observed fractions of ones,
    and the cloud record when available. `ones[i]` uses c[i], counted
    from the right of each bit string. Histogram min-entropy is the
    descriptive -log2(maximum observed frequency) per observed bit string.
    The histogram omits measurement order and provides no calibrated entropy
    bound. Bit extraction requires a separately validated source model.
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, Integral) or n_qubits <= 0:
        raise ValueError("n_qubits must be a positive integer")
    n_qubits = int(n_qubits)
    if backend == "replay":
        if seed is not None or timeout is not None:
            raise ValueError("Replay does not use seed or timeout")
        normalized = _normalize_counts(counts, n_qubits)
        record = None
    else:
        if counts is not None:
            raise ValueError("Only replay accepts a supplied histogram")
        if backend == "simulator" and n_qubits > 20:
            raise ValueError("The local QRNG simulator supports at most 20 qubits")
        circuit = QuantumCircuit(n_qubits, n_qubits)
        circuit.h(range(n_qubits))
        circuit.measure(range(n_qubits), range(n_qubits))
        (sample,), record = run_counts(
            [circuit], backend=backend, shots=shots, seed=seed, timeout=timeout, task_name="QUAFU QRNG",
        )
        normalized = _normalize_counts(sample, n_qubits)

    # A count key prints c[0] at the right. Normalize by the received shots.
    total = sum(normalized.values())
    ones = tuple(
        sum(count for bits, count in normalized.items() if bits[-index - 1] == "1") / total
        for index in range(n_qubits)
    )
    entropy = log2(total) - log2(max(normalized.values()))
    return QRNGResult(backend, n_qubits, normalized, total, ones, entropy, record)


def _ordered_bits(values, name):
    if isinstance(values, str):
        if not values or set(values) - {"0", "1"}:
            raise ValueError(f"{name} must contain only 0 and 1")
        return values
    if isinstance(values, (bytes, bytearray, memoryview, Mapping, Set)):
        raise ValueError(f"{name} must be ordered, unpacked bits")
    try:
        bits = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must be ordered, unpacked bits") from error
    if not bits or any(not isinstance(bit, Integral) or bit not in (0, 1) for bit in bits):
        raise ValueError(f"{name} must contain only 0 and 1")
    return "".join("1" if bit else "0" for bit in bits)


def toeplitz_extract(bits, output_bits: int, seed_bits) -> str:
    """Multiply ordered input bits by the seed's Toeplitz matrix over GF(2).

    Inputs may be strings of 0/1 or ordered iterables of bit integers, with
    the first supplied element at index zero. For input length L, output
    element i uses seed[L - 1 + i - j] at input index j. The first
    L + output_bits - 1 seed bits define the matrix; additional bits
    are permitted for byte padding. The output is a string of 0 and 1.

    The output is deterministic given the ordered bits and seed.
    Randomness extraction requires an independently chosen uniform seed and
    a source model that justifies the requested output length.
    """
    if isinstance(output_bits, bool) or not isinstance(output_bits, Integral) or output_bits <= 0:
        raise ValueError("output_bits must be a positive integer")
    raw_bits = _ordered_bits(bits, "bits")
    seed = _ordered_bits(seed_bits, "seed_bits")
    length = len(raw_bits)
    required = length + int(output_bits) - 1
    if len(seed) < required:
        raise ValueError(f"seed_bits must provide at least {required} bits")

    source = int(raw_bits[::-1], 2)
    diagonals = int(seed[:required], 2)
    mask = (1 << length) - 1
    # Shifting the diagonal window exposes its next row in source-bit order.
    return "".join(
        str(bin(source & ((diagonals >> shift) & mask)).count("1") % 2)
        for shift in reversed(range(output_bits))
    )


def commit_draw(candidates: Sequence[str], k: int, counts: Mapping[str, int], *, draw_id: str) -> str:
    """Commit to the draw identifier, ordered candidate IDs, size and histogram.

    Provide unique candidate IDs in the announced order, a number k of
    selections between one and the roster size, and the count histogram
    tied to draw_id. The returned string is the SHA-256 digest in hex.

    Announce the source and selection rule for the independent future seed,
    and publish the commitment before the seed becomes known. The caller
    records when the commitment was published and verifies the seed's origin.
    """
    if not isinstance(draw_id, str) or not draw_id.strip():
        raise ValueError("Provide a nonempty draw_id")
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise ValueError("candidates must be an ordered sequence of IDs")
    if any(not isinstance(candidate, str) or not candidate.strip() for candidate in candidates):
        raise ValueError("Each candidate ID must be a nonempty string")
    if len(set(candidates)) != len(candidates):
        raise ValueError("Candidate IDs must be unique")
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= len(candidates):
        raise ValueError("k must be between one and the number of candidates")
    payload = {
        "draw_id": draw_id,
        "candidates": list(candidates),
        "k": int(k),
        "counts": _normalize_counts(counts),
    }
    # Sort the histogram's keys for replay while preserving candidate order.
    canonical = dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")
    return sha256(b"quafu-fair-draw-commit-v1\0" + canonical).hexdigest()


def fair_draw(
    candidates: Sequence[str],
    k: int,
    counts: Mapping[str, int],
    *,
    draw_id: str,
    commitment: str,
    public_seed: bytes,
) -> FairDrawResult:
    """Verify the published commitment and replay a draw without replacement.

    Reuse the original candidate order, selection count k, histogram, and
    draw_id with the published commitment. The public_seed argument supplies
    at least 32 bytes from the previously announced independent source.
    The caller verifies publication timing, seed origin and the announced
    selection rule. The result includes the verified commitment, seed, and
    IDs in selection order.
    """
    pool = list(candidates) if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)) else candidates
    expected = commit_draw(pool, k, counts, draw_id=draw_id)
    if not isinstance(commitment, str) or not commitment.isascii() or not compare_digest(commitment, expected):
        raise ValueError("Draw inputs do not match the published commitment")
    if not isinstance(public_seed, bytes) or len(public_seed) < 32:
        raise ValueError("public_seed must supply at least 32 bytes")

    # Bind the external seed to the verified draw before expanding it into blocks.
    key = sha256(b"quafu-fair-draw-seed-v1\0" + bytes.fromhex(expected) + public_seed).digest()
    selected = []
    counter = 0
    space = 1 << 256
    for _ in range(k):
        size = len(pool)
        # The accepted range contains the same number of values for each index.
        limit = space - space % size
        while True:
            block = sha256(key + counter.to_bytes(32, "big")).digest()
            counter += 1
            value = int.from_bytes(block, "big")
            if value < limit:
                break
        index = value % size
        selected.append(pool[index])
        pool[index] = pool[-1]
        pool.pop()
    return FairDrawResult(draw_id, expected, public_seed, tuple(selected))
