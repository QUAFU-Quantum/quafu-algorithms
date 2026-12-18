"""Demonstrate simulated measurements, ordered-bit extraction and draw replay."""

from quafu_algorithms import commit_draw, fair_draw, qrng, toeplitz_extract


def main():
    sample = qrng(n_qubits=3, shots=128, seed=5)
    print(f"Simulator counts ({sample.shots} shots): {sample.counts}")

    # The extractor takes an ordered bit string and its own seed.
    print(f"Toeplitz known vector: {toeplitz_extract('1011', 3, '110101')}")

    candidates = ["A", "B", "C", "D", "E"]
    draw_id = "local-demo"
    commitment = commit_draw(candidates, 2, sample.counts, draw_id=draw_id)
    print(f"Commitment: {commitment}")

    # A real draw uses the independent seed source announced in advance.
    result = fair_draw(
        candidates, 2, sample.counts,
        draw_id=draw_id, commitment=commitment, public_seed=bytes(range(32)),
    )
    print(f"Replayed selection: {result.selected}")


if __name__ == "__main__":
    main()
