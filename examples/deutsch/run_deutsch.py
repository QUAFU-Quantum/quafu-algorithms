"""Classify four one-bit truth tables with the local Deutsch simulator."""

from quafu_algorithms import deutsch


def main():
    # Each truth table defines a reversible oracle queried coherently once per shot.
    for f0, f1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        result = deutsch(f0, f1, shots=32, seed=3)
        print(f"f(0)={f0}, f(1)={f1}: {result.classification}, counts={result.counts}")


if __name__ == "__main__":
    main()
