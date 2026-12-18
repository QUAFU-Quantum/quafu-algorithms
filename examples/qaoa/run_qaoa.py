"""Find a cut of a four-vertex cycle with the local QAOA simulator."""

from quafu_algorithms import QUBOProblem, qaoa


def main():
    edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)]
    problem = QUBOProblem.from_maxcut(4, edges)
    result = qaoa(problem, shots=1024, seed=0)

    # The minimized QUBO energy is the negative of the cut weight.
    print(f"Expected cut weight: {-result.value:.6f}")
    print(f"Best sampled cut weight: {-result.best_value:g}")
    print(f"Best sampled assignment: {result.best_solution}")


if __name__ == "__main__":
    main()
