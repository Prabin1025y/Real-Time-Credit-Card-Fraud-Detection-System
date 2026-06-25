
import numpy as np

def psi(
    expected,
    actual,
    bins=10
):
    expected = np.asarray(expected)
    actual = np.asarray(actual)

    breakpoints = np.percentile(
        expected,
        np.arange(
            bins + 1
        )
        / bins
        * 100
    )

    expected_counts = np.histogram(
        expected,
        bins=breakpoints
    )[0]

    actual_counts = np.histogram(
        actual,
        bins=breakpoints
    )[0]

    expected_perc = (
        expected_counts
        / len(expected)
    )

    actual_perc = (
        actual_counts
        / len(actual)
    )

    expected_perc = np.where(
        expected_perc == 0,
        0.0001,
        expected_perc
    )

    actual_perc = np.where(
        actual_perc == 0,
        0.0001,
        actual_perc
    )

    value = np.sum(
        (
            actual_perc
            - expected_perc
        )
        *
        np.log(
            actual_perc
            / expected_perc
        )
    )

    return float(value)