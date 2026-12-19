import math

from datascout.stats import bootstrap_ci, fmt_ci, paired_bootstrap_diff


def test_ci_brackets_the_mean_and_shrinks_with_more_data():
    small = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1])
    big = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1] * 25)
    assert small[1] <= small[0] <= small[2] and big[1] <= big[0] <= big[2]
    assert (big[2] - big[1]) < (small[2] - small[1])
    assert math.isclose(small[0], 0.75)


def test_ci_is_reproducible_and_handles_empty():
    assert bootstrap_ci([1, 0, 1]) == bootstrap_ci([1, 0, 1])
    assert math.isnan(bootstrap_ci([])[0]) and fmt_ci(bootstrap_ci([])) == "n/a"


def test_paired_difference_detects_real_and_ignores_null_differences():
    same = paired_bootstrap_diff([1, 0, 1, 0] * 10, [1, 0, 1, 0] * 10)
    assert same == (0.0, 0.0, 0.0)
    better = paired_bootstrap_diff([1] * 30 + [0] * 10, [1] * 10 + [0] * 30)
    assert better[1] > 0                                       # interval excludes zero
    noisy = paired_bootstrap_diff([1, 0, 1, 1, 0, 0], [0, 1, 1, 0, 1, 0])
    assert noisy[1] < 0 < noisy[2]                             # 6 questions: cannot tell
