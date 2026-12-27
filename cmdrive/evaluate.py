"""Confidence intervals for success rates."""
import math


def wilson(k, n, z=1.96):
    """95% confidence interval for a success rate of k out of n."""
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0.0, (mid - half) / d), 3), round(min(1.0, (mid + half) / d), 3)]
