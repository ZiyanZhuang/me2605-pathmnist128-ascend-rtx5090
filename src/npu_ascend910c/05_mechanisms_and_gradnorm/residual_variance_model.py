"""Test a covariance-aware residual scale in an explicitly synthetic model."""

import json
from math import isclose, sqrt
from pathlib import Path
from random import Random
from statistics import covariance, pvariance
import sys


def post_variance(skip_variance, residual_variance, cross, scale):
    return skip_variance + 2 * cross * scale + residual_variance * scale ** 2


def closest_scale(skip_variance, residual_variance, cross, wanted, low=.75, high=1.0):
    """Minimize absolute variance error, choosing the largest scale among exact ties."""
    if residual_variance == 0:
        return high
    turning = -cross / residual_variance
    possibilities = [low, high]
    if low <= turning <= high:
        possibilities.append(turning)
    discriminant = cross ** 2 - residual_variance * (skip_variance - wanted)
    if discriminant >= 0:
        candidates = [turning + sign * sqrt(discriminant) / residual_variance for sign in (-1,1)]
        feasible = [a for a in candidates if low <= a <= high]
        if feasible:
            return max(feasible)
    return min(possibilities, key=lambda a: (abs(post_variance(skip_variance,residual_variance,cross,a)-wanted), -a))


def example(rng, skip, residual, correlation, target):
    sample_count = 4096
    x = [rng.gauss(0,1) for _ in range(sample_count)]
    y = [rng.gauss(0,1) for _ in range(sample_count)]
    skip_samples = [sqrt(skip)*v for v in x]
    residual_samples = [sqrt(residual)*(correlation*a+sqrt(1-correlation**2)*b) for a,b in zip(x,y)]
    va, vb = pvariance(skip_samples), pvariance(residual_samples)
    cross = covariance(skip_samples,residual_samples)*(sample_count-1)/sample_count
    choice = closest_scale(va,vb,cross,target)
    computed = {str(k):post_variance(va,vb,cross,k) for k in (.75,.9,1.,choice)}
    for k,v in computed.items():
        numeric = pvariance(a+float(k)*b for a,b in zip(skip_samples,residual_samples))
        if not isclose(v,numeric,rel_tol=1e-12,abs_tol=1e-13):
            raise ArithmeticError("Variance identity mismatch")
    discrete = min(abs(post_variance(va,vb,cross,.75+i/16000)-target) for i in range(4001))
    chosen_error = abs(post_variance(va,vb,cross,choice)-target)
    if chosen_error > discrete+1e-12:
        raise ArithmeticError("Quadratic projection lost against grid")
    return {"synthetic_input": {"skip_variance":skip,"residual_variance":residual,"correlation":correlation,"target":target},
            "sample_count":sample_count,"sample": {"skip_variance":va,"residual_variance":vb,"cross_covariance":cross},
            "selected_scale":choice,"variance_at_selected_scale":post_variance(va,vb,cross,choice),
            "absolute_errors":{k:abs(v-target) for k,v in computed.items()}}


def main(path):
    rng=Random(2026120502)
    examples=[example(rng,1.0,1.0,rho,target) for rho in (-.8,-.3,.3,.8) for target in (.55,1.3,2.4)]
    regression=closest_scale(1.,1.,-.9,.18)
    if not isclose(regression,.9,abs_tol=1e-14):
        raise ArithmeticError("Interior optimum was missed")
    path.write_text(json.dumps({"kind":"synthetic variance projection","seeds":1,"scenarios":examples,
                                "interpretation":"Moment matching of one channel at fixed weights; it does not predict training quality."},
                               indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
