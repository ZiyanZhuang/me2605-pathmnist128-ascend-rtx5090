"""Transition schedules shared by the numerical check and target-device trainer."""

from math import expm1, log

BASE_BETA = .999
SHORT_BETA = .99
SWITCH_STEP = 1407


def second_moment(step, window):
    elapsed = max(0, step - SWITCH_STEP)
    short_steps = min(elapsed, window)
    beta = SHORT_BETA if 0 < elapsed <= window else BASE_BETA
    mass = -expm1((step - short_steps) * log(BASE_BETA) + short_steps * log(SHORT_BETA))
    return beta, mass


def bn_weight(epoch, policy):
    if policy == "none" or epoch < 2:
        return 0.0
    return min(.5, .125 * 2 ** (epoch - 2))
