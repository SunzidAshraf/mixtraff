"""Detect, track and count vehicles in mixed Bangladeshi traffic."""

CLASSES = ("rickshaw", "cng", "bus", "car", "motorbike", "easybike", "truck", "bicycle", "leguna", "other")
TARGETS = CLASSES[:5]  # the five types reported first
