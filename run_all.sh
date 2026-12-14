#!/bin/sh
# Reproduce every figure and table of the paper (about 10 minutes on one core).
set -e
mkdir -p out figs tables
python 00_quick_check.py
python 01_dynamics.py
python 02_bifurcation_lyapunov.py
python 03_parameter_planes.py
python 04_initial_uniformity.py
python 05_complexity.py
python 06_precision.py
python 07_security.py
python 08_attacks_ablation_robustness.py
python 09_security_figures.py
python 10_schematics.py
python 11_tables.py
python 12_concept_figure.py
