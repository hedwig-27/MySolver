#!/usr/bin/env bash
set -euo pipefail

bash scripts/run_generated_suite.sh
python scripts/plot_generated_results.py
