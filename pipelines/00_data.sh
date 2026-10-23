#!/bin/bash
# Download the five public datasets (Zenodo, CC BY 4.0), check MD5 sums, build data/processed/ and check it against the
# fingerprint of the data behind the paper.  usage (from the repository root): bash pipelines/00_data.sh [--from-dir DIR]
set -euo pipefail
python3 data/download.py "$@"
python3 data/build.py
