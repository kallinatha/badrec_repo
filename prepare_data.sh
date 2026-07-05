#!/bin/bash
# Run on the LOGIN node (has internet). Downloads all 3 datasets into ./data
# (shared home dir), so the GPU job can run offline.
set -e
source "$HOME/torch-env/bin/activate" 2>/dev/null || true
mkdir -p data
command -v gdown >/dev/null || pip install -q gdown
# D1 original Kaggle 6-class
[ -f data/original.zip ] || gdown "1rYInpjduIrwvBBPw9l7jyAssww_9Rozd" -O data/original.zip
mkdir -p data/original && (cd data/original && unzip -nq ../original.zip)
# D2 VideoBadminton 18-class
[ -f data/videobadminton.zip ] || gdown "1KW5Q8Hd8-J75FdnehMjHw1WvdXDv1UxB" -O data/videobadminton.zip
mkdir -p data/videobadminton && (cd data/videobadminton && unzip -nq ../videobadminton.zip)
# D3 student set
[ -d data/student ] || git clone --depth 1 https://github.com/rishabh8904/badminton.git data/student
echo "DATA READY under ./data"
