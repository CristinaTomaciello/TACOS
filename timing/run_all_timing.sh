#!/bin/bash
# Runs every timing measurement of the thesis models, one after the other.
# Executed INSIDE the container (see run_timing.sh), from /workspace/timing.
set -u
cd /workspace/timing
python check_files.py
for D in restaurant laptop; do
  python time_modernbert.py --domain $D
  python time_pipeline_gliner25.py --domain $D
  for V in v1 v2; do
    python time_joint.py --model gliner2  --domain $D --version $V
    python time_joint.py --model gliner25 --domain $D --version $V
  done
done
