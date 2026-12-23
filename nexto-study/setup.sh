#!/usr/bin/env bash
# Everything the scripts need, at the versions they were tested with (Linux, Python 3.13). No GPU, no Rocket League install.
set -e
cd "$(dirname "$0")"
[ -d venv ] || python3 -m venv venv
# On Linux this torch brings several GB of GPU libraries. To skip them, install torch==2.7.1 from https://download.pytorch.org/whl/cpu first (not tested here).
venv/bin/pip install "numpy==2.5.5" "rocketsim==2.2.1" "torch==2.7.1" pandas pyarrow scikit-learn         # torch 2.7.1: newer ones dropped the loader Nexto's file needs
venv/bin/pip install --no-deps "rlgym==2.0.1" "rlgym-api==2.0.0" "rlgym-rocket-league==2.0.1" "rlgym-tools==2.6.5"   # --no-deps: they ask for numpy<2, which compiles an old numpy for minutes; they run fine on 2
if [ ! -d Necto ]; then                       # Nexto itself: CC BY-NC-SA 4.0, research only, not for a paid product
  git init -q Necto && git -C Necto fetch -q --depth 1 https://github.com/Rolv-Arild/Necto 2e6ed7d6ed2b352e8ff529d4a12a0c9c70c28cca && git -C Necto checkout -q FETCH_HEAD
fi
echo "Ready. Next: venv/bin/python fetch_replays.py, then see HANDOFF.md"
