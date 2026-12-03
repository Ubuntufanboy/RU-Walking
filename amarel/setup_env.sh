#!/bin/bash
# One-time Amarel setup (login node): uv-managed Python 3.12 venv with the pinned walking stack
# plus the CUDA 12 JAX plugin and MuJoCo Warp. Code lives in ~/dog-sim (rsync'd by amarel/sync.sh).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
VENV=$HOME/venvs/walk
[ -x $VENV/bin/python ] || uv venv --python 3.12 $VENV
uv pip install --python $VENV/bin/python -r $HOME/dog-sim/requirements-walk.txt \
    "jax[cuda12]==0.9.2" "mujoco-warp==3.13.0"
$VENV/bin/python -c "import mujoco, jax, mujoco_playground, mujoco_warp; print('mujoco', mujoco.__version__, 'jax', jax.__version__)"
