#!/bin/bash
# babble -> world-model fit -> replay-check gate -> PPO-in-imagination, as separate Python
# subprocesses in one GPU job (not chained sbatch jobs, to avoid a queue wait per stage).
# Only the babble stage needs Warp; the rest are plain JAX/Flax MLP workloads, so they get the
# full GPU rather than Warp's 40% split. Skip-if-output-exists per stage, so a re-submit after a
# partial failure resumes instead of redoing finished stages.
#SBATCH --job-name=walk-mbrl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|adalovelace
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
set -uo pipefail
cd $HOME/dog-sim
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export PYTHONUNBUFFERED=1
PY=$HOME/venvs/walk/bin/python

RUN=${RUN:-run0}
REAL_POLICY=${REAL_POLICY:-results_walk/ppo/gpu_61749857_5}
BABBLE_OUT=results_walk/babble/$RUN/data.npz
WM_OUT=results_walk/worldmodel/$RUN/model.npz
PPO_OUT=${PPO_OUT:-results_walk/imagine_ppo/$RUN}
mkdir -p "$(dirname "$BABBLE_OUT")" "$(dirname "$WM_OUT")" "$PPO_OUT"

if [ -f "$BABBLE_OUT" ]; then
  echo "=== babble: $BABBLE_OUT already exists, skipping ==="
else
  echo "=== babble ==="
  # MuJoCo Warp allocates GB-sized collision scratch every step; fixed split like walk_train.slurm.
  # walk_babble.py writes/resumes per-chunk part files, so a transient Warp OOM only loses the
  # in-flight chunk -- retry picks up from the last completed part instead of starting over.
  ok=0
  for attempt in 1 2 3; do
    echo "  babble attempt $attempt/3"
    XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 \
      $PY walk_babble.py --impl warp --n-envs "${BABBLE_ENVS:-4096}" --n-steps "${BABBLE_STEPS:-500}" \
      --chunk-steps "${BABBLE_CHUNK:-50}" --out "$BABBLE_OUT" && { ok=1; break; }
  done
  [ "$ok" = 1 ] || exit 1
fi

if [ -f "$WM_OUT" ]; then
  echo "=== world model: $WM_OUT already exists, skipping ==="
else
  echo "=== world model fit ==="
  $PY walk_worldmodel.py --data "$BABBLE_OUT" --out "$WM_OUT" \
    --K "${WM_K:-5}" --hidden "${WM_HIDDEN:-256}" --epochs "${WM_EPOCHS:-20}" \
    --ms-epochs "${WM_MS_EPOCHS:-4}" || exit 1
fi

echo "=== replay-check gate: does the model support the known-good real-physics policy? ==="
$PY walk_imagine_env.py --wm "$WM_OUT" --babble "$BABBLE_OUT" --policy "$REAL_POLICY" \
  --n-envs 512 --episode-length 200 || {
  echo "replay-check FAILED the strict 200-step bar."
  if [ "${FORCE_PPO:-0}" = "1" ]; then
    echo "FORCE_PPO=1 -- continuing anyway. Check the 48-step number printed above (PPO's actual" \
         "branch/episode horizon) before relying on this: a clear pass there is the real signal,"\
         "the 200-step bar is stricter than PPO training itself needs."
  else
    echo "Stopping before spending GPU hours on PPO. Re-submit with FORCE_PPO=1 to override if the" \
         "48-step number above looks good, or fix the world model/data first."
    exit 1
  fi
}

# First full run: review the gate's survival/tracking/disagreement numbers (and the piezo
# reconstruction ratio printed by the fit step above) before committing to a full PPO run.
# Re-submit with STOP_AFTER_GATE unset (or =0) to continue past this point.
if [ "${STOP_AFTER_GATE:-0}" = "1" ]; then
  echo "STOP_AFTER_GATE=1 -- stopping here for review. Re-submit without it to run PPO."
  exit 0
fi

echo "=== PPO in imagination ==="
$PY walk_imagine_ppo.py --preset "${PPO_PRESET:-gpu}" --wm "$WM_OUT" --babble "$BABBLE_OUT" \
  --out "$PPO_OUT" --lambda-disagree "${LAMBDA:-0.05}" ${EPLEN:+--episode-length "$EPLEN"} \
  ${PPO_RESTORE:+--restore "$PPO_RESTORE"}
