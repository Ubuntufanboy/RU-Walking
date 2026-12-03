<div align="center">

# RU-Walking

**A Unitree G1 that feels the ground.**<br>
PPO walking on rough terrain with piezoelectric soles and a 3D LiDAR, plus world-model experiments, in MuJoCo and MJX.

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![MuJoCo 3.13](https://img.shields.io/badge/MuJoCo-3.13-1f6feb)
![JAX + MJX](https://img.shields.io/badge/JAX-MJX%20%2F%20Warp-A142F4)
![Brax PPO](https://img.shields.io/badge/RL-Brax%20PPO-ff6f00)

<img src="docs/media/walk.webp" width="720" alt="The G1 walking over bumpy terrain, LiDAR returns overlaid, sole taxels glowing">

<sub>Chase view: LiDAR returns are overlaid on the terrain and the sole taxels glow with piezo voltage.</sub>

</div>

---

## Results

One 32-second run of the trained PPO policy on the procedural bump field:

| | |
|---|---|
| **Distance** | **16.6 m** in 32 s over bumps from -11 to +12 cm (90% within ±6 cm) |
| **Falls** | **0** |
| **Touchdowns detected from the piezo soles alone** | **94 / 94**, no false detections, in the same 2 ms sample as the true contact |
| **Foot load rebuilt from piezo voltages** | 26.7% median error during stance |
| **LiDAR** | 13.3k returns per 10 Hz frame (of 20k rays) |
| **Height map vs true terrain** | 0.5 cm median error, 92% of cells mapped |

<p align="center"><img src="docs/media/results_ppo.webp" width="720" alt="Results card for the PPO walking run"></p>

---

## The sensors

The robot does not just read its joints. Each foot has a sole of piezoelectric taxels, and its head carries a MID-360-style 3D LiDAR.

<table>
<tr>
<td width="50%" align="center"><img src="docs/media/piezo_soles.webp" alt="Piezo sole readout mid-stride"><br><sub><b>Piezo soles.</b> 2 × 32 taxels at 500 Hz. Orange is loading, blue is unloading; the bar is foot load rebuilt from the voltages, the tick is the true load.</sub></td>
<td width="50%" align="center"><img src="docs/media/lidar.webp" alt="LiDAR point cloud coloured by height"><br><sub><b>LiDAR.</b> The last second of scans, about 139k returns, coloured by height. It becomes a 187-cell elevation map around the feet.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="docs/media/foot_closeup.webp" width="720" alt="Slow-motion close-up of one footstep with the sole taxels lighting up"><br><sub>One footstep in slow motion, felt by the piezo sole.</sub></td>
</tr>
</table>

<details>
<summary><b>How the piezo model works</b></summary>

Each taxel is a PVDF film element read by a charge amplifier. The film produces charge proportional to force, and the amplifier's feedback RC leaks it, so the output voltage is a first-order high-pass of the normal force:

```
v[k] = clip(alpha * v[k-1] + gain * (F[k] - F[k-1]), -VMAX, VMAX),   alpha = exp(-dt / tau)
```

A heel strike gives a positive spike that decays during stance, and lift-off a negative one. The reading adds ADC noise and 12-bit quantization. Taxel loads come from MuJoCo's constraint solver, projected onto the sole normal. See [`walk_sensors.py`](walk_sensors.py).

The LiDAR follows Livox MID-360 geometry: 360° azimuth, -7° to 52° elevation, 10 Hz frames, 200k points/s, with a non-repetitive low-discrepancy scan pattern that keeps filling in from frame to frame.

</details>

---

## How it works

```mermaid
flowchart LR
    subgraph Sensors
        L[3D LiDAR<br/>MID-360 style] --> H[Elevation map<br/>187 cells]
        P[Piezo soles<br/>2 x 32 taxels, 500 Hz]
        I[Proprioception<br/>gyro, gravity, joints,<br/>last action, gait phase]
    end
    H --> O((Observation<br/>300 numbers))
    P --> O
    I --> O
    C[Velocity command] --> O
    O --> PI[PPO policy]
    PI --> A[12 leg PD targets<br/>50 Hz]
    A --> S[MuJoCo G1<br/>bumpy terrain]
    S --> L & P & I
```

- **Simulator.** A free-walking Unitree G1 on procedural bumpy terrain ([`walk_model.py`](walk_model.py)). Training runs in MJX / MuJoCo Playground ([`walk_mjx_env.py`](walk_mjx_env.py)), with 10 physics substeps of 2 ms per 50 Hz control step. The piezo filter runs inside the substep scan at 500 Hz, exactly like the CPU sim.
- **Curriculum.** One large terrain field whose roughness grows with distance from the centre; random spawn points do the rest.
- **Training.** Brax PPO, 4,096 parallel envs, 300M steps on one GPU (about 35k steps/s on an L40S or A100). The critic also sees privileged state. Rewards and the gait clock are adapted from Playground's G1 joystick task.
- **Reward hacking.** Extra constraints such as the chest's angle to the ground keep the gait honest.

---

## World-model track (experimental)

Alongside the PPO walker, this repo explores learning the body's dynamics from scratch and acting through the learned model.

**1. Babble.** Random, entropy-seeking motor babbling collects data with no task at all. It was first tried on a Spot quadruped, then on the G1 on a gantry.

<table>
<tr>
<td width="50%" align="center"><img src="docs/media/babble.webp" alt="Spot quadruped motor babbling"><br><sub>Early motor babbling on Spot.</sub></td>
<td width="50%" align="center"><img src="docs/media/g1_babbling.webp" alt="G1 on a gantry babbling"><br><sub>Entropy-seeking babbling on the gantry-mounted G1.</sub></td>
</tr>
</table>

**2. Learn an IMU world model.** An ensemble model predicts the next readings of 10 limb IMUs from the current readings and the action ([`imu_worldmodel.py`](imu_worldmodel.py)).

**3. Plan through it.** MPC uses the learned model to reach target IMU poses. Purple is the model's imagined rollout, white is real physics.

<p align="center"><img src="docs/media/imu_world_model.webp" width="720" alt="Imagined (purple) and real (white) G1 reaching the same target pose"></p>

| Final IMU orientation error (16 target poses × 10 IMUs) | |
|---|---|
| **World-model MPC** (learned from babbling, sees only IMUs) | **6.2°** |
| Joint-angle command (privileged: exact target joint angles) | 6.5° |
| Gravity-compensated command (privileged: exact angles + true physics) | 0.2° |

| World model vs ground truth, open loop | |
|---|---|
| 0.4 s ahead (held-out random poses) | 7.0° |
| 2.0 s ahead (held-out random poses) | 10.3° |

<table>
<tr>
<td width="50%"><img src="docs/media/fig_reach.webp" alt="Reaching 16 target IMU configurations, compared by controller"></td>
<td width="50%"><img src="docs/media/fig_open_loop.webp" alt="Imagined vs ground-truth IMU orientation over the open-loop horizon"></td>
</tr>
</table>

**4. Walking through a world model.** This is where it gets hard. Walking is far more dynamic than reaching a pose:

- [`walk_mpc.py`](walk_mpc.py) plans steps through a learned ensemble model with online adaptation and no trained policy. It walks, then falls after about 4 seconds.
- [`walk_imagine_ppo.py`](walk_imagine_ppo.py) trains the same PPO setup entirely inside the learned model ([`walk_imagine_env.py`](walk_imagine_env.py)). Those policies still fall within a few seconds on real physics.

Both are open problems, and the reason PPO in the simulator is the walker this repo ships.

---

## Quick start

```bash
# CPU environment (torch and pycairo come from the system Python)
python3 -m venv --system-site-packages .venv-walk
.venv-walk/bin/pip install -r requirements-walk.txt

# Verification ladder, a baseline rollout, a tiny PPO run and the dashboard video
./run_walk.sh

# Full PPO run on one GPU (MJX Warp backend)
python walk_train.py --preset gpu

# Babble -> world model -> PPO in imagination, at smoke-test scale
./run_walk_mbrl.sh

# IMU world model on the gantry G1: babble, train, MPC reaching, video
./run_humanoid.sh
```

- `run_walk.sh` downloads Unitree's pretrained G1 policy into `assets/` for the baseline rollout (see [`assets/README`](assets/README) for its source and licence).
- `humanoid_explore.py` and `experiment.py` use the `bawm` active-exploration library, which is not included here.
- [`amarel/`](amarel) has the Slurm jobs and setup script used for full-scale GPU runs on a cluster.

---

## Repository map

| File | What it does |
|---|---|
| [`walk_model.py`](walk_model.py) | G1 model on procedural bumpy terrain, with the sole and LiDAR sites |
| [`walk_sensors.py`](walk_sensors.py) | Piezo taxel soles, 3D LiDAR, LiDAR elevation map |
| [`walk_mjx_env.py`](walk_mjx_env.py) | MJX training environment: observation, rewards, curriculum |
| [`walk_train.py`](walk_train.py) | Brax PPO training (`--preset smoke` or `gpu`) |
| [`walk_policy.py`](walk_policy.py) | Controllers for the CPU sim, including the Unitree baseline |
| [`walk_rollout.py`](walk_rollout.py) | Closed-loop rollout that logs every sensor |
| [`walk_checks.py`](walk_checks.py) | Verification ladder; each rung prints PASS or FAIL |
| [`walk_video.py`](walk_video.py) | Renders the 1920×1080 dashboard video |
| [`walk_babble.py`](walk_babble.py), [`walk_worldmodel.py`](walk_worldmodel.py) | Real-physics data collection and the ensemble walking world model |
| [`walk_imagine_env.py`](walk_imagine_env.py), [`walk_imagine_ppo.py`](walk_imagine_ppo.py) | PPO inside the learned world model |
| [`walk_mpc.py`](walk_mpc.py) | MPC walking through the world model |
| `humanoid_*.py`, [`imu_worldmodel.py`](imu_worldmodel.py) | Gantry G1: babbling, IMU world model, MPC reaching, demo video |
| [`worldmodel.py`](worldmodel.py), [`estimators.py`](estimators.py), [`experiment.py`](experiment.py), [`evaluate.py`](evaluate.py) | Shared world-model code and the exploration benchmark |
| [`babble.py`](babble.py), [`collect_testset.py`](collect_testset.py) | Spot babbling video and the held-out test set |
