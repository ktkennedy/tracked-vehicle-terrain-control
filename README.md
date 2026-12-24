# Trajectory Planning and Control of Tracked Vehicles on Sloped Terrain with Identified Soil Parameters

[한국어 설명](README.ko.md)

Minimum-time planning, model predictive control (MPC) and soil identification for a tracked (skid-steer) vehicle, in simulation. The question is where a learned vehicle model has to be used: in the controller, in the planner, or in both.

![The 12 % course from above. The red vehicle is pushed to the outside of the climbing turn and falls behind. The green vehicle follows its plan and finishes the lap 9 s earlier.](docs/media/learning_hill12.gif)

*The same 12 % course, replayed at 4× speed. Red is the first lap, planned and controlled with the wrong soil. The vehicle cannot follow that plan, and only the road limit of the controller keeps it on the road (47.4 s). Green is the fastest of the five laps after learning, with the plan chosen by Bayesian optimisation (38.1 s).*

**Main finding.** On gentle grades it is enough to correct the controller's model. On a 12 % grade the plan made with the wrong soil asks for more thrust than the ground can give, and the vehicle ends up more than 5 m away from it, even with a corrected controller. What happens next depends on the controller. One that only tracks the plan left the road in every run. One that also knows the road edge kept the vehicle on the road, but close to the edge and far from the plan. The vehicle followed its plan, within about 1 m, only when the planner and the controller both used the identified soil. That alone did not shorten the lap. The lap became faster, from 47 s to between 38 and 43 s, when [repeated learning](#repeating-the-learning) also searched how close to the thrust limit the plan can go.

> [!IMPORTANT]
> Every vehicle, soil, grade and noise value here is an **assumption**. The results come from simulation only and do not describe a real vehicle. This is an independent study, not the code of a published paper.

## Quick start

```
git clone https://github.com/ktkennedy/tracked-vehicle-terrain-control.git
cd tracked-vehicle-terrain-control
python -m pip install -r requirements.txt
python learn_road.py maps/tracked_hill12
```

The last command drives the 12 % course six times and learns the soil after every lap. It takes about 2 minutes and then opens a 3D replay in the browser. Adding `--bo` chooses every plan by Bayesian optimisation and takes 10 to 20 minutes. To watch a replay without installing anything, download the repository and open `index.html`.

[Install and run](#install-and-run) has every step in order, including [how to draw your own road](#3-make-your-own-road) and [what each command writes](#2-drive-an-included-road).

## Contents

[Results](#results) · [Vehicle dynamics](#vehicle-dynamics) · [Planning](#minimum-time-planning) · [Control](#tracking-mpc) · [Learning](#soil-identification-and-gp-residual) · [Bayesian optimisation](#choosing-the-plan-by-bayesian-optimisation) · [Install and run](#install-and-run) · [Limitations](#limitations) · [License](#license)

## How it works

```mermaid
flowchart LR
    P["Planner<br/>one lap, before driving"] -->|"e_y, e_ψ, v along the road"| C["MPC<br/>every 0.1 s"]
    C -->|"u_L, u_R"| V["Simulated vehicle<br/>different soil + hidden effects"]
    V -->|state| C
    V -->|driving log| I["Identification<br/>5 soil values + track wear"]
    I -->|same learned model| P
    I -->|same learned model| C
```

1. Plan a lap with the soil assumed at first (`theory`) and drive it once, slowly, on a 6 % grade.
2. Identify the soil and the left/right track mismatch from that lap. Measurement noise is added to the logged velocities.
3. Plan and drive again with the identified model.

## Results

The course is 221 m long and 9 m wide, with a climb on one U-turn and a descent on the other. A run **succeeds** if the vehicle finishes the lap and its body never crosses the road edge.

### Where should the learned model go?

The first table uses the tracking-only controller. Its road limit does not act ([tracking MPC](#tracking-mpc)), so the vehicle stays on the road only by following the plan.

<!-- table:grade -->

| Grade | Neither | Controller only | Planner only | Planner and controller |
|---:|:---:|:---:|:---:|:---:|
| 3 % | 1/1, 1.17 m | 3/3, 0.45 m | 3/3, 0.57 m | **3/3, 0.18 m** |
| 6 % | 1/1, 1.31 m | 3/3, 0.48 m | 0/3, 0.68 m | **3/3, 0.19 m** |
| 9 % | 1/1, 3.55 m | 3/3, 4.25 m | 1/3, 0.99 m | **3/3, 0.24 m** |
| 12 % | 0/1, 5.90 m | 0/3, 5.90 m | 0/3, 3.08 m | **3/3, 1.12 m** |

<!-- /table:grade -->

Each cell gives successful runs / runs and the largest deviation from the plan over those runs. The runs differ only in the measurement noise used for learning. "Neither" uses no learned model, so it is run once.

The second table repeats the comparison with the road-aware controller, which knows the road width at every predicted step. The plans and the learned models are the same as above. Each cell also gives the mean lap time.

<!-- table:grade_edge -->

| Grade | Neither | Controller only | Planner only | Planner and controller |
|---:|:---:|:---:|:---:|:---:|
| 3 % | 1/1, 36.0 s, 1.17 m | 3/3, 34.1 s, 0.45 m | 3/3, 39.9 s, 0.57 m | **3/3, 37.9 s, 0.18 m** |
| 6 % | 1/1, 37.4 s, 1.31 m | 3/3, 34.4 s, 0.48 m | 1/3, 42.5 s, 0.66 m | **3/3, 39.4 s, 0.19 m** |
| 9 % | 1/1, 43.3 s, 3.78 m | 3/3, 39.9 s, 4.25 m | 2/3, 45.9 s, 0.99 m | **3/3, 42.5 s, 0.24 m** |
| 12 % | 1/1, 47.0 s, 5.30 m | 3/3, 47.3 s, 5.19 m | 1/3, 53.4 s, 1.81 m | **3/3, 47.9 s, 1.12 m** |

<!-- /table:grade_edge -->

![Effect of the learned model](docs/figures/plan_control.png)

![Driven paths on a 12 % grade](docs/figures/tracking.png)

*Both figures show the tracking-only controller.*

- **Up to 6 %, the controller alone is enough, and it is faster.** At 6 % it laps in 34.4 s, against 39.4 s when both are corrected. This is the same with both controllers.
- **At 12 % the plan made with the wrong soil cannot be followed.** The vehicle ends up more than 5 m away from it, with or without a corrected controller. The tracking-only controller then leaves the road. The road-aware controller holds the body 0.1 to 0.2 m inside the edge and finishes the lap in about 47 s, for a plan of 33.8 s.
- **Correcting both makes the vehicle follow its plan. It does not make the lap faster.** At 12 % the largest deviation falls to 1.12 m with either controller, but the lap takes 47.9 s. Without any learning the road-aware controller finishes in 47.0 s. The corrected plan may use only 80 % of the identified thrust limit. [Repeating the learning](#repeating-the-learning) searches how far that budget can be raised.
- **Correcting only the planner is the worst choice.** The plan then uses the road width that the uncorrected controller cannot hold. It is the slowest column of the second table, and from 6 % up the body crossed the edge in 5 of 9 runs even with the road-aware controller.
- **Driving slower does not replace a correct plan.** At 9 %, lowering the speed cap to 3 m/s still leaves about 2 m of deviation, with either controller.
- **The margin is not guaranteed.** At 9 % with both corrected, thrust budgets of 70, 75, 80, 90 and 95 % succeed, but 85 % fails with both controllers. The tracking-only controller leaves the road. The road-aware controller finishes the lap, but the body crosses the edge by 0.22 m.

### Repeating the learning

`learn_road.py` starts from the wrong soil on the same road and learns again after every lap, five times. It drives with the road-aware controller. The soil is learned in the first update: the 0.1 s velocity prediction error falls from about 0.09 to 0.02 m/s, which is the level of the measurement noise, and stays there. The later laps are used to find how close to the limit the plan can go, in one of two ways.

- **Minimum time with a thrust-budget search:** solve the planning problem with the learned model. The first plan may use 80 % of the identified thrust limit. After every lap the budget is raised by 5 points, up to 95 %. When a raise does not give a faster lap, the next budget lies halfway back to the best one so far. A raised plan is first driven in a virtual lap on the learned model. If it leaves the road there, or comes within 0.05 m of the edge, it is not driven and the step is halved.
- **Bayesian optimisation (BO):** take the plan with the 80 % budget as the base, test 70 variations of it in virtual laps on the learned model, and drive the best one ([method](#choosing-the-plan-by-bayesian-optimisation)).

Both keep the fastest lap that stayed on the road. Its plan is the result of the run.

![Lap time over the learning updates](docs/figures/learning.png)

<!-- table:learning -->

| Road | Seed | Before learning | Minimum time, after 5 | Minimum time, kept | BO, after 5 | BO, kept |
|---|:---:|---:|---:|---:|---:|---:|
| 6 % course | 0 | 37.4 s | 34.1 s | **34.1 s** (4) | 36.7 s | 36.7 s (2) |
|  | 1 | 37.4 s | 34.5 s | **34.5 s** (5) | 37.5 s | 36.7 s (1) |
| 12 % course | 0 | 47.4 s | 42.5 s | 42.5 s (5) | 44.4 s | **38.1 s** (1) |
|  | 1 | 47.4 s | 44.9 s | **38.9 s** (3) | 39.8 s | 39.1 s (4) |
| Off-road loop, up to 15 % | 0 | 72.5 s | 65.6 s | **65.2 s** (3) | 66.2 s | 66.1 s (4) |
|  | 1 | 72.5 s | 65.4 s | **65.2 s** (3) | 66.2 s | 66.2 s (5) |

<!-- /table:learning -->

Each entry is **one lap**. "Kept" is the fastest lap that stayed on the road, with the number of the learning update before it in brackets. The seed changes the measurement noise and the optimiser's random numbers ([log](results/learning/log.txt), [data](results/learning/learning.json)).

- **Learning the soil made the vehicle follow its plan. By itself it changed the lap time little.** After the first update the minimum-time plan was followed within 0.15 to 0.42 m, against 1.3 to 5.3 m before learning. With the 80 % budget that lap took 39.5 and 39.2 s on the 6 % course (37.4 s before learning), 45.6 and 48.4 s on the 12 % course (47.4 s) and 70.3 and 70.2 s on the off-road loop (72.5 s).
- **Raising the thrust budget made the laps faster.** The kept laps were driven with 95 % on the 6 % course, 82.5 and 87.5 % on the 12 % course and 90 % on the off-road loop. On the 12 % course the virtual lap rejected two raised plans in each run.
- **BO was faster right after the first update**, when the budget search had only started: by 2.5 to 7.5 s in all six runs. Later updates changed its lap by less than 1 s on the 6 % course and the off-road loop. On the 12 % course they moved it by several seconds in both directions, from 38.1 to 44.4 s with seed 0 and from 44.1 to 39.8 s with seed 1.
- **Neither method was better on every road.** The kept lap of the budget search was more than 2 s faster on the 6 % course and about 1 s faster on the off-road loop. On the 12 % course BO was 4.4 s faster with seed 0 and 0.2 s slower with seed 1.
- **Lap times do not fall steadily.** The soil is identified again and the plan is solved again before every lap. On the 12 % course three consecutive laps with the same 87.5 % budget took 38.9, 39.2 and 44.9 s. This is why the fastest lap is kept. It also means that a kept lap is the best of five, so differences of a few seconds between the two methods are within this scatter.
- **All 72 laps stayed on the road, but that is not a guarantee.** One kept lap came within 0.004 m of the edge. The road limit of the controller is soft, and a plan that passes its virtual lap can still fail on the simulated vehicle, because the learned model misses the hidden effects. The best BO candidate was usually found after trial 50, so 70 trials do not prove that the search has converged.

An earlier version of this page reported BO as 7 to 15 s faster than the minimum-time plan on the two steep roads. Most of that gap came from the other side of the comparison. The minimum-time side used a rule that widened the margin and lowered the thrust budget after every edge crossing and never took this back, and the controller's road limit did not act. `python learn_road.py maps/tracked_hill12 --old-rule` runs that version.

### Rerun with the comparison set of the paper

The two comparisons and two ablations of Nam et al. ([arXiv:2601.21027](https://arxiv.org/abs/2601.21027)) were run on the 12 % course with one controller (the road-aware one). The model was learned in two ways. **GP residual** keeps the first soil guess and learns the remaining acceleration $d(v_x, v_y, r, u_L, u_R)$ with a GP, as that paper does (`--learn gp`). **Soil identification** is the default of this repository.

| Method | Soil id.: after 5 | Soil id.: kept lap | GP residual: after 5 | GP residual: kept lap |
|---|---:|---:|---:|---:|
| Learned model in the controller only (`--fixed-plan`) | 47.8 / 47.7 | 47.4 / 47.3 | left road / 54.9 | 43.5 / 47.4 |
| In planner and controller, budget fixed at 80 % (`--no-tune`) | 46.4 / 49.8 | 45.6 / 47.4 | no plan / left road | 47.4 / 47.4 |
| BO, spline (`--bo --basis spline`) | 38.5 / 40.4 | 38.5 / 38.1 | 51.4 / 48.7* | 47.4 / 45.9 |
| BO, non-iterative (`--bo --non-iterative 5`) | 43.1 / 39.9 | 43.1 / 39.9 | 46.3 / 47.7 | 46.3 / 47.7 |
| BO, wavelet, iterative (`--bo`) | 44.4 / 39.8 | 38.1 / 39.1 | 43.4 / 50.5 | 43.4 / 46.9 |

Lap times in seconds for noise seeds 0 / 1. The lap before learning takes 47.4 s. The kept lap is the fastest lap that stayed on the road, or 47.4 if no lap beat the one before learning. * marks a lap where the body crossed the road edge ([data](results/ablation/ablation.json), [log](results/ablation/log.txt)).

![Last lap of each method, soil identification](docs/figures/ablation_paths_soil.png)

![Last lap of each method, GP residual](docs/figures/ablation_paths_gp.png)

![Lap time against learning updates](docs/figures/ablation_laps.png)

- **With identified soil, BO cut the lap from 47 s to 38 to 40 s.** The lap time predicted by the virtual lap was within 1.7 s of the driven one on all 22 laps.
- **With the GP residual no method got reliably faster.** 16 of the 22 candidates chosen by BO did not finish even their virtual lap, and for the 6 that did, prediction and reality differed by up to 12.6 s. The GP corrects accelerations but not the maximum thrust that sets the planner's thrust budget (47.2 kN assumed, 34.7 kN in the plant), and away from visited states it falls back to the first model. This is an interpretation of the cause; it was not tested in isolation.
- **The advantage of wavelets over splines was not reproduced.** Number of variables (10), search range and number of virtual laps are the same.
- **The benefit of iterating was not clear.** The six soil values can be identified from five laps on arbitrary trajectories.
- One road, two seeds, one lap each. Lap times vary by about 2 s under the same conditions, so smaller differences do not rank the methods.

In the GP residual runs BO keeps the first plan as its base, as in that paper. The planner did not converge with the GP inside it, so the planner-and-controller comparison evaluates the GP before the optimisation and adds it as a constant at each node, as Su et al. (2023) do. To recompute: `python -m vsim.experiments.ablation` (about 1 hour on 4 cores) and `python -m vsim.experiments.figures --only ablation`.

### Methods from three other papers

The main comparisons of Zhang et al. 2024 (coupled shear model and MPC by prediction model), Dallas et al. 2021 (online soil estimation by UKF for planning and control, 27 paired runs) and Trivedi et al. 2024 (GP residual with variance-tightened MPPI) were repeated on this vehicle. What was kept, what was changed and what did not reproduce is in [docs/papers.md](docs/papers.md).

### Does a Gaussian process help on top of identification?

Not in this study. In this test the track wear is deliberately left out of the identified model at a 6 % grade, so that the GP has something to learn.

<!-- table:gp -->

| GP used in | Success | Lap time | Largest deviation |
|---|:---:|---:|---:|
| nowhere | 3/3 | 36.9 s | 0.36 m |
| controller | 3/3 | 36.8 s | 0.35 m |
| planner | 3/3 | 40.1 s | 0.59 m |
| both | 2/3 | see below | 2.21 m |

<!-- /table:gp -->

The table uses the tracking-only controller. One run with the GP in both places left the road, so its mean lap time is not given. With the road-aware controller the same run finishes the lap in 48.5 s, but it strays 2.74 m from its plan and crosses the edge by 0.04 m. The other eleven runs do not change.

### Time against energy

Adding $\lambda E$ to the planning cost trades lap time for energy lost to the ground. $\lambda = 3$ s/MJ costs at most 0.1 s per lap and saves 2 to 5 % of the loss. At 12 %, runs start to fail from $\lambda = 30$ with the tracking-only controller, which the figure shows, and from $\lambda = 100$ with the road-aware one. At 6 and 9 % the two controllers give the same result.

![Lap time and energy loss](docs/figures/energy.png)

## Vehicle dynamics

The inputs are the two track speeds $u_L, u_R$. There is no steering angle. The state is $x = [s, e_y, e_\psi, v_x, v_y, r]$: distance along the road, lateral offset, heading error, forward and lateral speed, and yaw rate (left positive).

**Without slip**, the mean of the track speeds drives and their difference turns:

```math
v = \frac{u_R + u_L}{2}, \qquad r = \frac{u_R - u_L}{B}
```

**With slip**, the ground speed under each track differs from the track speed. The slip ratio uses a small $v_\epsilon$ to stay finite near standstill:

```math
v_{L,R} = v_x \mp \tfrac{B}{2} r, \qquad i_j = \frac{u_j - v_j}{\sqrt{u_j^2 + v_\epsilon^2}}
```

**Thrust** is the Mohr–Coulomb limit times the share that is mobilised. The share is the Janosi–Hanamoto shear relation integrated along the contact length $L$ under uniform pressure:

```math
F_j = (A c + W_j \tan\varphi)\ \mathrm{sgn}(i_j)\left[1 - \frac{1 - e^{-|i_j| L / K}}{|i_j| L / K}\right]
```

**Turning resistance** comes from dragging the tracks sideways. It is summed over $n$ segments at positions $x_k$ along the track, on slope angle $\theta$:

```math
F_y = -\sum_k \mu_t \frac{W\cos\theta}{n} \tanh\frac{v_y + r x_k}{v_{lat}}, \qquad M_r = \sum_k x_k F_{y,k}
```

**Equations of motion**, with rolling resistance $R_j = f_r W_j \tanh(v_j / v_{lat})$:

```math
\begin{aligned}
m(\dot v_x - v_y r) &= F_L + F_R - R_L - R_R - m g \sin\theta \cos e_\psi \\
m(\dot v_y + v_x r) &= F_y + m g \sin\theta \sin e_\psi \\
I_z \dot r &= \tfrac{B}{2}(F_R - F_L) - \tfrac{B}{2}(R_R - R_L) + M_r
\end{aligned}
```

**Road coordinates**, with road curvature $\kappa(s)$:

```math
\dot s = \frac{v_x \cos e_\psi - v_y \sin e_\psi}{1 - e_y \kappa}, \qquad \dot e_y = v_x \sin e_\psi + v_y \cos e_\psi, \qquad \dot e_\psi = r - \kappa \dot s
```

![Thrust and turning](docs/figures/model.png)

Softer soil needs a larger speed difference for the same turn. At 4 m/s on a 16 m radius it is 0.65 m/s without slip, 0.72 m/s on the assumed soil and 1.10 m/s on the plant soil.

<details>
<summary>Parameters (all assumed)</summary>

| Vehicle | | Value |
|---|---|---:|
| $m$ | mass | 15 000 kg |
| $I_z$ | yaw inertia | 57 800 kg m² |
| $B$ | track spacing | 2.6 m |
| $L$, $b$ | contact length and width, $A = Lb$ | 3.4 m, 0.5 m |
| | body length and width | 6.0 m, 3.2 m |
| $u_{max}$, $\dot u_{max}$ | track speed and rate limits | 8 m/s, 3 m/s² |

| Soil | | `theory` (assumed first) | `real` (plant) |
|---|---|---:|---:|
| $c$ | cohesion | 12 kPa | 8 kPa |
| $\varphi$ | friction angle | 20° | 16° |
| $K$ | shear deformation modulus | 25 mm | 45 mm |
| $\mu_t$ | turning resistance coefficient | 0.45 | 0.55 |
| $f_r$ | rolling resistance coefficient | 0.04 | 0.06 |
| | thrust limit of one track, flat ground | 47.2 kN | 34.7 kN |

</details>

**The simulated vehicle is not the model.** It uses the `real` soil and adds effects that neither the planner nor the controller has equations for: lateral load transfer, extra rolling resistance in turns, speed-squared drag, and 3 % wear on the right track. Of these, only the wear is identified explicitly.

Code: [`model.py`](vsim/tracked/model.py) (forces), [`offroad.py`](vsim/tracked/offroad.py) (slope, simulated vehicle), [`params.py`](vsim/tracked/params.py) (values)

## Minimum-time planning

The planner optimises one whole lap over distance $s$ with 220 nodes. It uses the same dynamics as the controller.

```math
\min \int_0^{S} \frac{ds}{\dot s} + \lambda E + w_{\Delta} \int_0^{S} \left\lVert \frac{du}{ds} \right\rVert^2 ds
```

$E$ is the energy lost to track slip, rolling and sideways drag. $\lambda = 0$ unless stated. The constraints are:

- the vehicle dynamics, periodic over the lap
- **thrust budget:** each track uses at most $\eta = 80$ % of its limit, which leaves the rest for feedback
- body at least 0.4 m from the road edge, and speed at most 6 m/s
- track speed rate at most 60 % of the actuator limit

$e_y, e_\psi, v_x$ use trapezoidal steps. $v_y$ and $r$ settle within tens of milliseconds, so they use backward Euler to avoid oscillation. The problem is solved with CasADi and IPOPT.

Turning alone takes a large share of the thrust, so a point-mass model with a friction circle cannot say how steep a turn the vehicle can climb. This is why the full model is used in the plan.

Code: [`tracked_mintime.py`](vsim/plan/tracked_mintime.py)

## Tracking MPC

Every 0.1 s the controller predicts 12 steps (1.2 s) and applies the first input. $\Delta$ is the difference from the plan and $\delta u$ the change of input between steps:

```math
\min \sum_{k=1}^{12} 3\,\Delta e_y^2 + 20\,\Delta e_\psi^2 + 2\,\Delta v_x^2 + \sum_{k=0}^{11} 4\,\lVert \delta u_k \rVert^2 + \text{slack penalty}
```

- Input and input-rate limits are hard. The road limit is soft, so the problem stays solvable after a large error.
- The road limit comes in two forms.
  - **One width, which does not act.** The vehicle centre is bounded at 80 % of the narrowest half width, which is 3.6 m on the 9 m course. The 3.2 m wide body is already 0.5 m outside the road at 3.4 m, where the run is stopped. With this form the vehicle stays on the road only by following the plan. It is called the *tracking-only* controller below.
  - **Local width.** At every predicted step the centre is bounded by the half width of the road at that place, minus half the body width and a 0.1 m buffer. That is 2.8 m on the 9 m course. This *road-aware* controller tries to hold the body on the road even when it cannot follow the plan. The limit is soft, so the body can still cross it.
- `drive_road.py`, `learn_road.py` and the virtual laps of the optimisation use the road-aware controller. The other comparisons under [Results](#results) were run with both. Their figures and tables show the tracking-only controller unless they say otherwise, and `--edge` after an experiment command runs the road-aware one.
- The controller has no lap-time term. Speed is decided by the plan.
- Only $e_y$, $e_\psi$ and $v_x$ of the plan are tracked. The planned inputs are not used.

Code: [`mpc.py`](vsim/tracked/mpc.py)

## Soil identification and GP residual

Six values are fitted to the logged lap by minimising the 0.1 s velocity prediction error: $z = (c, \varphi, K, \mu_t, f_r)$ and the right-track mismatch.

```math
\min_z \sum_n \rho\!\left(\frac{\hat v_{n+1}(z) - v_{n+1}}{\sigma}\right) + \rho(z - z_0)
```

$\rho$ is the soft-L1 loss, $\hat v$ and $v$ are the predicted and measured $(v_x, v_y, r)$, and the second term pulls weakly towards the first guess $z_0$.

<!-- table:ident -->

|  | First guess | Identified (3 seeds) | Plant |
|---|---:|---:|---:|
| Thrust limit of one track | 47.2 kN | 35.0 to 36.2 kN | 34.7 kN |
| Turning resistance $\mu_t$ | 0.45 | 0.57 to 0.59 | 0.55 |
| Rolling resistance $f_r$ | 0.04 | 0.066 to 0.075 | 0.06 |
| Right-track wear | 0 % | 3.0 to 3.2 % | 3 % |

<!-- /table:ident -->

- $c$ and $\varphi$ cannot be separated, because the ground pressure hardly changes. Only the thrust limit $Ac + W_t\tan\varphi$ is meaningful.
- $f_r$ comes out high because it also absorbs the hidden resistances.

**GP residual (optional).** A sparse GP learns the remaining acceleration $d(v_x, v_y, r, u_L, u_R)$. Because $d$ is a continuous-time acceleration, the same function works in the MPC (time steps) and the planner (distance steps). Each output is used only if it clearly reduces the error on held-out sections.

Code: [`offroad.py`](vsim/tracked/offroad.py) (`identify`, `fit_gated_gp`), [`learn/`](vsim/learn)

## Choosing the plan by Bayesian optimisation

The minimum-time plan assumes it will be followed. Near the thrust limit the MPC cannot always follow it, even on the learned model itself. The optional `--bo` step tests plans on the learned model before the real lap. The method follows Nam et al., *Track-centric Iterative Learning* ([arXiv:2601.21027](https://arxiv.org/abs/2601.21027)). The code here is a new implementation for the tracked vehicle.

After each learning update:

1. **Shape the plan with 10 numbers.** The lateral offset $e_y(s)$ and speed $v(s)$ of the minimum-time plan are split with a db4 wavelet. Only the 5 coarsest coefficients of each may move, by up to ±1 m and ±1 m/s. The detail stays fixed.

```math
e_y(s) = e_y^{base}(s) + \sum_{k=1}^{5} \theta_k \phi_k(s), \qquad v(s) = v^{base}(s) + \sum_{k=1}^{5} \theta_{5+k}\, \phi_k(s)
```

2. **Drive each candidate virtually.** The learned model takes the place of the vehicle and the MPC drives one lap. The plant's soil values are never used here. The score is the lap time $T$ plus penalties, where $m$ is the distance from the body to the road edge and $d$ the deviation from the plan:

```math
J(\theta) = T + 0.05\, N_{m < m_0} + 5 \max(m_0 - m_{min}, 0) + \max(d_{max} - 0.5, 0)
```

   $N_{m \lt m_0}$ counts the time steps with less margin than $m_0$, which starts at 0.2 m. If the body reaches the edge in a real lap, $m_0$ grows by the shortfall to a 0.05 m goal. After laps that keep more margin it falls back by half the surplus, but not below 0.2 m. A lap that is not finished gets a large score.

3. **Choose the next candidate.** A Gaussian process predicts the score, and the next candidate minimises $\mu(\theta) - \sqrt{\beta}\,\sigma(\theta)$. $\beta$ falls from 5 to 0.1. The first 20 candidates are spread evenly and 50 more are chosen this way, 70 in total. The minimum-time plan and the previous best plan are always tried first.

The best candidate is then driven on the simulated vehicle, and its log goes into the next learning update.

| | Nam et al. | This repository |
|---|---|---|
| Vehicle | 1/10-scale race car | tracked vehicle on slopes (assumed values) |
| What is learned | GP residual dynamics | soil values and track wear, GP optional |
| Base plan | trajectory from the nominal model, kept for all iterations | minimum-time plan, solved again with the learned model at every update |
| Search range | set by the track and the vehicle limits | ±1 m and ±1 m/s around the base plan |
| Score | lap time | lap time plus margin and deviation penalties |
| Validation | simulation and hardware | simulation only |

The virtual laps use a faster MPC that solves two quadratic programs per step instead of a full nonlinear program. The real lap uses the original MPC. Both know the local road width. One update took 1.6 to 3 minutes on one CPU core.

Code: [`bo_road.py`](bo_road.py) (score, virtual vehicle), [`bo_traj.py`](vsim/plan/bo_traj.py) (wavelets, optimiser), [`qp.py`](vsim/tracked/qp.py) (fast MPC)

## Install and run

The commands are the same in the Windows Command Prompt, PowerShell, macOS and Linux. Type them one line at a time in the repository folder, the one that contains `drive_road.py`. The scripts print in Korean. A [short glossary](#reading-the-console-output) is below.

### 1. Install (once)

```
git clone https://github.com/ktkennedy/tracked-vehicle-terrain-control.git
cd tracked-vehicle-terrain-control
python -m pip install -r requirements.txt
python -m pytest -q
```

- Tested with Python 3.13. The test takes about a minute and should end with `17 passed`.
- **Without Git:** on the GitHub page press **Code**, then **Download ZIP**. Extract it and open a console in the extracted folder. On Windows, type `cmd` in the address bar of the folder window and press Enter.
- **If Windows does not find `python`:** use `py` in its place, as in `py -m pip install -r requirements.txt` and `py drive_road.py maps/tracked_hill12`.

### 2. Drive an included road

```
python drive_road.py maps/tracked_hill12
python drive_road.py maps/tracked_hill12 --model theory
python learn_road.py maps/tracked_hill12
python learn_road.py maps/tracked_hill12 --bo
```

| Step | Command | What it does | Time, about | Files written to `runs/` |
|:---:|---|---|---|---|
| 1 | `python drive_road.py maps/tracked_hill12` | One lap. The planner and the controller know the soil. The lap takes about 43 s. | 20 s | `road_tracked_hill12_real.html`, `.json` |
| 2 | `python drive_road.py maps/tracked_hill12 --model theory` | One lap with the wrong soil. On this road the vehicle ends up more than 5 m away from its plan. The road limit of the controller keeps it on the road, and the lap takes about 47 s. | 20 s | `road_tracked_hill12_theory.html`, `.json` |
| 3 | `python learn_road.py maps/tracked_hill12` | Starts with the wrong soil. After every lap it identifies the soil and plans again, 5 times. It keeps the fastest lap that stayed on the road. | 2 min | `learn_tracked_hill12.html`, `.json` |
| 4 | `python learn_road.py maps/tracked_hill12 --bo` | The same, with every plan chosen by Bayesian optimisation. **Nothing is optimised without `--bo`.** | 10 to 20 min | `learn_tracked_hill12_bo.html`, `.json`, `.png` |

Each command prints one line per lap and opens its `.html` in the browser when it ends. The steps do not depend on each other. The included maps are `tracked_hill6`, `tracked_hill12`, `offroad_loop` and `tracked_course` (flat).

### 3. Make your own road

![Road maker](docs/media/road_maker.jpg)

1. **Open the road maker.** Double-click `viewer/road_view.html`. It works offline.
2. **Shape the road.** Drag the points in the top view (위에서 본 길) to bend it, and the points in the height graph (높이) to make hills. The list "이 도로를 달릴 수 있나" (can this road be driven?) warns when a climb needs more thrust than the soil gives.
3. **Save it.** In the box "저장하고 시뮬레이터에서 달리기" (save and drive) type a **map name** and press **맵 파일 받기** (download map file). The browser saves `<map name>.zip` to the Downloads folder.
4. **Run the commands shown in that box.** They already contain your map name, and each has a copy (복사) button.

<img src="docs/media/save_box.png" width="360" alt="The save box with the map name, the download button and the three commands">

With the map name `my_road` the commands are:

```
python drive_road.py ~/Downloads/my_road.zip
python learn_road.py maps/my_road
python learn_road.py maps/my_road --bo
```

| Step | Command | What it does | Files written |
|:---:|---|---|---|
| 1 | `python drive_road.py ~/Downloads/my_road.zip` | Unpacks the zip into `maps/my_road/` and drives one lap. **Do not extract the zip yourself.** | `maps/my_road/`, `runs/road_my_road_real.html`, `.json` |
| 2 | `python learn_road.py maps/my_road` | Learns 5 times, as above. | `runs/learn_my_road.html`, `.json` |
| 3 | `python learn_road.py maps/my_road --bo` | Learns 5 times with Bayesian optimisation. | `runs/learn_my_road_bo.html`, `.json`, `.png` |

`~/Downloads/` works as written in the Command Prompt and in PowerShell, because the script expands `~` itself. `my_road` stands for your map name everywhere.

### 4. Look at the results

![Follow camera on the 12 % climb](docs/media/chase_hill12.gif)

- **Opening.** The result page opens by itself. To see it again, double-click the `.html` in `runs/`. Add `--no-open` to a command to keep the browser closed.
- **Cameras.** 둘러보기 (orbit), 뒤따라가기 (follow), 조종석 (cockpit), 바로 위 (top). 달리기 starts and stops the replay. If the 3D view stays empty, press 간단 3D (simple 3D).
- **Lines.** Blue is what the controller predicts for the next 1.2 s, and the box is where it expects the vehicle then. White is the plan. Orange is the prediction of the red vehicle.
- **Learning results.** The red vehicle is the lap before learning. The green one is the fastest lap that stayed on the road, which is the plan `learn_road.py` keeps. The panel 학습 결과 (learning result) lists every lap, marks that lap with ★, and shows the identified soil values. With `--bo` it also shows how the score fell over the 70 virtual laps, and the same chart is saved as the `.png`.
- **Ready-made replays.** Open `index.html` in the top folder. It links to the replays stored in the repository and to the road maker.

### Where it usually goes wrong

| What you see | Why, and what to do |
|---|---|
| `맵을 찾지 못했다` (map not found) | The name in the command is not the map name typed in the road maker. The message lists the maps that exist. Copy the command from the save box instead of typing it. |
| `zip 파일이 없다` (no zip file) | The browser saved the file in another folder. Type `python drive_road.py ` and drag the zip from the file manager into the console. That pastes its path. |
| The old road is driven after an edit | Saving again under the same name makes `my_road (1).zip`. Run step 1 with the zip again before `learn_road.py`. It picks the newest of these files by itself and says so. |
| The map was saved as `my_tracked_hill12` | The names of the included maps are protected, in the road maker and in `drive_road.py`, so that they are not overwritten. If one was overwritten earlier, `git checkout -- maps` restores it. |
| The result shows no optimisation | `--bo` was missing. The plain result is `learn_<map>.html` and the optimised one is `learn_<map>_bo.html`. |
| `계획을 찾지 못했다` (no plan found) | The vehicle cannot drive this road. The usual cause is a steep climb inside a tight turn. Lower the hill or widen the turn until the warning in the road maker is gone. |
| `can't open file 'drive_road.py'` | The console is in another folder. Go to the repository folder with `cd` first. |

### Options

| Option | Script | Meaning | Default |
|---|---|---|---|
| `--model real` or `theory` | `drive_road.py` | soil that the planner and the controller believe. The simulated vehicle always runs on `real`. | `real` |
| `--laps N` | `learn_road.py` | number of laps. The first one is before learning. | 6 |
| `--bo` or `--bo N` | `learn_road.py` | choose every plan by Bayesian optimisation with N virtual laps | off, N = 70 |
| `--gp` | `learn_road.py` | also learn a GP residual | off |
| `--seed N` | `learn_road.py` | random numbers of the measurement noise and the optimiser | 0 |
| `--vmax V` | both | speed limit of the plan in m/s | 6 |
| `--eta E` | both | share of the thrust limit that the plan may use. Without `--bo`, `learn_road.py` starts from this value and raises it lap by lap. | 0.8 |
| `--no-tune` | `learn_road.py` | keep the thrust budget at `--eta` | off |
| `--no-screen` | `learn_road.py` | drive a plan with a raised budget without testing it in a virtual lap first | off |
| `--old-rule` | `learn_road.py` | the method used before, for comparison: tracking-only controller, a wider margin after every edge crossing, and the last lap as the result | off |
| `--no-open` | both | do not open the browser at the end | |

`python learn_road.py -h` lists the remaining settings of the thrust-budget search (step, ceiling, margin goal), in Korean.

### Reading the console output

`python learn_road.py maps/tracked_hill12` prints this (shortened):

```
tracked_hill12: 길이 220.5 m, 최대 경사 12.0 %, 최소 폭 9.0 m, 최소 반지름 14.0 m
BO 없이 학습한다. BO 로 계획을 고르려면 끝에 --bo 를 붙인다: python learn_road.py maps/tracked_hill12 --bo
[학습 전] 계획 33.8 s -> 완주 47.4 s, 계획에서 최대 5.30 m 벗어남, 가장자리 여유 최소 0.10 m
    자료 475줄로 추정: 최대 추진력 33.5 kN, 마모 3.2 %, 0.1초 뒤 속도 예측 오차 0.092 -> 0.022 m/s
[학습 1번 후] 계획 47.4 s -> 완주 45.6 s, 계획에서 최대 0.42 m 벗어남, 가장자리 여유 최소 0.10 m
    다음 계획: 추진력 85.0 %까지 (지금까지 가장 좋았던 것은 80.0 %, 45.6 s)
    자료 931줄로 추정: 최대 추진력 33.9 kN, 마모 3.1 %, 0.1초 뒤 속도 예측 오차 0.023 -> 0.023 m/s
    예측 오차가 더 줄지 않는다: 모델은 다 배웠고, 남은 바퀴는 계획과 여유를 고르는 데 쓰인다
    추진력 85.0 % 계획은 가상 주행에서 가장자리 여유가 -0.01 m 였다: 달리지 않고 82.5 % 로 다시 계획한다
[학습 2번 후] 계획 45.4 s -> 완주 43.8 s, 계획에서 최대 1.03 m 벗어남, 가장자리 여유 최소 0.26 m
    ...
[학습 5번 후] 계획 45.7 s -> 완주 42.5 s, 계획에서 최대 2.34 m 벗어남, 가장자리 여유 최소 0.18 m
    가장 좋았던 바퀴: 학습 5번 후, 42.5 s (도로 안에서 완주한 바퀴 가운데 가장 빠름)
```

With `--bo` every learning update looks like this instead:

```
[학습 1번 후] 가상 주행 70번으로 계획을 고르는 중 ...
    점수 46.34 (최소 시간 계획) -> 39.99 (69번째 후보), 111 초 걸림
[학습 1번 후] 계획 38.2 s -> 완주 38.1 s, 계획에서 최대 0.60 m 벗어남, 가장자리 여유 최소 0.14 m
```

| Korean | Meaning |
|---|---|
| BO 없이 학습한다. BO 로 계획을 고르려면 끝에 --bo 를 붙인다 | learning without BO. Add `--bo` at the end to choose the plans by BO. |
| 학습 전, 학습 1번 후 | before learning, after 1 learning update |
| 계획 33.8 s | lap time of the plan |
| 완주 47.4 s | lap completed in this time |
| 도로를 벗어나 중단 | left the road, and the lap was stopped |
| 계획에서 최대 5.30 m 벗어남 | largest deviation from the plan |
| 가장자리 여유 최소 0.10 m | smallest distance between the body and the road edge. Negative means over the edge. |
| 자료 475줄로 추정 | identified from 475 logged steps |
| 최대 추진력, 마모 | identified thrust limit of one track, right-track wear |
| 다음 계획: 추진력 85.0 %까지 | the next plan may use 85 % of the thrust limit |
| 예측 오차가 더 줄지 않는다 | the prediction error no longer falls, so the soil is learned |
| 추진력 85.0 % 계획은 가상 주행에서 가장자리 여유가 -0.01 m 였다: 달리지 않고 82.5 % 로 다시 계획한다 | the 85 % plan crossed the edge in its virtual lap. It is not driven, and a plan with 82.5 % is made instead. |
| 가장 좋았던 바퀴: 학습 5번 후, 42.5 s | the fastest lap that stayed on the road. Its plan is the result. |
| 가상 주행 70번으로 계획을 고르는 중 | choosing the plan with 70 virtual laps |
| 점수 46.34 (최소 시간 계획) -> 39.99 (69번째 후보) | score of the minimum-time plan, and the best score with the candidate that reached it |

### Recompute the results

| Command | Recomputes | Time on 4 cores | Writes |
|---|---|---|---|
| `python -m vsim.experiments.tracked_plan_control --part grade --part speed --part gp --part ident` | [where the learned model goes](#where-should-the-learned-model-go), the [GP table](#does-a-gaussian-process-help-on-top-of-identification) and the [identified values](#soil-identification-and-gp-residual) | 6 min | `results/plan_control/*.json` |
| `python -m vsim.experiments.tracked_energy` | [time against energy](#time-against-energy) | 5 min | `results/energy/energy.json` |
| `python -m vsim.experiments.tracked_plan_control --part grade --part speed --part gp --edge` | the same comparisons with the road-aware controller, among them the second table of [where the learned model goes](#where-should-the-learned-model-go) | 7 min | `results/plan_control/*_edge.json` |
| `python -m vsim.experiments.tracked_energy --edge` | time against energy with the road-aware controller | 5 min | `results/energy/energy_edge.json` |
| `python -m vsim.experiments.learning` | [repeated learning](#repeating-the-learning), 12 runs of `learn_road.py` | 40 min | `results/learning/learning.json`, `log.txt` |

### Update this page after the results change

The tables, figures and animations on this page are generated from `results/` and `runs/`. After recomputing, run these three commands.

| Step | Command | Updates |
|:---:|---|---|
| 1 | `python -m vsim.experiments.figures` | the figures in `docs/figures/` |
| 2 | `python -m vsim.experiments.tables` | the result tables in `README.md` and `README.ko.md`. It also prints the numbers that the sentences quote, so that the text can be checked against them. |
| 3 | `python viewer/build.py --media` | `viewer/road_view.html`, the replays in `viewer/demo/`, and the animations and screenshots in `docs/media/` |

- The tables sit between `<!-- table:... -->` marks. Do not edit them by hand. `python -m vsim.experiments.tables --check` tells whether they still match `results/`, and the test suite runs it.
- Step 3 uses the laps that `vsim.experiments.learning` left in `runs/learning/`. The animations need Node.js with Playwright, and ffmpeg. Which lap, camera and size are recorded is set at the top of [`viewer/build.py`](viewer/build.py).

### Files

```
drive_road.py       one lap on a map, with a 3D replay
learn_road.py       repeated learning on a map (--bo for Bayesian optimisation)
bo_road.py          score and virtual vehicle of the optimisation
vsim/tracked/       vehicle model, soil values, MPC (IPOPT and fast QP), simulated vehicle, identification
vsim/plan/          minimum-time planner, wavelet plans and Bayesian optimiser
vsim/learn/         full and sparse Gaussian processes
vsim/track/         road geometry and map files
vsim/experiments/   the comparisons, the figures and the tables of this page
maps/               the included roads, one folder each. Your own roads are added here.
results/            raw results behind the tables and figures
viewer/             3D viewer and road maker (road_view.html), its sources, and the build and recording scripts
docs/               figures and animations of this page
index.html          start page for the ready-made 3D replays
```

Code comments are in Korean.

## Limitations

- Simulation only. No parameter has been measured and nothing has been tested on a vehicle.
- The simulated vehicle and the model share the same force equations, apart from the hidden effects. Identification is therefore easier than it would be on real ground.
- The state is measured directly, with no estimator. Noise is added only to the learning data, not to the controller's feedback.
- The road and its grade are known in advance, and the soil is the same everywhere.
- The road limit of the road-aware controller is soft and does not guarantee that the vehicle stays on the road. All 72 laps of the repeated learning stayed on the road. In the other comparisons the body still crossed the edge in 12 of 124 runs with this controller. Eleven of them finished the lap, crossing by up to 0.47 m, and one left the road. The tracking-only controller has no working road limit ([tracking MPC](#tracking-mpc)).
- Sinkage, bulldozing, bumps and side slope (bank) are not modelled. Longitudinal and lateral ground forces are computed separately, although real soil shares one shear limit between them.
- Each condition has at most three runs, and two in the repeated-learning comparison, and single numbers can change between computing environments. In an earlier run elsewhere, the 12 % result with both corrected was still 3/3 but with 2.26 m of deviation instead of 1.12 m.

## References

- Y. Nam, J. Kim, K. Kang and C. Kwon, "Track-centric Iterative Learning for Global Trajectory Optimization in Autonomous Racing," [arXiv:2601.21027](https://arxiv.org/abs/2601.21027), 2026. Source of the Bayesian optimisation method.
- S. Su, C. Hao, C. Weaver, C. Tang, W. Zhan and M. Tomizuka, "Double-iterative Gaussian process regression for modeling error compensation in autonomous racing," *IFAC-PapersOnLine*, 56(2), 2023.
- J. Y. Wong, *Theory of Ground Vehicles*, Wiley.
- Z. Janosi and B. Hanamoto, "The analytical determination of drawbar pull as a function of slip for tracked vehicles in deformable soils," 1961.
- J. L. Martínez et al., "Approximating kinematics for tracked mobile robots," *Int. J. Robotics Research*, 2005.
- J. A. E. Andersson et al., "CasADi: a software framework for nonlinear optimization and optimal control," *Math. Prog. Computation*, 2019.
- A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming," *Math. Programming*, 2006.
- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006.

## License

[MIT](LICENSE). The viewer includes [three.js](https://github.com/mrdoob/three.js), also under the MIT license ([`viewer/THREE_LICENSE`](viewer/THREE_LICENSE)).
