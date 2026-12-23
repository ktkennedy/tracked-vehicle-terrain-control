# Trajectory Planning and Control of Tracked Vehicles on Sloped Terrain with Identified Soil Parameters

[한국어 설명](README.ko.md)

Minimum-time planning, model predictive control (MPC) and soil identification for a tracked (skid-steer) vehicle, in simulation. The question is where a learned vehicle model has to be used: in the controller, in the planner, or in both.

![Driven paths on a 12 % grade](docs/figures/tracking.png)

**Main finding.** On gentle grades it is enough to correct the controller's model. On a 12 % grade the plan made with the wrong soil asks for more thrust than the ground can give. The vehicle then left the road in every run, even with a corrected controller. It completed all three runs only when the planner and the controller both used the identified soil. Near the thrust limit even this can fail, as [repeated learning](#repeating-the-learning) on steep roads shows.

> [!IMPORTANT]
> Every vehicle, soil, grade and noise value here is an **assumption**. The results come from simulation only and do not describe a real vehicle. This is an independent study, not the code of a published paper.

## Contents

[Results](#results) · [Vehicle dynamics](#vehicle-dynamics) · [Planning](#minimum-time-planning) · [Control](#tracking-mpc) · [Learning](#soil-identification-and-gp-residual) · [Bayesian optimisation](#choosing-the-plan-by-bayesian-optimisation) · [Install and run](#install-and-run) · [Limitations](#limitations)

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

| Grade | Neither | Controller only | Planner only | Planner and controller |
|---:|:---:|:---:|:---:|:---:|
| 3 % | 1/1, 1.17 m | 3/3, 0.45 m | 3/3, 0.57 m | **3/3, 0.18 m** |
| 6 % | 1/1, 1.31 m | 3/3, 0.48 m | 0/3, 0.68 m | **3/3, 0.19 m** |
| 9 % | 1/1, 3.55 m | 3/3, 4.25 m | 1/3, 0.99 m | **3/3, 0.24 m** |
| 12 % | 0/1, 5.90 m | 0/3, 5.90 m | 0/3, 3.08 m | **3/3, 1.12 m** |

Each cell gives successful runs / runs and the largest deviation from the plan over those runs. The runs differ only in the measurement noise used for learning. "Neither" uses no learned model, so it is run once.

![Effect of the learned model](docs/figures/plan_control.png)

- **Up to 6 %, the controller alone is enough, and it is faster.** At 6 % it laps in 34.4 s, against 39.4 s when both are corrected.
- **Correcting only the planner can hurt.** The plan then uses the road width that the uncorrected controller cannot hold.
- **Driving slower does not replace a correct plan.** At 9 %, lowering the speed cap to 3 m/s still leaves about 2 m of deviation.
- **The margin is not guaranteed.** At 9 % with both corrected, thrust budgets of 70, 75, 80, 90 and 95 % succeed, but 85 % leaves the road.

### Repeating the learning

`learn_road.py` starts from the wrong soil on the same road and learns again after every lap, five times. It has two ways to make the next plan:

- **Minimum time:** solve the planning problem with the learned model. If the vehicle still crosses the road edge, the next plan gets 0.4 m more side margin and 5 points less thrust budget.
- **Bayesian optimisation (BO):** test 70 variations of that plan in virtual laps on the learned model and drive the best one ([method](#choosing-the-plan-by-bayesian-optimisation)).

![Lap time over the learning updates](docs/figures/learning.png)

| Road | Seed | Before learning | Minimum time, after 5 | BO, after 5 |
|---|:---:|---:|---:|---:|
| 6 % course | 0 | 37.4 s | 38.7 s | **37.4 s** |
| | 1 | 37.4 s | 39.0 s | **37.3 s** |
| 12 % course | 0 | left the road | 56.9 s | **42.0 s** |
| | 1 | left the road | 48.4 s | **41.7 s** |
| Off-road loop, up to 15 % | 0 | 71.7 s | 79.2 s | **66.6 s** |
| | 1 | 71.7 s | 78.6 s | **66.7 s** |

Each entry is **one lap**. The seed changes the measurement noise and the optimiser's random numbers ([log](results/learning/log.txt), [data](results/learning/learning.json)).

- **The identified model alone was not always enough.** After the first update the minimum-time plan left the road in 3 of the 4 steep runs. It then completed every lap, but only with the wider margin.
- **BO was faster on every road after five updates.** It finds plans that the controller can follow on the learned model, instead of adding a fixed margin everywhere.
- **The time difference is not all due to BO.** The minimum-time side is slow partly because of the simple rule that widens its margin. On the 12 % course with seed 1 the rule was never used, and the difference was 6.7 s instead of 14.9 s. BO also does not keep the 80 % thrust budget, so it may use more of the available thrust.
- **BO is not a safety guarantee.** On the 12 % course at the third update, one run crossed the edge by 0.12 m and the other left the road. The learned model still misses the hidden effects, so a plan that works virtually can fail on the plant. On the 12 % course its laps also ran up to 2.9 m away from the plan.
- **Results depend on the random seed.** Completed BO laps on the 12 % course vary between 40.4 and 46.3 s. The best candidate was usually found after trial 50, so 70 trials do not prove that the search has converged.

The 3/3 at 12 % in the first table is therefore not a guarantee either. It used data from a slower lap on a 6 % grade, and small changes in the estimate matter near the thrust limit.

### Does a Gaussian process help on top of identification?

Not in this study. In this test the track wear is deliberately left out of the identified model at a 6 % grade, so that the GP has something to learn.

| GP used in | Success | Lap time | Largest deviation |
|---|:---:|---:|---:|
| nowhere | 3/3 | 36.9 s | 0.36 m |
| controller | 3/3 | 36.8 s | 0.35 m |
| planner | 3/3 | 40.1 s | 0.59 m |
| both | 2/3 | see below | 2.21 m |

One run with the GP in both places left the road, so its mean lap time is not given.

### Time against energy

Adding $\lambda E$ to the planning cost trades lap time for energy lost to the ground. $\lambda = 3$ s/MJ costs at most 0.1 s per lap and saves 2 to 5 % of the loss. At 12 %, runs start to fail from $\lambda = 30$.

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

- Input and input-rate limits are hard. The road width is soft, so the problem stays solvable after a large error.
- The controller has no lap-time term. Speed is decided by the plan.
- Only $e_y$, $e_\psi$ and $v_x$ of the plan are tracked. The planned inputs are not used.

Code: [`mpc.py`](vsim/tracked/mpc.py)

## Soil identification and GP residual

Six values are fitted to the logged lap by minimising the 0.1 s velocity prediction error: $z = (c, \varphi, K, \mu_t, f_r)$ and the right-track mismatch.

```math
\min_z \sum_n \rho\!\left(\frac{\hat v_{n+1}(z) - v_{n+1}}{\sigma}\right) + \rho(z - z_0)
```

$\rho$ is the soft-L1 loss, $\hat v$ and $v$ are the predicted and measured $(v_x, v_y, r)$, and the second term pulls weakly towards the first guess $z_0$.

| | First guess | Identified (3 seeds) | Plant |
|---|---:|---:|---:|
| Thrust limit of one track | 47.2 kN | 35.0 to 36.2 kN | 34.7 kN |
| Turning resistance $\mu_t$ | 0.45 | 0.57 to 0.59 | 0.55 |
| Rolling resistance $f_r$ | 0.04 | 0.066 to 0.075 | 0.06 |
| Right-track wear | 0 % | 3.0 to 3.2 % | 3 % |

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

   $N_{m \lt m_0}$ counts the time steps with less margin than $m_0 = 0.2$ m. After a real lap that crosses the edge, $m_0$ grows by 0.2 m. A lap that is not finished gets a large score.

3. **Choose the next candidate.** A Gaussian process predicts the score, and the next candidate minimises $\mu(\theta) - \sqrt{\beta}\,\sigma(\theta)$. $\beta$ falls from 5 to 0.1. The first 20 candidates are spread evenly and 50 more are chosen this way, 70 in total. The minimum-time plan and the previous best plan are always tried first.

The best candidate is then driven on the simulated vehicle, and its log goes into the next learning update.

| | Nam et al. | This repository |
|---|---|---|
| Vehicle | 1/10-scale race car | tracked vehicle on slopes (assumed values) |
| What is learned | GP residual dynamics | soil values and track wear, GP optional |
| Score | lap time | lap time plus margin and deviation penalties |
| Validation | simulation and hardware | simulation only |

The virtual laps use a faster MPC that solves two quadratic programs per step instead of a full nonlinear program. The real lap uses the original MPC. One update takes about 2 to 5 minutes on one CPU core.

Code: [`bo_road.py`](bo_road.py) (score, virtual vehicle), [`bo_traj.py`](vsim/plan/bo_traj.py) (wavelets, optimiser), [`qp.py`](vsim/tracked/qp.py) (fast MPC)

## Install and run

```bash
pip install -r requirements.txt
python -m pytest -q                                   # checks the equations and one closed-loop lap
```

Run everything from the repository folder.

| Command | What it does |
|---|---|
| `python drive_road.py maps/tracked_hill12` | drive one lap with the correct soil and open it in 3D |
| `python drive_road.py maps/tracked_hill12 --model theory` | the same with the wrong soil |
| `python learn_road.py maps/tracked_hill12` | drive, identify, re-plan and drive again, 5 updates |
| `python learn_road.py maps/tracked_hill12 --bo` | the same, with each plan chosen by Bayesian optimisation (70 virtual laps) |
| `python -m vsim.experiments.learning` | recompute the repeated-learning result (12 runs, about 40 minutes on 4 cores) |
| `python -m vsim.experiments.tracked_plan_control --part grade --part speed --part gp` | recompute the first result section and the GP table |
| `python -m vsim.experiments.tracked_energy` | recompute the energy result |
| `python -m vsim.experiments.figures` | redraw the figures |

The raw results are in [`results/`](results).

**3D viewer and road editor.** Download [`viewer/road_view.html`](viewer/road_view.html) and open it in a browser. It replays laps and lets you draw a road and export it as a map. The interface is in Korean.

```
vsim/tracked/       vehicle model, soil values, MPC (IPOPT and fast QP), simulated vehicle, identification
vsim/plan/          minimum-time planner, wavelet plans and Bayesian optimiser
vsim/learn/         full and sparse Gaussian processes
vsim/track/         road geometry and map files
vsim/experiments/   the comparisons and figures above
maps/  results/  tests/  viewer/
```

Code comments are in Korean.

## Limitations

- Simulation only. No parameter has been measured and nothing has been tested on a vehicle.
- The simulated vehicle and the model share the same force equations, apart from the hidden effects. Identification is therefore easier than it would be on real ground.
- The state is measured directly, with no estimator. Noise is added only to the learning data, not to the controller's feedback.
- The road and its grade are known in advance, and the soil is the same everywhere.
- Sinkage, bulldozing, bumps and side slope (bank) are not modelled. Longitudinal and lateral ground forces are computed separately, although real soil shares one shear limit between them.
- Each condition has at most three runs, and two in the repeated-learning comparison, and single numbers can change between computing environments. In an earlier run elsewhere, the 12 % result with both corrected was still 3/3 but with 2.26 m of deviation instead of 1.12 m.

## References

- Y. Nam, J. Kim, K. Kang and C. Kwon, "Track-centric Iterative Learning for Global Trajectory Optimization in Autonomous Racing," [arXiv:2601.21027](https://arxiv.org/abs/2601.21027), 2026. Source of the Bayesian optimisation method.
- J. Y. Wong, *Theory of Ground Vehicles*, Wiley.
- Z. Janosi and B. Hanamoto, "The analytical determination of drawbar pull as a function of slip for tracked vehicles in deformable soils," 1961.
- J. L. Martínez et al., "Approximating kinematics for tracked mobile robots," *Int. J. Robotics Research*, 2005.
- J. A. E. Andersson et al., "CasADi: a software framework for nonlinear optimization and optimal control," *Math. Prog. Computation*, 2019.
- A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming," *Math. Programming*, 2006.
- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006.

## License

No license has been chosen for this repository yet. The viewer includes [three.js](https://github.com/mrdoob/three.js) (MIT, see [`viewer/THREE_LICENSE`](viewer/THREE_LICENSE)).
