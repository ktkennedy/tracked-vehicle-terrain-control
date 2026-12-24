# Methods from three papers, tried on the tracked vehicle

[한국어](papers.ko.md)

The main comparison of three papers on tracked and skid-steer vehicles was repeated on the 15 t tracked vehicle simulated in this repository. This is not a reproduction of their results: the vehicle, the ground and the controllers differ, and every value here is an assumption. For each paper a table states what was kept and what was changed.

| Paper | Subject | Command | Time on 4 cores |
|---|---|---|---|
| Zhang et al. 2024 (IEEE T-IV) | Shear model coupling longitudinal and lateral slip; path-tracking MPC by model | `python -m vsim.experiments.papers.zhang` | 5 min |
| Dallas et al. 2021 (IEEE T-VT) | Online soil estimation (UKF) fed to planning and control | `python -m vsim.experiments.papers.dallas` | 10 min |
| Trivedi et al. 2024 (arXiv:2411.03289) | GP residual on velocities; MPPI with margins tightened by the variance | `python -m vsim.experiments.papers.trivedi` | 1 to 2 h |

`python -m vsim.experiments.papers.figures` redraws the figures. The data are in `results/papers/*.json`.

## 1. Zhang et al. 2024: shear-stress-based dynamic model

**The paper.** Steady-turn data of a 9.66 t tracked vehicle validate the turning resistance moment. Accounting for the longitudinal slip of a turning track gives about 10 % error; ignoring it gives more than 60 %. Path-tracking MPC with an empirical (Nikitin), a kinematic and the proposed model is then compared in multibody simulation.

**Here.** A model of the same form was added (`vsim/tracked/coupled.py`). The slip velocity vector of each point under a track is computed, and one shear stress acts against it:

$$
\sigma = \sqrt{s_x^2 + s_y^2}, \qquad j = \sigma\,\frac{L/2 - x_k}{|u_j|}, \qquad
d\mathbf{F} = \frac{A c + W_j \tan\varphi}{n}\left(1 - e^{-j/K}\right)\frac{(s_x,\ s_y)}{\sigma}
$$

with $s_x = u_j - (v_x - r y_j)$ and $s_y = -(v_y + r x_k)$. There is no separate lateral coefficient $\mu_t$; lateral resistance follows from $c$, $\varphi$ and $K$.

The "vehicle" is this coupled model plus load transfer, 3 % wear of the right track and speed-squared drag. The controller models lack these three, and their soil values are identified from 1,372 logged steps with measurement noise.

| | Paper | Here |
|---|---|---|
| Vehicle | 9.66 t, real vehicle and multibody simulation | 15 t, simulation with assumed values |
| Shear law | Janosi-Hanamoto | same |
| Contact | one force per road wheel | six segments along each track |
| MPC input | one turning moment; speed by PID | left and right track speeds, longitudinal and lateral together |
| MPC settings | rate and horizon differ by model | 0.1 s, 15 steps for all |
| Models | empirical, kinematic, proposed | kinematic, empirical, separate forces, no longitudinal slip, coupled |

![Comparison after Zhang et al.](figures/papers_zhang.png)

**Turning resistance moment.** Mean error against the plant at radii not used for fitting (6 to 45 m).

| Speed | Coupled shear | No longitudinal slip | Nikitin | Separate forces (the existing model of this repository) |
|---:|---:|---:|---:|---:|
| 3 km/h | 14 % | 25 % | 7 % | 40 % |
| 10 km/h | 14 % | 24 % | 3 % | 122 % |
| 15 km/h | 13 % | 20 % | 13 % | 145 % |

**Path-tracking MPC.** Mean absolute lateral error [m]. The lane change moves 3.5 m over 25 m; the steady turn has a 10 m radius.

| Model | Lane change 2.5 m/s | Lane change 4.17 m/s | Steady turn 2.5 m/s | Steady turn 4.17 m/s |
|---|---:|---:|---:|---:|
| Kinematic | 0.044 | 0.068 | 0.198 | 0.444 |
| Nikitin | 0.012 | 0.005 | 0.124 | 0.348 |
| Separate forces | 0.026 | 0.044 | **0.002** | **0.116** |
| No longitudinal slip | **0.005** | 0.007 | 0.116 | 0.259 |
| Coupled shear | 0.007 | **0.005** | 0.019 | 0.125 |

For reference, Table V of the paper gives 0.055 / 0.035 / 0.022 m for the lane change and 0.180 / 0.270 / 0.091 m for the steady turn (empirical / kinematic / proposed). The values cannot be compared side by side.

- **The order agrees with the paper: the kinematic model is worst and the coupled model is good throughout.** 0.198 m against 0.019 m in the steady turn.
- **Ignoring longitudinal slip overestimates the turning resistance (20 to 25 % error against 13 to 14 %).** Same direction as the paper, smaller size (the paper: above 60 %, six times). Whether the vehicle, the number of segments or the uniform pressure explains the difference was not examined.
- **The Nikitin formula predicts the moment best and tracks the steady turn poorly.** It is fitted to steady-turn moments directly, but it has no lateral velocity.
- **The existing separate-force model gets the moment wrong by 40 to 145 % and still tracks as well as the coupled model.** Its identified soil is far from the plant ($\mu_t$ 0.78, friction angle 26.6° against 16°). The values appear to compensate for the different equations, so they should not be read as physical quantities. This interpretation was not tested.
- At 4.17 m/s in the steady turn every model has more than 0.12 m error. Load transfer, present only in the plant, grows with speed and may be one reason.
- The coupled MPC takes 45 to 60 ms per solve, twice the separate-force model.
- One run per condition. The plant and the coupled model share equations, which favours the coupled model.

## 2. Dallas et al. 2021: online soil estimation for planning and control

**The paper.** On a wheeled vehicle a UKF estimates one terrain value (the sinkage exponent) while driving and passes it every 0.5 s to an MPC that plans and tracks at once. It is compared in 27 pairs with an MPC that keeps the initial guess. Path deviation (p < 0.001) and terminal error (p < 0.01) fall, time to goal does not change (p > 0.1), steering effort rises (p < 0.0001). The estimate came within 10 % of the truth in 8 of 27 runs.

**Here.** A UKF estimates four soil values (thrust scale $k_F$, $K$, $\mu_t$, $f_r$) and the right-track mismatch from noisy velocities. Three arms run under the same condition:

- `ig`: plan with the initial guess and keep it in the controller.
- `ukf_ctrl`: pass the estimate to the controller model every 0.5 s; keep the first plan.
- `ukf_plan`: also solve the plan again with the estimate at 4, 10, 18 and 28 s.

The 27 conditions are a Latin hypercube over the initial guess (0.4 to 1.8 times the true values) and the grade of the course (3 to 12 %).

| | Paper | Here |
|---|---|---|
| Vehicle and model | wheeled, bicycle model with a neural terrain model | tracked, the dynamic model of this repository |
| Estimated values | 1 | 5 |
| Where the estimate goes | one MPC that plans and tracks | the tracking MPC, and a separate lap plan |
| Varied | obstacles, initial guess | grade, initial guess |
| Measurements | noisy position, heading and velocity | noisy velocity for the UKF only; the controller reads the true state |
| Real time | 0.35 s mean solve | replanning is not real time (0.5 to 31 s, median 3 s) |

![Comparison after Dallas et al.](figures/papers_dallas.png)

For 4 of the 27 conditions the first plan did not solve. Means over the 22 pairs in which all three arms finished, with paired t-tests against `ig`:

| | `ig` | `ukf_ctrl` | p | `ukf_plan` | p |
|---|---:|---:|---:|---:|---:|
| Integrated deviation from the plan [m s] | 29.8 | 25.6 | 0.003 | 8.4 | 0.002 |
| Largest deviation [m] | 2.30 | 2.20 | 0.32 | 1.68 | 0.16 |
| Smallest edge margin [m] | 0.33 | 0.29 | 0.08 | 0.20 | 0.012 |
| Lap time [s] | 41.0 | 39.7 | < 0.001 | 40.7 | 0.76 |
| Summed change of track speed commands [m/s] | 32.4 | 32.3 | 0.89 | 55.7 | < 0.001 |

- **With the estimate in the planner, deviation falls to less than a third and the lap time does not change.** Same direction as the paper, and as the earlier result of this repository that identifying the soil alone does not make the lap faster.
- **In the controller alone the effect is small (29.8 to 25.6),** and nearly absent above 10 % grade. A plan that asks for more thrust than the ground gives cannot be followed by correcting the controller. The 1.3 s shorter lap comes from following the first, optimistic plan more closely.
- **Control effort rises 1.7 times,** because the reference jumps when the plan changes. The paper reports more steering effort too.
- **Replanning brings the vehicle closer to the edge.** In 3 of 23 runs the body crossed it (by up to 0.37 m). `ig` left the road once; `ukf_ctrl` stayed on the road in all 23.
- **Convergence within 10 %:** $k_F$ 23/23, $\mu_t$ 23/23, $K$ 17 to 20/23, $f_r$ 0/23. $f_r$ was always 16 to 38 % high, apparently because drag terms present only in the plant are absorbed into it. This differs from the paper, where convergence was rare for lack of lateral excitation; this course has two U-turns.
- 2 of 92 replans did not solve and the previous plan was kept.
- 22 pairs do not resolve the difference in largest deviation (p = 0.16).

## 3. Trivedi et al. 2024: GP residual on velocities and MPPI with variance-tightened margins

**The paper.** On a small four-wheel skid-steer robot (top speed 2 m/s) the state is $[X, Y, \theta, v, \omega]$ and the input $[v_{ref}, \omega_{ref}]$. A GP residual is added to the two velocity updates. Its variance enters the cost and tightens the lane half-width and the obstacle distance:

$$
\bar r = r - \sqrt{\chi^2_2(p_x)\,\lambda_{\max}(\Sigma_{XY})}, \qquad
\bar d = d - \Phi^{-1}(p_x)\sqrt{n^\top \Sigma_{XY}\, n}
$$

Against a unicycle and a five-parameter kinematic model it reports 31 mm against 113 and 92 mm RMS error on a circle on grass, and 29/33 against 22 and 25 successful obstacle runs.

**Here.** Equations 1 to 4, 10 to 12, 14 and 16 of the paper are implemented in numpy. The nominal model is a dynamic unicycle fitted to data, with one GP pair per terrain (three soils) and a weighted sum. Six methods:

- `uni`: $v = v_{ref}$, $\omega = \omega_{ref}$
- `edd5`: track ICR kinematics with two track gains, fitted per terrain
- `gp_mean`: GP mean only
- `gp_tight`: GP mean and tightening
- `gp_low`: as `gp` with one tenth of the variance cost
- `gp`: GP mean, tightening and variance cost (the configuration of the paper)

The paper gives no value for the weight of the variance cost, and it changes the outcome, so three values were run.

| | Paper | Here |
|---|---|---|
| Vehicle | small wheeled skid-steer, 2 m/s, simulation and hardware | 15 t tracked, 4 m/s target, simulation with assumed values |
| Computation | GPU, 20 Hz | CPU numpy, 0.07 to 0.15 s per step (not real time) |
| Samples, horizon, training points | 300 training points (sample count not given) | 400 samples, 15 steps, 200 training points per terrain |
| Cost weights, noise, temperature | not given | chosen here (see the module header) |
| Slip cost | yes | no (the model has no lateral velocity) |
| MPPI noise | not described | held over 5 steps (below) |
| Terrain weights | convex problem with an L1 term | non-negative least squares with exponential smoothing |
| Five-parameter model | EDD5 | built from ICR kinematics (not checked against the paper's equations) |

The vehicle responds slowly: about half the commanded yaw rate, after about one second. With noise drawn independently at every step MPPI did not improve the late part of the horizon and tracking failed. Holding the noise over five steps fixed this. It is not in the paper and is applied to all methods.

![Comparison after Trivedi et al.](figures/papers_trivedi.png)

**Tracking (100 m, 4 m/s target, mean of 3).** RMS distance to the centreline [m], mean speed [m/s] in brackets.

| Task, soil | `uni` | `edd5` | `gp_mean` | `gp_tight` | `gp_low` | `gp` |
|---|---:|---:|---:|---:|---:|---:|
| Circle, real | 0.18 (3.7) | 0.27 (3.9) | 0.45 (3.9) | 0.45 (3.9) | 0.34 (3.8) | **0.17** (3.4) |
| Circle, sand | 0.11 (3.8) | 0.13 (4.0) | 0.08 (4.0) | 0.08 (4.0) | **0.05** (4.0) | 0.06 (3.6) |
| Circle, theory | 0.09 (3.9) | 0.08 (4.2) | 0.06 (4.0) | 0.07 (4.0) | **0.03** (4.0) | 0.22 (3.8) |
| Square, real | 0.82 (2.6) | **0.22** (2.0) | 0.96 (2.7) | 0.94 (2.7) | 0.34 (0.7) | 1.07 (2.1) |
| Square, sand | 0.28 (3.0) | **0.15** (2.3) | 0.60 (3.3) | 0.58 (3.0) | 0.23 (0.7) | 1.27 (1.4) |
| Square, theory | 0.29 (3.1) | 0.31 (2.5) | 0.56 (3.5) | 0.55 (3.5) | **0.25** (0.9) | 1.16 (1.6) |

**Obstacle avoidance (33 runs per soil, 99 in total).**

| | `uni` | `edd5` | `gp_mean` | `gp_tight` | `gp_low` | `gp` |
|---|---:|---:|---:|---:|---:|---:|
| Success | 56 | 65 | 77 | **78** | **78** | 32 |
| Collision | 42 | 29 | **6** | 8 | 17 | 15 |
| Not at the goal within 30 s | 1 | 5 | 16 | 13 | 4 | 52 |
| Time to goal when successful [s] | 10.5 | 11.8 | 12.2 | 12.4 | 12.6 | 11.2 |

**Outside the training speed (trained up to 3 m/s, circle with a 4.5 m/s target).**

| Soil | `gp_mean` | `gp_tight` | `gp_low` | `gp` |
|---|---:|---:|---:|---:|
| real | 0.53 (4.2) | 0.53 (4.2) | 0.50 (4.2) | **0.05** (2.2) |
| sand | 0.14 (4.4) | 0.14 (4.4) | 0.10 (4.4) | **0.01** (2.5) |
| theory | 0.10 (4.4) | 0.10 (4.4) | 0.08 (4.4) | 0.07 (2.4) |

- **The tracking result of the paper (GP about three times more accurate) was not reproduced.** On the circle the GP methods were best or worst depending on soil and weight; on the square the five-parameter model was best. `gp_low` has a small error on the square because it crawled at 0.7 to 0.9 m/s.
- **In obstacle avoidance the GP models were better.** Collisions fell from 42 (unicycle) and 29 (five-parameter) to 6 with the GP mean, and successes rose from 56 and 65 to 77. Same direction as the paper.
- **Tightening alone made no difference (78 against 77 successes, 8 against 6 collisions).** The margin shrank by 0.2 to 0.4 m inside the training range and 0.7 to 0.8 m outside it, so the larger uncertainty was detected, but with a 2 m half-width and these obstacles it did not change the behaviour.
- **The variance cost decides the outcome.** With the full weight the vehicle slows to 2.2 to 2.5 m/s outside the training speed and the error falls to 0.01 to 0.07 m (0.10 to 0.53 m at 4.2 to 4.4 m/s with the mean only), but 52 of 99 obstacle runs do not reach the goal in time. With a tenth of it obstacle avoidance works and the vehicle no longer slows down. No value suited both tasks.
- **One-step prediction error improves little with the GP** (real: $v$ 0.100 to 0.077 m/s, $\omega$ 0.030 to 0.028 rad/s), because the residual over 0.1 s is about as large as the measurement noise.
- Three runs per tracking condition, 33 per soil for obstacles, one set of cost weights (three variance weights).

## Taken together

- Turning of a tracked vehicle needs a model with slip (section 1). A model with the wrong equations can still track once its values are fitted, but those values are then not physical.
- Estimating the soil makes the vehicle follow its plan; it does not make it faster (section 2), as in Dallas et al. and in the earlier results here.
- Uncertainty of a learned model can keep the vehicle out of unvisited speeds, but one weight that sets the caution decides the performance (section 3).
- All three are simulations with assumed values. Sinkage and bulldozing on soft ground are in none of the models.
