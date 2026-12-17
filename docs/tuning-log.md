# Tuning log

Every change to a reward term, a PPO setting or a controller gain goes here, with the reason (CLAUDE.md). The drone's starting values are the handoff's (sections 7, 8 and 9) until an entry below says otherwise.

## 2026-11-15: settings for the CartPole and Pendulum cross-checks (milestone 3)

These are **not** tuning of the drone. They are the settings used to check `ppo.py` against Stable-Baselines3 on two classic problems, listed here so the results in `docs/milestone-3.md` can be reproduced. The drone keeps the handoff's defaults in `PPOConfig`.

| Setting | CartPole-v1 | Pendulum-v1 | Drone (handoff default) | Why they differ |
| --- | --- | --- | --- | --- |
| Environments | 4 | 8 | 2,048 | The small problems need far less data per update. |
| Rollout length | 128 | 256 | 64 | CleanRL's CartPole value; a longer rollout for Pendulum's slow swing-up. |
| Minibatches, epochs | 4, 4 | 8, 10 | 8, 5 | CleanRL's CartPole values; the SB3 zoo's epochs for Pendulum. |
| Discount (gamma) | 0.99 | 0.9 | 0.99 | The SB3 zoo uses a short horizon for Pendulum, which helps it learn the swing-up. |
| GAE lambda | 0.95 | 0.95 | 0.95 | Same. |
| Learning rate | 2.5e-4 | 1e-3 | 3e-4 | CleanRL's CartPole value; the SB3 zoo's for Pendulum. Both decay linearly to zero. |
| Entropy bonus | 0.01 | 0.0 | 0.001 | CleanRL's CartPole value; the SB3 zoo uses none for Pendulum. |
| Gradient clip | 0.5 | 0.5 | 1.0 | Stable-Baselines3's default, so both implementations match. |
| Network | 2 x 64, tanh | 2 x 64, tanh | 2 x 256, tanh | Stable-Baselines3's default size, so both implementations match. |
| Initial log std | -0.5 | -0.5 | -0.5 | Same as the handoff, applied to both implementations. |
| Observation normalization | off | on | on | CleanRL does not normalize CartPole; Pendulum's observations vary in scale. |
| Reward normalization | off | on | off | Pendulum's rewards reach -16 per step, which makes the critic's targets large. The handoff does not call for reward normalization; it is an option in `ppo.py`, default off. |
| Budget | 500,000 steps | 1,000,000 steps | n/a | Enough for both to learn with margin. |

Two implementation choices that follow Stable-Baselines3 so the comparison is fair, and apply to the drone too:

- **Value loss weight.** The loss is `policy_loss - ent_coef * entropy + vf_coef * MSE(value, return)` with `vf_coef = 0.5` and a plain mean squared error (no extra 0.5 factor, no value clipping). The handoff does not specify this.
- **Adam epsilon 1e-5** instead of PyTorch's 1e-8, as in CleanRL and Stable-Baselines3.

## 2026-11-15: hover training (milestone 3)

Settings used for the hover runs that pass the exit test (`docs/milestone-3.md`): **all the handoff's starting values, unchanged.**

- PPO (`configs/ppo.yaml`): 2,048 environments, rollout 64, 8 minibatches, 5 epochs, gamma 0.99, GAE lambda 0.95, clip 0.2, learning rate 3e-4 decaying linearly to zero, entropy bonus 0.001, gradient clip 1.0, separate actor and critic of 2 x 256 tanh units, initial log std -0.5, observation normalization on, reward normalization off.
- Hover task (`configs/task_hover.yaml`): reward weights progress 1.0 per metre, distance 0.05, body rate 0.0002, action change 0.002, crash 5.0; the reset ranges and episode ends of handoff section 8.

| Change | Before | After | Reason and result |
| --- | --- | --- | --- |
| Training budget (`total_timesteps`) | 10,027,008 (76 updates) | 49,938,432 (381 updates, run with `--total-timesteps 50003968`) | After 10 million steps the policy survived (98% of episodes reached the time limit) but settled 0.12 to 0.14 m from the target, so 0 of 200 episodes passed the 0.1 m test. The same settings trained 5 times longer reached about a millimetre on all three seeds (199, 200 and 200 of 200 pass). |

Not changed, but considered: a larger distance weight (0.05 per metre is small next to the smoothness penalties, which is why precision came slowly). It was not needed, so the handoff's value stays.

No reward term, PPO setting or controller gain has been changed from the handoff's values.

## 2026-11-17: racing training (milestone 4)

Settings used for the racing runs that pass the exit test (`docs/milestone-4.md`): **all the handoff's starting values, unchanged.**

- PPO (`configs/ppo.yaml`): the same as for hover (2,048 environments, rollout 64, 8 minibatches, 5 epochs, gamma 0.99, GAE lambda 0.95, clip 0.2, learning rate 3e-4 decaying to zero, entropy bonus 0.001, gradient clip 1.0, separate 2 x 256 tanh actor and critic, initial log std -0.5, observation normalization on).
- Racing task (`configs/track_fig8.yaml`): reward weights progress 1.0 per metre, gate bonus 2.5, body rate 0.0002, action change 0.002, crash 5.0; the reset ranges, episode ends and 2.0x openings of handoff section 8.

| Change | Before | After | Reason and result |
| --- | --- | --- | --- |
| Training budget (`--total-timesteps`) | 10,000,000 (76 updates, the `ppo.yaml` default) | 19,922,944 (152 updates, run with `--total-timesteps 20000000`) | Chosen before the first race run, as twice the hover default, not after looking at a failure. All three seeds (1, 2, 3) pass the exit test (200 of 200 from the start line; 185 to 193 of 200 from random starts). An earlier trial with the default seed and the same settings gave 200 of 200 too. |

Nothing else was changed from the handoff's values: no reward term, PPO setting or hyperparameter. Reward term shares at the end of training (per step, seed 1): progress +0.25, gate bonus +0.12, rate penalty -0.004, action penalty -0.002, crash about 0 (4% of episodes end in a frame hit).

## 2026-12-03: curriculum and robust training (milestone 5)

Settings of the final recipe (`docs/milestone-5.md`): **the handoff's values, except the entropy bonus.** Reward weights, network (2 x 256 tanh), discount, GAE lambda, clip range, learning rate 3e-4, minibatches, epochs and the reset ranges are all unchanged. Stages start from the previous stage's policy (`--init-from`), with a fresh optimizer and learning-rate schedule.

| Change | Before | After | Reason and result |
| --- | --- | --- | --- |
| Entropy bonus, 1.5x stage | 0.001 | **0.01** | With 0.001 the action noise shrank from 0.61 to about 0.1 and PPO stopped finding corrections for off-line starts: random starts passed 3 gates only 62% of the time and a strict run stalled at 83.5% then drifted to 55 to 70%. With 0.01 the stage was met in 15 to 21M steps on all three seeds (random starts 93.3%, 96.1%, 94.9% on a fresh seed). |
| Entropy bonus, 1.0x stage | 0.001 | **0.003** | 0.01 at 1.0x did not work (random starts 74 to 88%; the action noise grew from 0.39 to 1.46, past the point where clipped actions make it matter). 0.003 met the stage in 31 to 89M steps on all three seeds (random starts 92.2%, 91.9%, 91.7%). Found on seed 1, applied unchanged to seeds 2 and 3. |
| Stage rule (how a stage ends) | start-line laps >= 90% (95% at 1.0x), two evaluations in a row | the same **and** >= 90% of random starts passing 3 gates in a row, on two evaluations in a row; also stops when stalled, collapsed or non-finite | The start line is one lap flown 200 times; the first round passed it in minutes with 62 to 68% on random starts. Added as a stricter bar than the handoff, so that the policy is robust before milestone 7. |
| Stage budget | n/a (fixed budget per run) | until the goal is met, capped at 100M (1.5x) or 150M (1.0x) steps | Stages stop themselves; the cap is only a limit. |

Tried and not kept (all seed 1):

- **600M-step budget, handoff settings (1.5x):** stalled after 10 min; random starts peaked at 83.5%, then fell. Showed the problem.
- **100M budget so the learning rate decays (E1, 1.5x):** about 55% after four evaluations, stopped early by me. The learning rate was not the lever.
- **Entropy 0.01 with the action noise capped at 0.5 (E4, `--log-std-max -0.7`, 1.0x):** 82 to 92%, never 90% twice in a row, stopped early by me. The option stays in the code (default off).
- **Built, not needed:** `reset.start_line_fraction` (training starts at rest before gate 0), default 0.

Not changed, but considered: failure-weighted choice of the gate to start from (the same few gates fail most); the observation (the handoff fixes it, so it would need approval); the drone constants (they define the task).

## 2026-12-15: Split-S (milestone 6)

Settings of the final recipe (`docs/milestone-6.md`): **the handoff's values, except the entropy bonus and one reset setting.** Reward weights, network, discount, GAE lambda, clip range, learning rate 3e-4, minibatches and epochs are unchanged. The drone is `configs/drone_swift.yaml` (the sourced values are in `docs/STATUS.md`, "Swift drone values"), the track is `configs/track_split_s.yaml`, and each seed starts from its own figure-8 policy at 1.0x (`--init-from`), with a fresh optimizer and learning-rate schedule.

| Change | Before | After | Reason and result |
| --- | --- | --- | --- |
| Entropy bonus | 0.001 | **0.01** | The value that worked for milestone 5's 1.5x stage, taken up front, not searched for. It worked on the first run on seed 1, and unchanged on seeds 2 and 3. |
| `reset.start_line_fraction` (share of training starts at rest before gate 1) | 0 | **0.2** | Run A (seed 1, fraction 0) reached 100% laps and 92.5% random starts at update 160, then at updates 200 and 240 every one of the 200 start-line episodes ended in a frame hit at gate 1, while random starts stayed at 93.5% to 94%. The policy had never trained from rest, so its one start-line trajectory was luck and flipped. With 0.2, run B met the stage on seed 1, and unchanged on seeds 2 and 3 (both parts of the goal on two evaluations in a row, after 2 to 4.5 minutes). |
| Evaluation of random starts | included the training mix | **always the handoff's plain starts** (`evaluate_race` sets `start_line_fraction` to 0) | So the random-start rate means the same thing whatever mix a run trained with. A test fails without the line. |
| Gate scale cap | handoff: cap so the frames of gates 4 and 5 never overlap | **capped at 1.0, never widened** | The authors' own sizes (opening 1.45 m, frame 0.3 m) already overlap by 7 cm at scale 1.0; clearing them would mean 0.95, smaller than the real track. See `docs/milestone-6.md`. |

Tried and not kept: **run A** above (stopped by me at update 240 of 762, with its evidence kept in `runs/m6_s1_A`, not committed).

Not changed, and not needed so far: the rate limits (10, 10, 4 rad/s, no public source), the reward weights, the observation, the curriculum (there is none on this track: it trains at the real size from the start).

## 2026-12-16: randomized physics (milestone 7)

Settings of the final recipe (`docs/milestone-7.md`): **milestone 6's recipe, with the entropy bonus back at the default 0.001**, trained with `randomization.scale=1.0` (the handoff's ranges, `configs/track_split_s.yaml`) from each seed's milestone 6 policy. Reward weights, network, discount, GAE lambda, clip range, learning rate 3e-4, minibatches and epochs are unchanged, and so is `reset.start_line_fraction` 0.2. The randomization ranges are the handoff's (section 8) and were not tuned.

| Change | Before | After | Reason and result |
| --- | --- | --- | --- |
| Entropy bonus | 0.01 (milestone 6) | **0.001** | Trial A (seed 1, 0.01, 600M-step budget, which barely decays the learning rate) reached 78% laps and 89% random starts after 10M steps, then swung between 70% and 88% laps for 19 evaluations and stalled; the action noise grew from 0.42 to 2.1 over the run. With 0.001 (trial B, same seed, same start) the noise fell from 0.33 to 0.21 and the stage goal was met at update 400. Applied unchanged to seeds 2 and 3: met on the first try (updates 240 and 160). One alternative value was tried; why 0.01 stopped working is a guess. |
| Training budget (`--total-timesteps`) | 100,000,000 (milestone 6) | 100,000,000 | Unchanged, but note trial A used 600,000,000 and so a learning rate that barely decayed; I did not separate that from the entropy change. |
| Stage goal | 90% laps and 90% of random starts | 90% laps and **85%** of random starts passing 3 gates | The random starts are harder under random physics (the milestone 6 policies fell to 44% to 52% zero-shot), and the exit test itself is 85% laps; the bar is the stage's stopping rule, not the exit test. |

Not changed, and not needed: reward terms, the observation, the action mapping, the rate limits and gains.

Tried and not kept: **trial A** above (stopped itself as stalled; its checkpoints are in `runs/m7_s1_A`, not committed).

## 2026-12-17: fine-tune at the wider ranges (milestone 7 follow-up, owner's request)

Settings: each seed's milestone 7 policy (`runs/m7_s1_B/checkpoint_000400.pt`, `m7_s2_B/checkpoint_000240.pt`, `m7_s3_B/checkpoint_000160.pt`) was trained further with `randomization.scale=1.5` (every range 1.5 times the handoff's), entropy bonus 0.001, `reset.start_line_fraction=0.2`, stage goal 85% laps and 80% of random starts passing 3 gates (evaluated at scale 1.5, twice in a row), 150,000,000-step budget, evaluation every 40 updates. Runs `m7w_s1`, `m7w_s2`, `m7w_s3`, 3 runs at once, 27 minutes each, about 56,000 steps per second each. Nothing else changed: no reward, observation, action mapping or gain changed.

| Change | Before | After | Reason and result |
| --- | --- | --- | --- |
| Training physics width | `randomization.scale=1.0` | **1.5** | The owner asked to fine-tune at wider ranges after the weakest-motor finding (`docs/milestone-7.md`). Goal met on all 3 seeds (best evaluations at updates 640, 640 and 360 of 1,144; stopped at 94M, 89M and 94M steps). Held-out 2.0 (new) and 1.5, 1.0 and 0 on fresh seed 70000: see the milestone page. |
| Stage goal | 90% laps, 85% of random starts | **85% laps, 80% of random starts** | Training at 1.5 is harder (the policies started at about 60% laps there); the goal is the exit-test bar, not above it. |

Result in one line: laps at scale 1 rose from 86.6% to 90.3% (before) to 94.7% to 96.0% (after), at 1.5 from about 60% to 85% to 87%, at the new held-out 2.0 from 29% to 34% to 62% to 63%; the mean lap at scale 1 is 0.07 to 0.08 s slower (about 1.3%).

Not changed, and not tried: the weak-motor draws were not over-sampled, and no thrust-margin term was added.
