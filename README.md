# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market

This submission contains exactly four source/document files: this README and three independent Python scripts. Each script includes its own configuration and environment implementation. It does not import either of the other task scripts, `config.py`, or `environment.py`.

| File | Task and deliverables |
|---|---|
| `task1_value_iteration.py` | Synchronous value iteration; Figure 1 |
| `task2_policy_iteration.py` | Policy iteration; Figure 2, Table 1, and comparison with value iteration |
| `task3_monte_carlo.py` | First-visit Monte Carlo control with exploring starts and two fixed epsilon-greedy policies; Figure 3 and Table 2 |

## Dependencies and setup

Use Python 3.11. The recorded experiments used Python 3.11.15, NumPy 2.4.6 and Matplotlib 3.11.1. No GPU, external dataset, Gym, or PyTorch is needed.

Run every command below **from the directory containing this README and the three scripts** (`a1/a1/` in the working project).

Create a virtual environment outside the submission directory, activate it, and install the dependencies:

```bash
python3.11 -m venv ../a1-venv
source ../a1-venv/bin/activate
python -m pip install numpy==2.4.6 matplotlib==3.11.1
```

On Windows, activate using `..\a1-venv\Scripts\activate` in Command Prompt or `..\a1-venv\Scripts\Activate.ps1` in PowerShell.

## Reproduce the reported results

```bash
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

The commands create `results/task1/`, `results/task2/`, and `results/task3/` beside the scripts. Generated outputs are not additional source files required to run the submission. Each task runs independently; Task 2 computes its own VI comparison, and Task 3 computes its own PI benchmark. No pre-existing results are needed for these three commands.

For the reported Figure 3, leave the default training settings unchanged and **do not pass `--episodes`**. Passing this option changes the checkpoint schedule even if the supplied budget is 20000.

Existing output files with the same names are overwritten. Each script supports `--output-dir`. To keep all generated outputs outside this four-file submission directory, run instead:

```bash
python task1_value_iteration.py --output-dir ../a1-results/task1
python task2_policy_iteration.py --output-dir ../a1-results/task2
python task3_monte_carlo.py --output-dir ../a1-results/task3
```

### Regenerate Table 2 only

After the default Task 3 command has saved final policies:

```bash
python task3_monte_carlo.py --table2-only --test-episodes 10000 --test-seed 16832
```

If training used an alternative output directory, supply the same directory with `--output-dir`. This evaluates the final ES greedy policy and the epsilon=0.05 policy without retraining or changing Q values. Both start at x0=80 and receive 10,000 fresh episodes, with test seeds 16832 and 16833. The epsilon-greedy policy retains exploration from the first action. Episodes run to actual exit without truncation.

Saved configuration, grid, feasible actions and final policies are validated before testing. The result includes hashes of the input training files for traceability.

### Short run for checking execution

```bash
python task3_monte_carlo.py --episodes 100 --test-episodes 100 --output-dir ../a1-quick-run
```

This is a separate experiment, not a reproduction of the reported results. `--episodes` must be at least 3 and creates up to six evenly spaced integer checkpoints; `--test-episodes` must be at least 2. To reevaluate those saved policies, also retain the training-budget override:

```bash
python task3_monte_carlo.py --table2-only --episodes 100 --test-episodes 100 --output-dir ../a1-quick-run
```

Use `python SCRIPT_NAME.py --help` to see the options for a script. Figures use a non-interactive backend; no display server is needed. If the Matplotlib cache directory is not writable, set `MPLCONFIGDIR` to a writable location.

## Shared market and portfolio settings

The embedded `Config` is identical in all three scripts. If changing an experiment, update it consistently in all scripts and rerun all tasks. Do not combine results from different configurations.

| Parameter | Default value |
|---|---|
| Stocks | 10, independent across stocks and weeks |
| Up returns | 0.125 for stocks 1–5; 0.25 for stocks 6–10 |
| Down returns | -0.125 for all stocks |
| Up probabilities | 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66 |
| L, x0, H | 40, 80, 120 |
| Wealth grid | 40, 41, ..., 119 |
| Utility parameter alpha | 0.02 |
| Discount gamma | 0.95 |
| VI stopping tolerance | 1e-10 |
| PI absolute action-tie tolerance | 1e-12 |
| MC exploration rates | Fixed 0.05 and 0.20 |
| Training seeds: ES / epsilon=0.05 / epsilon=0.20 | 6832 / 6833 / 6834 |
| Training budget per run | 20,000 complete episodes |
| Default training checkpoints | 100, 500, 1000, 5000, 10000, 20000 |
| Fresh evaluation budget per policy | 10,000 complete episodes |
| Fresh evaluation seeds | 16832 / 16833 |

Stock numbers below are one-based; action IDs are zero-based. Allocations specify amounts, not weights.

| Action | Portfolio | Amounts invested | Total |
|---:|---|---|---:|
| 0 | defensive_32 | 8 each in stocks 1–4 | 32 |
| 1 | balanced_40 | 8 each in stocks 1, 2, 6, 7, 8 | 40 |
| 2 | diversified_64 | 8 each in stocks 1–8 | 64 |
| 3 | growth_64 | 16 each in stocks 7–10 | 64 |
| 4 | growth_80 | 16 each in stocks 6–10 | 80 |
| 5 | growth_96 | 24 each in stocks 7–10 | 96 |

Only actions affordable at current wealth are feasible. Remaining cash earns zero interest. A trade gives pre-projection wealth `y = x + a·Z` and reward `1-exp(-alpha*y)`. The reward includes the last exit trade and is not added to wealth. If `y<L`, the next state is Low; if `y>=H`, it is High. Otherwise wealth is projected down to the largest grid point not exceeding y, with no residual carried forward. Terminal continuation values are zero.

The objective is discounted cumulative weekly utility, not terminal wealth alone. Faster upper exit is therefore not necessarily better. The known model enumerates all 1024 market outcomes.

## What each task does

### Task 1: value iteration

Start from v0=0 and synchronously update all nonterminal states using the previous sweep's values. Stop when the maximum successive change is at most 1e-10. Recompute final action values and choose a greedy feasible portfolio, breaking exact ties by the smallest action ID. Save the full value vector, policy, convergence history, configuration and Figure 1.

### Task 2: policy iteration

Start with the smallest feasible action at every state. Evaluate each policy by solving `(I-gamma*P_pi)v=r_pi` with `numpy.linalg.solve`. Improve greedily, retaining the current action if it is within absolute tolerance 1e-12 of the maximum. Stop when the policy is unchanged.

Save policy/value histories, Figure 2, and Table 1's initial, first-improved and final choices at selected wealth levels. Compute VI locally to compare final values using Bellman-residual error bounds, and report differing choices if present. The helper algorithms are embedded; no Task 1 import or saved output is needed.

### Task 3: first-visit Monte Carlo control

Train three independent runs, each with Q0=0 and zero visit counts. Initially choose the smallest feasible action; exact Q ties also select the smallest action ID.

- Exploring starts (ES) samples uniformly from all feasible state–action pairs, executes that first action, then follows the current deterministic policy.
- The two on-policy runs start at x0 and use their fixed epsilon-greedy policies from the first action. Random exploration covers all feasible actions, including the greedy action.

Keep the policy fixed within an episode and simulate to exit. Compute discounted returns backward, but identify first visits in forward order. Each state–action pair contributes only its first-visit return to its incremental sample mean. Improve visited states after the episode; leave unvisited states unchanged.

At checkpoints, evaluate frozen policies exactly under the known model: deterministic for ES, actual randomized epsilon-greedy for the other runs. Compare against a locally computed PI benchmark to generate Figure 3. Exact evaluation does not update Q. Finally run Table 2's fresh episodes with frozen final policies. Training snapshots are saved for analysis, but resuming training is not implemented.

## Output files

Paths below are relative to the chosen task output directory.

| Task | Main files |
|---|---|
| 1 | `value_iteration.pdf`, `value_iteration.png`, `summary.json`, `history.csv`, `policy.csv`, `values_and_policy.npz` |
| 2 | `policy_iteration.pdf`, `policy_iteration.png`, `table1.csv`, `summary.json`, `history.csv`, `policy.csv`, `values_and_policy.npz` |
| 3 | `exploration_sensitivity.pdf`, `exploration_sensitivity.png`, `figure3_caption.txt`, `benchmark.npz`, `summary.json`, `table2.csv`, `table2.md`, `table2_summary.json` |

Task 3 also creates `exploring_starts/`, `epsilon_0.05/`, and `epsilon_0.2/`. Each contains `checkpoints.csv`, `policy.csv`, `summary.json`, and `training.npz` with Q values, counts, policies, checkpoint snapshots and episode lengths. The two tested policies also have `test_episodes.npz` with fresh terminal states and lengths.

Figure 3's companion caption identifies each run's greedy portfolio at x0 at its first and last checkpoints. Table 2's JSON includes exact absorption statistics as a cross-check; the table itself reports sampled fresh-episode outcomes.

## Reference results

| Method | Reported result |
|---|---|
| VI | 394 sweeps; v(x0)=16.6398846609; action 3 |
| PI | 3 policy changes / 4 evaluations; v(x0)=16.6398846623; action 3 |

The largest VI–PI value difference is approximately 1.62e-9, within the residual-based bound; final actions agree at every state.

| Final MC policy | Value at x0 | Optimality gap |
|---|---:|---:|
| ES greedy | 16.5116908395 | 0.1281938229 |
| epsilon-greedy, 0.05 | 15.7059044661 | 0.9339801963 |
| epsilon-greedy, 0.20 | 13.4781243217 | 3.1617603406 |

| Table 2 policy (10,000 fresh episodes each) | Low fraction | High fraction | Mean weeks |
|---|---:|---:|---:|
| ES greedy | 0.0000 | 1.0000 | 132.9412 |
| epsilon-greedy, 0.05 | 0.0000 | 1.0000 | 87.1003 |

Zero observed Low exits is not zero theoretical probability: the known model gives approximately 8.31e-10 and 3.60e-6, respectively. The MC comparisons use one seed per run and do not establish universal superiority or convergence. Use the recorded dependency versions and unchanged defaults for reproduction; floating-point details may vary across platforms.
