# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market

Each task is a standalone Python script with its configuration and environment included.

| Script | Purpose |
|---|---|
| `task1_value_iteration.py` | Value iteration; generates Figure 1 |
| `task2_policy_iteration.py` | Policy iteration; generates Figure 2 and Table 1 |
| `task3_monte_carlo.py` | First-visit Monte Carlo control using exploring starts and epsilon-greedy exploration; generates Figure 3 and Table 2 |

## Setup

Clone the repository and enter its directory:

```bash
git clone https://github.com/shumu7Mushroom/RL_A1.git
cd RL_A1
```

Create a Python 3.11 environment and install the dependencies:

```bash
conda create -n rl_a1 python=3.11.15
conda activate rl_a1
python -m pip install -r requirement.txt
```

Dependencies are NumPy 2.4.6 and Matplotlib 3.11.1. No GPU or external dataset is required.

Run all commands below from the repository directory containing the three scripts.

## Run the tasks

```bash
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

Each script can run independently. Task 3 runs all three training policies and then performs the fresh-episode evaluation for Table 2.

The default Task 3 budget is 20,000 training episodes per policy and 10,000 evaluation episodes per tested policy. To reproduce the report's experiment, keep the embedded configuration unchanged and run the commands above without additional options.

## Output locations

| Task | Default directory | Main figures and tables |
|---|---|---|
| 1 | `results/task1/` | `value_iteration.pdf`, `value_iteration.png` |
| 2 | `results/task2/` | `policy_iteration.pdf`, `policy_iteration.png`, `table1.csv` |
| 3 | `results/task3/` | `exploration_sensitivity.pdf`, `exploration_sensitivity.png`, `table2.csv`, `table2.md` |

The directories also contain JSON summaries, CSV histories and NumPy data files. Repeated runs overwrite files with the same names.

To use a different output directory:

```bash
python task1_value_iteration.py --output-dir results/custom_task1
python task2_policy_iteration.py --output-dir results/custom_task2
python task3_monte_carlo.py --output-dir results/custom_task3
```

## Generate Table 2 without retraining

After Task 3 has saved the final policies:

```bash
python task3_monte_carlo.py --table2-only --test-episodes 10000 --test-seed 16832
```

If training used a custom output directory, pass that same directory with `--output-dir`. The saved configuration must match the current configuration.

## Run a shorter experiment

```bash
python task3_monte_carlo.py --episodes 100 --test-episodes 100 --output-dir results/quick_run
```

This uses a separate output directory and does not reproduce the report's training budget. `--episodes` must be at least 3; `--test-episodes` must be at least 2. Supplying `--episodes` also changes the checkpoint schedule, even if its value is 20000.

To evaluate that shorter run again, include the same training-budget option:

```bash
python task3_monte_carlo.py --table2-only --episodes 100 --test-episodes 100 --output-dir results/quick_run
```

## Configuration and help

Market parameters and algorithm settings are defined in the `Config` class inside each script. If changing the shared experiment settings, update all three scripts consistently and rerun the tasks.

View available command-line options:

```bash
python task1_value_iteration.py --help
python task2_policy_iteration.py --help
python task3_monte_carlo.py --help
```
