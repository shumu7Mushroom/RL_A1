"""Task 2: standalone submission script.

Run: python task2_policy_iteration.py
Requires NumPy and Matplotlib. Configuration and environment are embedded below.
No sibling Python files are imported. Outputs default to ./results beside this script.
Keep the embedded Config identical in all three task scripts when changing experiments.
"""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

# Shared configuration (embedded in each standalone task).
@dataclass(frozen=True)
class Config:
    # 各股票、各周相互独立，概率两两不同。
    r_plus: tuple[float, ...] = (0.125,) * 5 + (0.25,) * 5
    r_minus: tuple[float, ...] = (-0.125,) * 10
    up_probabilities: tuple[float, ...] = (
        0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66,
    )
    low: float = 40.0
    initial_wealth: float = 80.0
    high: float = 120.0
    grid: tuple[float, ...] = tuple(float(x) for x in range(40, 120))

    # 金额而非比例；总投入依次为 32、40、64、64、80、96。
    # 金额取 8 的倍数，配合二进制可精确表示的收益率，默认增量为整数。
    portfolio_names: tuple[str, ...] = (
        "defensive_32", "balanced_40", "diversified_64",
        "growth_64", "growth_80", "growth_96",
    )
    portfolios: tuple[tuple[float, ...], ...] = (
        (8, 8, 8, 8, 0, 0, 0, 0, 0, 0),
        (8, 8, 0, 0, 0, 8, 8, 8, 0, 0),
        (8, 8, 8, 8, 8, 8, 8, 8, 0, 0),
        (0, 0, 0, 0, 0, 0, 16, 16, 16, 16),
        (0, 0, 0, 0, 0, 16, 16, 16, 16, 16),
        (0, 0, 0, 0, 0, 0, 24, 24, 24, 24),
    )
    alpha: float = 0.02
    gamma: float = 0.95
    value_tolerance: float = 1e-10
    tie_tolerance: float = 1e-12

    # 后续 MC 的初始预算，不代表已经完成训练或调参。
    epsilons: tuple[float, float] = (0.05, 0.20)
    seeds: tuple[int, int, int] = (6832, 6833, 6834)
    training_episodes: int = 20_000
    checkpoints: tuple[int, ...] = (100, 500, 1_000, 5_000, 10_000, 20_000)
    # 初始策略：最小可行编号；MC 并列规则：最小编号。
    # Task 2 并列规则：保留当前动作。
    # Exploring starts：在全部可行 (state, action) 对上均匀采样。
    output_dir: Path = Path(__file__).resolve().parent / "results"


DEFAULT_CONFIG = Config()

# Environment and exact policy evaluation.
@dataclass(frozen=True)
class StepResult:
    next_state: int
    reward: float
    terminated: bool
    wealth_before_projection: float


@dataclass(frozen=True)
class ExactModel:
    """仅包含非终止状态的行；不可行动作必须用 feasible 屏蔽。

    rewards: (m, a)，不可行位置为零。
    transitions: (m, a, m)，行和可能小于 1，不能重新归一化。
    exit_probabilities: (m, a, 2)，最后一轴依次为 Low、High。
    """
    rewards: np.ndarray
    transitions: np.ndarray
    exit_probabilities: np.ndarray
    feasible: np.ndarray
    gamma: float


class PortfolioEnvironment:
    def __init__(self, config: Config = DEFAULT_CONFIG):
        self.config = config
        self.grid = np.array(config.grid, dtype=float)
        self.r_plus = np.array(config.r_plus, dtype=float)
        self.r_minus = np.array(config.r_minus, dtype=float)
        self.up_probabilities = np.array(config.up_probabilities, dtype=float)
        self.portfolios = np.array(config.portfolios, dtype=float)
        self._validate_config()
        self.n_states = len(self.grid)  # 不含两个终止状态
        self.n_actions = len(self.portfolios)
        self.low_state = self.n_states
        self.high_state = self.n_states + 1
        self.initial_state = self.state_index(config.initial_wealth)
        self.costs = self.portfolios.sum(axis=1)
        self.feasible = self.costs[None, :] <= self.grid[:, None]
        # 均匀抽取此数组的一行即可实现 exploring starts。
        self.feasible_pairs = np.argwhere(self.feasible)

        means, variances = self.portfolio_moments()
        available = self.feasible_actions(self.initial_state)
        if not any(means[a] > means[b] and variances[a] > variances[b]
                   for a in available for b in available):
            raise ValueError("x0 处需要预期收益更高且方差更高的一对可行组合")
        if not self._high_is_reachable():
            raise ValueError("没有可行策略能从 x0 到达 High")
        # 防止参数在环境建立后意外变化。
        for array in (self.grid, self.r_plus, self.r_minus, self.up_probabilities,
                      self.portfolios, self.costs, self.feasible, self.feasible_pairs):
            array.setflags(write=False)

    def _validate_config(self):
        c = self.config
        d = self.r_plus.size
        if self.r_plus.ndim != 1 or d < 10:
            raise ValueError("市场必须至少包含 10 只股票")
        if self.r_minus.shape != (d,) or self.up_probabilities.shape != (d,):
            raise ValueError("各股票参数长度必须一致")
        for values in (self.grid, self.r_plus, self.r_minus,
                       self.up_probabilities, self.portfolios):
            if not np.isfinite(values).all():
                raise ValueError("配置数组不能包含 NaN 或无穷值")
        if not (np.all(self.r_plus > 0)
                and np.all((self.r_minus > -1) & (self.r_minus < 0))):
            raise ValueError("收益率必须满足 r_plus>0 和 -1<r_minus<0")
        if not (np.all((self.up_probabilities > 0) & (self.up_probabilities < 1))
                and len(np.unique(self.up_probabilities)) == d):
            raise ValueError("上涨概率必须两两不同并处于 (0, 1)")
        if not (np.isfinite([c.low, c.initial_wealth, c.high]).all()
                and 0 < c.low < c.initial_wealth < c.high):
            raise ValueError("必须满足 0 < L < x0 < H")
        if not (self.grid.ndim == 1 and self.grid.size > 0
                and self.grid[0] == c.low and np.all(np.diff(self.grid) > 0)
                and self.grid[-1] < c.high and c.initial_wealth in self.grid):
            raise ValueError("网格必须从 L 严格递增、包含 x0 且不包含 H")
        if not (self.portfolios.ndim == 2 and self.portfolios.shape[1] == d
                and self.portfolios.shape[0] > 0 and np.all(self.portfolios >= 0)
                and np.all(self.portfolios.sum(axis=1) > 0)):
            raise ValueError("组合必须是非负、非零的 d 维金额向量")
        if len(np.unique(self.portfolios, axis=0)) != len(self.portfolios):
            raise ValueError("组合菜单不能包含重复动作")
        if (len(c.portfolio_names) != len(self.portfolios)
                or len(set(c.portfolio_names)) != len(c.portfolio_names)):
            raise ValueError("每个组合需要唯一名称")
        if self.portfolios.sum(axis=1).min() > c.low:
            raise ValueError("最低财富 L 处必须有可行组合")
        if not (np.isfinite(c.alpha) and c.alpha > 0 and 0 < c.gamma < 1):
            raise ValueError("必须满足 alpha > 0 和 0 < gamma < 1")
        if not (np.isfinite([c.value_tolerance, c.tie_tolerance]).all()
                and c.value_tolerance > 0 and c.tie_tolerance >= 0):
            raise ValueError("数值容差无效")
        if (len(c.epsilons) != 2 or not all(0 < e < 1 for e in c.epsilons)
                or c.epsilons[0] == c.epsilons[1]):
            raise ValueError("需要两个不同且处于 (0, 1) 的 epsilon")
        if (not isinstance(c.training_episodes, int) or c.training_episodes <= 0
                or len(c.checkpoints) < 3
                or any(not isinstance(n, int) or not 0 < n <= c.training_episodes
                       for n in c.checkpoints)
                or tuple(sorted(set(c.checkpoints))) != c.checkpoints):
            raise ValueError("至少需要三个递增、无重复且不超过训练预算的整数检查点")
        if (len(c.seeds) != 3 or len(set(c.seeds)) != 3
                or any(not isinstance(s, int) or s < 0 for s in c.seeds)):
            raise ValueError("需要三个不同的非负整数随机种子")

    def state_index(self, wealth: float) -> int:
        """将网格上的财富转为索引；此函数不做向下投影。"""
        index = int(np.searchsorted(self.grid, wealth))
        if index >= len(self.grid) or self.grid[index] != wealth:
            raise ValueError("财富不在网格上；投影请使用 project_wealth")
        return index

    def _check_state(self, state: int):
        if not isinstance(state, (int, np.integer)) or not 0 <= state < self.n_states + 2:
            raise ValueError("state 必须是有效的整数状态索引")

    def feasible_actions(self, state: int) -> np.ndarray:
        """返回可行动作编号；终止状态无动作。"""
        self._check_state(state)
        if state >= self.n_states:
            return np.empty(0, dtype=int)
        return np.flatnonzero(self.feasible[state])

    def utility(self, wealth):
        """按投影前财富计算奖励，支持标量和数组。"""
        return -np.expm1(-self.config.alpha * np.asarray(wealth))

    def project_wealth(self, wealth):
        """返回状态索引，支持标量和数组；向下投影，不舍入或保留零头。"""
        values = np.asarray(wealth, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("待投影财富必须为有限数值")
        indices = np.searchsorted(self.grid, values, side="right") - 1
        indices = np.where(values < self.config.low, self.low_state, indices)
        indices = np.where(values >= self.config.high, self.high_state, indices)
        return int(indices) if values.ndim == 0 else indices

    def step(self, state: int, action: int, rng: np.random.Generator) -> StepResult:
        """模拟一周，包含导致退出的最后一次奖励；终止后不能继续交易。"""
        self._check_state(state)
        if state >= self.n_states:
            raise ValueError("episode 已终止，不能继续交易")
        if (not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions
                or not self.feasible[state, action]):
            raise ValueError("当前状态下动作不可行")
        up = rng.random(len(self.r_plus)) < self.up_probabilities
        returns = np.where(up, self.r_plus, self.r_minus)
        wealth = float(self.grid[state] + self.portfolios[action] @ returns)
        next_state = self.project_wealth(wealth)
        return StepResult(next_state, float(self.utility(wealth)),
                          next_state >= self.n_states, wealth)

    def enumerate_market_outcomes(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (2**d, d) 收益率与 (2**d,) 概率，不用于 MC 训练更新。"""
        up = np.array(list(product((False, True), repeat=len(self.r_plus))))
        returns = np.where(up, self.r_plus, self.r_minus)
        probabilities = np.prod(np.where(up, self.up_probabilities,
                                        1 - self.up_probabilities), axis=1)
        return returns, probabilities

    def portfolio_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """各组合每周金额收益的均值和方差，利用股票间独立性。"""
        p = self.up_probabilities
        means = p * self.r_plus + (1 - p) * self.r_minus
        variances = p * (1 - p) * (self.r_plus - self.r_minus) ** 2
        return self.portfolios @ means, self.portfolios ** 2 @ variances

    def _high_is_reachable(self) -> bool:
        # 非负持仓下 all-up 给出每个动作的最大下一财富。
        # 财富越高，可行动作越多，最大下一财富映射单调。
        # 反复选择 all-up 下最远的下一状态，可判断是否存在上行路径。
        state = self.initial_state
        seen = set()
        gains = self.portfolios @ self.r_plus
        while state not in seen:
            seen.add(state)
            best = self.grid[state] + gains[self.feasible[state]].max()
            state = self.project_wealth(best)
            if state == self.high_state:
                return True
        return False

    def build_exact_model(self) -> ExactModel:
        """预计算期望奖励与转移；退出那一步的奖励仍包含在 rewards 中。"""
        returns, probabilities = self.enumerate_market_outcomes()
        gains = returns @ self.portfolios.T
        rewards = np.zeros((self.n_states, self.n_actions))
        transitions = np.zeros((self.n_states, self.n_actions, self.n_states))
        exits = np.zeros((self.n_states, self.n_actions, 2))
        for state, action in self.feasible_pairs:
            wealth = self.grid[state] + gains[:, action]
            rewards[state, action] = probabilities @ self.utility(wealth)
            destinations = self.project_wealth(wealth)
            masses = np.bincount(destinations, weights=probabilities,
                                 minlength=self.n_states + 2)
            transitions[state, action] = masses[:self.n_states]
            exits[state, action] = masses[self.n_states:]
        return ExactModel(rewards, transitions, exits, self.feasible.copy(), self.config.gamma)


def policy_probabilities(policy, feasible: np.ndarray) -> np.ndarray:
    """接受 (m,) 整数动作编号，或 (m, n_actions) 随机策略概率。"""
    policy = np.asarray(policy)
    m, n_actions = feasible.shape
    if policy.shape == (m,):
        if not np.issubdtype(policy.dtype, np.integer):
            raise ValueError("确定性策略必须使用整数动作编号")
        if np.any((policy < 0) | (policy >= n_actions)):
            raise ValueError("策略包含无效动作编号")
        probabilities = np.zeros((m, n_actions))
        probabilities[np.arange(m), policy] = 1.0
    elif policy.shape == (m, n_actions):
        probabilities = np.asarray(policy, dtype=float).copy()
    else:
        raise ValueError("策略形状应为 (m,) 或 (m, n_actions)")
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or np.any(probabilities[~feasible] != 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12, rtol=0)):
        raise ValueError("策略必须在可行动作上形成概率分布")
    return probabilities


def evaluate_policy(policy, model: ExactModel) -> np.ndarray:
    """求解 Bellman 线性方程，返回 (m,) 价值；终止价值隐含为零。

    支持实际 epsilon-greedy 随机策略，不自动转为确定性贪心策略。
    """
    probabilities = policy_probabilities(policy, model.feasible)
    reward = np.einsum("sa,sa->s", probabilities, model.rewards)
    transition = np.einsum("sa,sat->st", probabilities, model.transitions)
    return np.linalg.solve(np.eye(len(reward)) - model.gamma * transition, reward)

# Task algorithms and command-line entry point.
@dataclass(frozen=True)
class ValueIterationResult:
    values: np.ndarray  # 非终止状态的最终价值；终止价值隐含为零
    policy: np.ndarray  # 每个网格状态的动作编号
    initial_value_history: np.ndarray  # 包含 k=0
    max_changes: np.ndarray  # 第 k 项记录第 k+1 轮最大变化
    bellman_residual: float

    @property
    def sweeps(self) -> int:
        return len(self.max_changes)


def action_values(model: ExactModel, values: np.ndarray) -> np.ndarray:
    """Bellman 单步动作价值；不可行动作设为 -inf，避免被选中。"""
    q = model.rewards + model.gamma * np.einsum(
        'sat,t->sa', model.transitions, values,
    )
    return np.where(model.feasible, q, -np.inf)


def value_iteration(
    model: ExactModel,
    initial_state: int,
    tolerance: float = DEFAULT_CONFIG.value_tolerance,
    max_sweeps: int = 100_000,
) -> ValueIterationResult:
    """从 v_0=0 同步迭代，直到最大变化 <= tolerance。

    达到轮数保护上限仍未收敛时抛出异常，不将该结果标记为收敛。
    精确并列时选择最小动作编号；不将近似并列动作替换成较差动作。
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance 必须是有限正数')
    if not isinstance(max_sweeps, int) or max_sweeps <= 0:
        raise ValueError('max_sweeps 必须为正整数')
    n_states = model.rewards.shape[0]
    if not isinstance(initial_state, (int, np.integer)) or not 0 <= initial_state < n_states:
        raise ValueError('initial_state 必须为非终止状态索引')

    values = np.zeros(n_states, dtype=float)
    history = [0.0]
    changes = []
    for _ in range(max_sweeps):
        # 整轮从同一个旧向量计算，禁止在状态循环中原地修改 values。
        updated = action_values(model, values).max(axis=1)
        delta = float(np.max(np.abs(updated - values)))
        if not np.isfinite(updated).all():
            raise RuntimeError('价值出现非有限数值，请检查模型与可行动作')
        values = updated
        history.append(float(values[initial_state]))
        changes.append(delta)
        if delta <= tolerance:
            break
    else:
        raise RuntimeError(f'经过 {max_sweeps} 轮仍未收敛，最后最大变化为 {delta:.6g}')

    # 必须根据最终 v 重新计算 q，而不是使用最后一轮更新前的 q。
    final_q = action_values(model, values)
    policy = np.argmax(final_q, axis=1)
    residual = float(np.max(np.abs(final_q.max(axis=1) - values)))
    return ValueIterationResult(values, policy, np.array(history),
                                np.array(changes), residual)



@dataclass(frozen=True)
class PolicyIterationResult:
    values: np.ndarray
    policy: np.ndarray
    policy_history: np.ndarray  # [j, state]，从初始策略 j=0 起
    value_history: np.ndarray  # 每行是对应策略的评估值
    first_improved_policy: np.ndarray
    changed_counts: np.ndarray  # 每次评估后改进的动作数，最后一次为 0
    evaluation_residuals: np.ndarray
    bellman_residual: float

    @property
    def improvement_rounds(self) -> int:
        """实际改变策略的轮数；另有最后一次确认策略不变的评估。"""
        return len(self.policy_history) - 1


def policy_iteration(model: ExactModel, initial_policy=None,
                     tie_tolerance: float = DEFAULT_CONFIG.tie_tolerance,
                     max_rounds: int = 10_000) -> PolicyIterationResult:
    """评估采用线性方程求解；动作价值在绝对容差内并列时保留原动作。

    默认初始策略在每个状态选择最小可行编号。支持 Task 3 直接调用，
    无需读取旧结果文件，也不会进行绘图或运行 Task 1。
    """
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError('tie_tolerance 必须是有限非负数')
    if not isinstance(max_rounds, int) or max_rounds <= 0:
        raise ValueError('max_rounds 必须为正整数')
    if not model.feasible.any(axis=1).all():
        raise ValueError('每个非终止状态必须有可行动作')
    policy = (np.argmax(model.feasible, axis=1) if initial_policy is None
              else np.asarray(initial_policy).copy())
    if policy.shape != (model.rewards.shape[0],):
        raise ValueError('初始策略必须是确定性动作编号向量')
    policy_probabilities(policy, model.feasible)  # 校验动作编号与可行性
    rows = np.arange(len(policy))
    policies, values_history, changes, residuals = [], [], [], []
    first_improved = None

    for _ in range(max_rounds):
        values = evaluate_policy(policy, model)
        if not np.isfinite(values).all():
            raise RuntimeError('策略评估产生非有限数值')
        q = action_values(model, values)
        policies.append(policy.copy())
        values_history.append(values.copy())
        residuals.append(float(np.max(np.abs(q[rows, policy] - values))))

        best_actions = np.argmax(q, axis=1)
        best_values = q[rows, best_actions]
        # 不使用 np.isclose 的默认相对容差，避免价值较大时错误地认定并列。
        keep = best_values - q[rows, policy] <= tie_tolerance
        improved = np.where(keep, policy, best_actions)
        if first_improved is None:
            first_improved = improved.copy()
        changed = int(np.count_nonzero(improved != policy))
        changes.append(changed)
        if changed == 0:
            return PolicyIterationResult(
                values, policy.copy(), np.array(policies), np.array(values_history),
                first_improved, np.array(changes), np.array(residuals),
                float(np.max(np.abs(best_values - values))),
            )
        policy = improved
    raise RuntimeError(f'达到 {max_rounds} 次策略评估仍未稳定，不输出未收敛基准')


def compare_with_value_iteration(result, model, env):
    """用同一模型重新计算 VI，避免误用不同配置下的旧文件。"""
    vi = value_iteration(model, env.initial_state, env.config.value_tolerance)
    difference = float(np.max(np.abs(result.values - vi.values)))
    # VI 的停止阈值是相邻迭代差，不是最终价值误差。
    # 两种方法的残差误差界相加，并预留浮点求解误差。
    accuracy = (vi.bellman_residual + result.bellman_residual) / (1 - model.gamma) + 1e-12
    q = action_values(model, result.values)
    differing = []
    for state in np.flatnonzero(result.policy != vi.policy):
        pi_action, vi_action = int(result.policy[state]), int(vi.policy[state])
        gap = float(abs(q[state, pi_action] - q[state, vi_action]))
        differing.append({
            'state': int(state), 'wealth': float(env.grid[state]),
            'policy_iteration_action': pi_action, 'value_iteration_action': vi_action,
            'action_value_difference_under_pi_value': gap,
            'tie_within_configured_tolerance': gap <= env.config.tie_tolerance,
        })
    return {
        'vi_sweeps': vi.sweeps,
        'vi_value_at_x0': float(vi.values[env.initial_state]),
        'max_value_difference': difference,
        'comparison_accuracy': accuracy,
        'agreement_within_accuracy': difference <= accuracy,
        'differing_choices': differing,
    }


def save_results(result, env, comparison, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    c = env.config
    action = int(result.policy[env.initial_state])
    summary = {
        'improvement_rounds': result.improvement_rounds,
        'policy_evaluations': len(result.policy_history),
        'final_value_at_x0': float(result.values[env.initial_state]),
        'greedy_action_at_x0': action,
        'greedy_portfolio_name': c.portfolio_names[action],
        'greedy_portfolio_amounts': env.portfolios[action].tolist(),
        'initial_policy': 'smallest feasible action index at each state',
        'evaluation_method': 'numpy.linalg.solve, float64; no iterative evaluation tolerance',
        'max_evaluation_residual': float(result.evaluation_residuals.max()),
        'tie_tolerance': c.tie_tolerance,
        'tie_rule': 'keep current action within absolute tolerance; otherwise exact argmax',
        'bellman_residual': result.bellman_residual,
        'value_error_bound': result.bellman_residual / (1 - c.gamma),
        'terminal_values': {'Low': 0.0, 'High': 0.0},
        'task1_comparison': comparison,
        'config': {**asdict(c), 'output_dir': str(c.output_dir)},
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    with (output_dir / 'history.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['policy_round', 'value_at_x0', 'actions_changed_after_evaluation',
                         'evaluation_residual'])
        for j, values in enumerate(result.value_history):
            writer.writerow([j, values[env.initial_state], result.changed_counts[j],
                             result.evaluation_residuals[j]])
    with (output_dir / 'policy.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['state', 'wealth', 'value', 'action', 'portfolio'])
        for s, wealth in enumerate(env.grid):
            a = int(result.policy[s])
            writer.writerow([s, wealth, result.values[s], a, c.portfolio_names[a]])

    # Table 1 覆盖低、中、高财富，并确保包含 x0；不依赖具体网格步长。
    selected = np.unique(np.append(np.linspace(0, env.n_states - 1, 5, dtype=int),
                                   env.initial_state))
    with (output_dir / 'table1.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['wealth', 'initial_portfolio', 'after_first_improvement', 'final_portfolio'])
        for s in selected:
            writer.writerow([env.grid[s], c.portfolio_names[result.policy_history[0, s]],
                             c.portfolio_names[result.first_improved_policy[s]],
                             c.portfolio_names[result.policy[s]]])
    np.savez_compressed(output_dir / 'values_and_policy.npz', grid=env.grid,
                        values=result.values, policy=result.policy,
                        policy_history=result.policy_history, value_history=result.value_history,
                        first_improved_policy=result.first_improved_policy,
                        changed_counts=result.changed_counts,
                        evaluation_residuals=result.evaluation_residuals)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout='constrained')
    ax.plot(np.arange(len(result.value_history)), result.value_history[:, env.initial_state],
            color='black', marker='o', linewidth=1.6)
    ax.set(xlabel='Policy round j', ylabel=r'$v_{\pi_j}(x_0)$', title='Policy iteration')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    fig.supxlabel(
        f'Final value: {result.values[env.initial_state]:.8f} | '
        f'Portfolio: {c.portfolio_names[action]}\n'
        f'x0 = {c.initial_wealth:g} | Tie tolerance = {c.tie_tolerance:g}', fontsize=9,
    )
    fig.savefig(output_dir / 'policy_iteration.pdf')
    fig.savefig(output_dir / 'policy_iteration.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Task 2: policy iteration')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_CONFIG.output_dir / 'task2')
    args = parser.parse_args()
    env = PortfolioEnvironment(DEFAULT_CONFIG)
    model = env.build_exact_model()
    result = policy_iteration(model, tie_tolerance=env.config.tie_tolerance)
    comparison = compare_with_value_iteration(result, model, env)
    save_results(result, env, comparison, args.output_dir)
    print(f'Converged after {result.improvement_rounds} policy changes '
          f'({len(result.policy_history)} evaluations)')
    print(f'v(x0) = {result.values[env.initial_state]:.10f}')
    print(f'Portfolio: {env.config.portfolio_names[result.policy[env.initial_state]]}')
    print(f'Max difference from Task 1: {comparison["max_value_difference"]:.3e}')
    print(f'Agreement within accuracy: {comparison["agreement_within_accuracy"]}')
    print(f'Differing policy choices: {len(comparison["differing_choices"])}')
    print(f'Results: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
