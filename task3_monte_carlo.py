"""Task 3: standalone submission script.

Run: python task3_monte_carlo.py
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
def action_values(model: ExactModel, values: np.ndarray) -> np.ndarray:
    """Bellman 单步动作价值；不可行动作设为 -inf，避免被选中。"""
    q = model.rewards + model.gamma * np.einsum(
        'sat,t->sa', model.transitions, values,
    )
    return np.where(model.feasible, q, -np.inf)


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



@dataclass(frozen=True)
class MonteCarloResult:
    name: str
    epsilon: float  # ES 用 0；起始对的探索另行处理
    seed: int
    q: np.ndarray
    counts: np.ndarray
    greedy_policy: np.ndarray
    policy: np.ndarray  # 实际策略概率，包含 epsilon 探索
    checkpoints: list[dict]
    policy_snapshots: np.ndarray
    episode_lengths: np.ndarray


def epsilon_greedy_probabilities(greedy, feasible, epsilon):
    """探索分布覆盖全部可行动作，包括贪心动作自身。"""
    if not np.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError('epsilon 必须处于 [0, 1)')
    probabilities = epsilon * feasible / feasible.sum(axis=1, keepdims=True)
    probabilities[np.arange(len(greedy)), greedy] += 1 - epsilon
    return probabilities


def generate_episode(env, greedy, rng, available, epsilon=0.0, exploring_starts=False):
    """用固定的当前策略生成完整轨迹；不截断 episode，不在途中改策略。"""
    if exploring_starts:
        state, action = map(int, env.feasible_pairs[rng.integers(len(env.feasible_pairs))])
    else:
        state, action = env.initial_state, None
    trajectory = []
    while True:
        if action is None:
            if epsilon > 0 and rng.random() < epsilon:
                actions = available[state]
                action = int(actions[rng.integers(len(actions))])
            else:
                action = int(greedy[state])
        outcome = env.step(state, action, rng)
        trajectory.append((state, action, outcome.reward))
        if outcome.terminated:
            return trajectory
        state, action = outcome.next_state, None


def first_visit_update(trajectory, q, counts, gamma):
    """逆向计算回报、正向选择首次访问；每个 (s,a) 每集最多更新一次。"""
    returns = np.empty(len(trajectory))
    total = 0.0
    for t in range(len(trajectory) - 1, -1, -1):
        total = trajectory[t][2] + gamma * total
        returns[t] = total
    seen = set()
    visited_states = set()
    for t, (state, action, _) in enumerate(trajectory):
        visited_states.add(state)
        pair = (state, action)
        if pair in seen:
            continue
        seen.add(pair)
        counts[state, action] += 1
        q[state, action] += (returns[t] - q[state, action]) / counts[state, action]
    return sorted(visited_states)


def train_control(env, model, benchmark_value, *, name, seed, epsilon=0.0,
                  exploring_starts=False, progress=True):
    """每组独立 q0=0；精确模型仅用于冻结策略后的检查点评估。"""
    if exploring_starts and epsilon != 0:
        raise ValueError('Exploring starts 首个动作后必须遵循确定性策略')
    if not exploring_starts and not 0 < epsilon < 1:
        raise ValueError('On-policy 控制需要固定的 0 < epsilon < 1')
    rng = np.random.default_rng(seed)
    q = np.zeros((env.n_states, env.n_actions))
    counts = np.zeros(q.shape, dtype=np.int64)
    available = [env.feasible_actions(s) for s in range(env.n_states)]
    greedy = np.array([actions[0] for actions in available])
    lengths = np.empty(env.config.training_episodes, dtype=np.int64)
    # 即使自定义检查点未含最终预算，也评估最终策略并保存。
    checkpoints = set(env.config.checkpoints) | {env.config.training_episodes}
    records, snapshots = [], []
    for n in range(1, env.config.training_episodes + 1):
        trajectory = generate_episode(env, greedy, rng, available, epsilon, exploring_starts)
        lengths[n - 1] = len(trajectory)
        visited = first_visit_update(trajectory, q, counts, env.config.gamma)
        # np.argmax 选最小编号的精确最大值；未访问状态保持原动作。
        greedy[visited] = np.argmax(np.where(env.feasible[visited], q[visited], -np.inf), axis=1)
        if n in checkpoints:
            policy = epsilon_greedy_probabilities(greedy, env.feasible, epsilon)
            value = float(evaluate_policy(policy, model)[env.initial_state])
            action = int(greedy[env.initial_state])
            records.append({
                'episodes': n, 'value_at_x0': value,
                'optimality_gap': float(benchmark_value - value),
                'greedy_action_at_x0': action,
                'greedy_portfolio_at_x0': env.config.portfolio_names[action],
            })
            snapshots.append(policy.copy())
            if progress:
                print(f'{name}: {n}/{env.config.training_episodes} episodes, '
                      f'gap={benchmark_value-value:.6f}, '
                      f'mean length={lengths[:n].mean():.1f}', flush=True)
    return MonteCarloResult(name, epsilon, seed, q, counts, greedy.copy(),
                           epsilon_greedy_probabilities(greedy, env.feasible, epsilon),
                           records, np.array(snapshots), lengths)


def save_run(result, env, output_dir):
    """每组训练结束立即保存，避免等待全部完成才保留结果。"""
    folder = Path(output_dir) / result.name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'checkpoints.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(result.checkpoints[0]))
        writer.writeheader()
        writer.writerows(result.checkpoints)
    with (folder / 'policy.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['state', 'wealth', 'greedy_action', 'greedy_portfolio'] +
                        [f'action_{a}_probability' for a in range(env.n_actions)])
        for s, wealth in enumerate(env.grid):
            action = int(result.greedy_policy[s])
            writer.writerow([s, wealth, action, env.config.portfolio_names[action],
                             *result.policy[s]])
    np.savez_compressed(folder / 'training.npz', grid=env.grid, feasible=env.feasible,
                        q=result.q, counts=result.counts, greedy_policy=result.greedy_policy,
                        policy=result.policy, checkpoint_episodes=[r['episodes'] for r in result.checkpoints],
                        policy_snapshots=result.policy_snapshots, episode_lengths=result.episode_lengths)
    summary = {
        'name': result.name, 'epsilon': result.epsilon, 'seed': result.seed,
        'episodes': len(result.episode_lengths),
        'mean_training_episode_length': float(result.episode_lengths.mean()),
        'max_training_episode_length': int(result.episode_lengths.max()),
        'visited_feasible_pairs': int(np.count_nonzero(result.counts[env.feasible])),
        'total_feasible_pairs': len(env.feasible_pairs),
        'initial_q': 0, 'initial_policy': 'smallest feasible action index',
        'tie_rule': 'smallest index among exact Q maximizers',
        'start_distribution': ('uniform over all feasible state-action pairs'
                               if result.epsilon == 0 else 'fixed initial wealth x0'),
        'evaluation_policy': ('deterministic greedy' if result.epsilon == 0
                              else 'actual epsilon-greedy, exploration retained'),
        'checkpoints': result.checkpoints,
        'config': {**asdict(env.config), 'output_dir': str(env.config.output_dir)},
    }
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                  allow_nan=False) + '\n', encoding='utf-8')


def save_comparison(results, benchmark, env, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    caption = ['Figure 3. Exact policy-value gaps relative to converged policy iteration.']
    for result, marker in zip(results, ('o', 's', '^')):
        label = ('Exploring starts (greedy)' if result.epsilon == 0
                 else f'epsilon-greedy ({result.epsilon:g})')
        ax.plot([r['episodes'] for r in result.checkpoints],
                [r['optimality_gap'] for r in result.checkpoints], marker=marker, label=label)
        first, last = result.checkpoints[0], result.checkpoints[-1]
        caption.append(f'{label}: greedy portfolio at x0 at n={first["episodes"]}: '
                       f'{first["greedy_portfolio_at_x0"]}; at n={last["episodes"]}: '
                       f'{last["greedy_portfolio_at_x0"]}.')
    ax.set(xlabel='Training episodes n', ylabel=r'$v^*(x_0)-v_{\pi_n}(x_0)$',
           title='First-visit Monte Carlo control')
    ax.axhline(0, color='black', linewidth=0.7, linestyle=':')
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output_dir / 'exploration_sensitivity.pdf')
    fig.savefig(output_dir / 'exploration_sensitivity.png', dpi=180)
    plt.close(fig)
    (output_dir / 'figure3_caption.txt').write_text('\n'.join(caption) + '\n', encoding='utf-8')
    np.savez_compressed(output_dir / 'benchmark.npz', grid=env.grid,
                        values=benchmark.values, policy=benchmark.policy)
    summary = {
        'benchmark_value_at_x0': float(benchmark.values[env.initial_state]),
        'benchmark_bellman_residual': benchmark.bellman_residual,
        'final_results': {r.name: r.checkpoints[-1] for r in results},
        'caption': ' '.join(caption),
        'table2_status': 'Pending fresh-episode evaluation.',
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                      allow_nan=False) + '\n', encoding='utf-8')


def evaluate_exit_outcomes(env, policy, episodes, seed):
    """冻结策略，从 x0 生成全新完整 episodes；绝不更新 Q 或策略。"""
    if not isinstance(episodes, int) or episodes < 2:
        raise ValueError('测试 episodes 必须为至少 2 的整数')
    probabilities = policy_probabilities(policy, env.feasible)
    rng = np.random.default_rng(seed)
    lengths = np.zeros(episodes, dtype=np.int64)
    terminal_states = np.empty(episodes, dtype=np.int64)
    for n in range(episodes):
        state = env.initial_state  # ES 测试也必须从 x0 开始
        while True:
            action = int(rng.choice(env.n_actions, p=probabilities[state]))
            outcome = env.step(state, action, rng)
            lengths[n] += 1  # 包括最后一次导致退出的交易
            if outcome.terminated:
                terminal_states[n] = outcome.next_state
                break
            state = outcome.next_state
    return terminal_states, lengths


def exact_exit_statistics(env, model, policy):
    """未折扣吸收链统计，仅供检查采样误差，不替代 Table 2 的新 episodes。"""
    probabilities = policy_probabilities(policy, model.feasible)
    transition = np.einsum('sa,sat->st', probabilities, model.transitions)
    exits = np.einsum('sa,sak->sk', probabilities, model.exit_probabilities)
    matrix = np.eye(env.n_states) - transition
    absorption = np.linalg.solve(matrix, exits)
    mean = np.linalg.solve(matrix, np.ones(env.n_states))
    second = np.linalg.solve(matrix, np.ones(env.n_states) + 2 * transition @ mean)
    s = env.initial_state
    return {'low_fraction': float(absorption[s, 0]),
            'high_fraction': float(absorption[s, 1]),
            'mean_weeks': float(mean[s]),
            'variance_weeks': float(max(0.0, second[s] - mean[s] ** 2))}


def generate_table2(env, output_dir, episodes=10_000, seed=16832):
    """加载最终 ES 和第一组 epsilon 策略，校验配置后生成 Table 2。"""
    if seed < 0 or seed in env.config.seeds or seed + 1 in env.config.seeds:
        raise ValueError('测试种子必须非负，且两个测试种子不能与训练种子重合')
    output_dir = Path(output_dir)
    names = ['exploring_starts', f'epsilon_{env.config.epsilons[0]:g}']
    expected_config = json.loads(json.dumps(asdict(env.config), default=str))
    model = env.build_exact_model()
    # 先验证两组输入，再运行，避免使用不同市场或不完整训练结果。
    loaded = []
    for name in names:
        folder = output_dir / name
        metadata = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
        for key, value in expected_config.items():
            if key != 'output_dir' and metadata['config'].get(key) != value:
                raise ValueError(f'{name}: 保存配置 {key} 与当前配置不一致')
        source = folder / 'training.npz'
        with np.load(source, allow_pickle=False) as data:
            if (not np.array_equal(data['grid'], env.grid)
                    or not np.array_equal(data['feasible'], env.feasible)):
                raise ValueError(f'{name}: 网格或可行动作不匹配')
            policy = policy_probabilities(data['policy'], env.feasible)
            expected = epsilon_greedy_probabilities(data['greedy_policy'], env.feasible,
                                                   metadata['epsilon'])
            if not np.allclose(policy, expected, atol=1e-14, rtol=0):
                raise ValueError(f'{name}: 实际策略与 epsilon/贪心动作不匹配')
            if (len(data['episode_lengths']) != env.config.training_episodes
                    or not np.array_equal(data['policy_snapshots'][-1], policy)):
                raise ValueError(f'{name}: 需要完整训练的最终策略')
        loaded.append((name, policy, metadata, hashlib.sha256(source.read_bytes()).hexdigest()))
    rows, diagnostics = [], []
    for index, (name, policy, metadata, source_hash) in enumerate(loaded):
        test_seed = seed + index
        print(f'Table 2: {name}, {episodes} fresh episodes, seed={test_seed}', flush=True)
        terminals, lengths = evaluate_exit_outcomes(env, policy, episodes, test_seed)
        low_count = int(np.count_nonzero(terminals == env.low_state))
        high_count = int(np.count_nonzero(terminals == env.high_state))
        if low_count + high_count != episodes:
            raise RuntimeError('存在未正常退出的 episode')
        row = {'policy': name, 'episodes': episodes, 'seed': test_seed,
               'low_fraction': low_count / episodes, 'high_fraction': high_count / episodes,
               'mean_weeks': float(lengths.mean())}
        rows.append(row)
        exact = exact_exit_statistics(env, model, policy)
        high_se = float(np.sqrt(exact['high_fraction'] * exact['low_fraction'] / episodes))
        time_se = float(np.sqrt(exact['variance_weeks'] / episodes))
        diagnostics.append({**row, 'low_count': low_count, 'high_count': high_count,
                            'max_weeks': int(lengths.max()),
                            'exact_model': exact,
                            'high_fraction_standard_error': high_se,
                            'mean_weeks_standard_error': time_se,
                            'high_fraction_error_in_standard_errors':
                                (row['high_fraction'] - exact['high_fraction']) / high_se if high_se else None,
                            'mean_weeks_error_in_standard_errors':
                                (row['mean_weeks'] - exact['mean_weeks']) / time_se if time_se else None,
                            'source_training_sha256': source_hash,
                            'training_seed': metadata['seed']})
        np.savez_compressed(output_dir / name / 'test_episodes.npz',
                            terminal_states=terminals, episode_lengths=lengths,
                            policy=policy, initial_state=env.initial_state, seed=test_seed)
        print(f'  Low={row["low_fraction"]:.4f}, High={row["high_fraction"]:.4f}, '
              f'mean weeks={row["mean_weeks"]:.4f}', flush=True)
    with (output_dir / 'table2.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = {'episodes_per_policy': episodes, 'initial_wealth': env.config.initial_wealth,
               'method': 'fresh episodes; frozen actual policies; no training updates or truncation',
               'selected_epsilon': env.config.epsilons[0], 'results': diagnostics}
    (output_dir / 'table2_summary.json').write_text(
        json.dumps(details, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    markdown = [f'# Table 2: Exit outcomes (N={episodes} per policy)', '',
                '| Policy | Fraction below L | Fraction at/above H | Mean weeks |',
                '|---|---:|---:|---:|']
    for row in rows:
        markdown.append(f'| {row["policy"]} | {row["low_fraction"]:.4f} | '
                        f'{row["high_fraction"]:.4f} | {row["mean_weeks"]:.4f} |')
    markdown.extend(['', 'Both frozen policies start at x0. The epsilon-greedy policy retains exploration.',
                     f'Independent test seeds: {seed}, {seed+1}. No Q updates or episode truncation.'])
    (output_dir / 'table2.md').write_text('\n'.join(markdown) + '\n', encoding='utf-8')
    summary_path = output_dir / 'summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        summary['table2_status'] = 'Completed: frozen policies evaluated on equal fresh episode budgets.'
        summary['table2'] = rows
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                           allow_nan=False) + '\n', encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser(description='Task 3: first-visit Monte Carlo control')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_CONFIG.output_dir / 'task3')
    parser.add_argument('--episodes', type=int, default=None,
                        help='Override training budget; uses six spaced checkpoints')
    parser.add_argument('--table2-only', action='store_true', help='Evaluate saved final policies without retraining')
    parser.add_argument('--test-episodes', type=int, default=10_000)
    parser.add_argument('--test-seed', type=int, default=16832,
                        help='ES test seed; epsilon-greedy uses the next integer')
    args = parser.parse_args()
    if args.test_episodes < 2:
        parser.error('--test-episodes must be at least 2')
    if args.test_seed < 0 or {args.test_seed, args.test_seed + 1} & set(DEFAULT_CONFIG.seeds):
        parser.error('test seeds must be nonnegative and distinct from training seeds')
    config = DEFAULT_CONFIG
    if args.episodes is not None:
        if args.episodes < 3:
            parser.error('--episodes must be at least 3')
        checkpoints = tuple(int(n) for n in np.unique(np.linspace(1, args.episodes, 6, dtype=int)))
        config = replace(config, training_episodes=args.episodes, checkpoints=checkpoints)
    env = PortfolioEnvironment(config)
    if args.table2_only:
        generate_table2(env, args.output_dir, args.test_episodes, args.test_seed)
        return
    model = env.build_exact_model()
    benchmark = policy_iteration(model, tie_tolerance=config.tie_tolerance)
    benchmark_value = float(benchmark.values[env.initial_state])
    print(f'Policy iteration benchmark v*(x0)={benchmark_value:.10f}', flush=True)
    specs = [('exploring_starts', 0.0, True)] + [
        (f'epsilon_{epsilon:g}', epsilon, False) for epsilon in config.epsilons
    ]
    results = []
    for (name, epsilon, es), seed in zip(specs, config.seeds):
        result = train_control(env, model, benchmark_value, name=name, seed=seed,
                               epsilon=epsilon, exploring_starts=es)
        save_run(result, env, args.output_dir)
        results.append(result)
    save_comparison(results, benchmark, env, args.output_dir)
    generate_table2(env, args.output_dir, args.test_episodes, args.test_seed)
    print(f'Results: {args.output_dir.resolve()}', flush=True)


if __name__ == '__main__':
    main()
