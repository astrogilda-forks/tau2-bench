"""Compare live-state DB grading with replay grading under injected tool faults.

Each episode runs a task's reference actions through a fault layer, retrying a
failed call up to twice, then grades the same trajectory three ways:

  fault-aware replay  no live hash; replay uses the tau2-faults plug-in, which
                      knows whether each faulted write committed
  live                live database hashes, with the plug-in's replay
  live, plain replay  live database hashes, with tau2's own replay

All three should give the same DB and total reward. The script also counts the
episodes where replay ends in a different state from the live run
(``replay_divergence``), and exits with status 1 if any reward differs.

No models or API keys. The fault layer is an optional package, not a tau2
dependency:

  uv run --with tau2-faults==0.1.0 python scripts/compare_live_and_replay_grading.py
"""

import argparse
import sys
from collections import Counter

from loguru import logger

from tau2.data_model.message import AssistantMessage, Message, ToolCall
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.registry import registry

try:
    import tau2_faults
except ImportError:
    sys.exit("This script needs the fault layer: pip install tau2-faults==0.1.0")

PLAIN_SET_STATE = Environment.set_state
tau2_faults.install()
FAULT_AWARE_SET_STATE = Environment.set_state

DOMAINS = ("airline", "retail")
FAULT_MODELS = ("uniform", "bursty")
RETRIES = 2


def load_tasks(domain: str, limit: int) -> list[Task]:
    """The first tasks in the domain that have reference actions."""
    tasks = registry.get_tasks_loader(domain)()
    return [
        t for t in tasks if t.evaluation_criteria and t.evaluation_criteria.actions
    ][:limit]


def run_episode(
    domain: str, task: Task, config: "tau2_faults.FaultConfig", seed: int
) -> tuple[Environment, list[Message], list[dict]]:
    """Run the reference actions with faults. Returns the live environment,
    the trajectory and the log of injected faults."""
    tau2_faults.CONFIG = config
    env = registry.get_env_constructor(domain)()
    if task.initial_state is not None:
        env.set_state(
            task.initial_state.initialization_data,
            task.initial_state.initialization_actions,
            task.initial_state.message_history or [],
        )
    episode = tau2_faults.make_schedule(config, task.id, seed)
    token = tau2_faults._EPISODE.set(episode)
    trajectory: list[Message] = []
    calls = 0
    try:
        for action in task.evaluation_criteria.actions:
            for _ in range(RETRIES + 1):
                calls += 1
                call = ToolCall(
                    id=f"call_{calls}",
                    name=action.name,
                    arguments=action.arguments,
                    requestor="assistant",
                )
                result = env.get_response(call)
                trajectory += [
                    AssistantMessage(role="assistant", tool_calls=[call]),
                    result,
                ]
                if not result.error:
                    break
    finally:
        tau2_faults._EPISODE.reset(token)
    return env, trajectory, episode.log


def grade(
    domain: str,
    task: Task,
    trajectory: list[Message],
    live_hashes: tuple[str | None, str | None] = (None, None),
    plain_replay: bool = False,
) -> tuple[tuple[float | None, float], bool]:
    """Returns ((DB reward, total reward), whether replay diverged)."""
    Environment.set_state = PLAIN_SET_STATE if plain_replay else FAULT_AWARE_SET_STATE
    try:
        info = EnvironmentEvaluator.calculate_reward(
            registry.get_env_constructor(domain),
            task,
            trajectory,
            live_db_hash=live_hashes[0],
            live_user_db_hash=live_hashes[1],
        )
    finally:
        Environment.set_state = FAULT_AWARE_SET_STATE
    db_reward = info.db_check.db_reward if info.db_check else None
    diverged = bool((info.info or {}).get("replay_divergence"))
    return (db_reward, info.reward), diverged


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--num-tasks", type=int, default=25, help="tasks per domain")
    parser.add_argument("--seeds", type=int, default=3, help="seeds per condition")
    parser.add_argument("--fault-rate", type=float, default=0.4)
    args = parser.parse_args()
    logger.remove()

    counts: Counter[str] = Counter()
    mismatches = []
    for domain in DOMAINS:
        for task in load_tasks(domain, args.num_tasks):
            for condition in tau2_faults.CONDITIONS:
                for model in FAULT_MODELS:
                    # Mean burst 4 calls; half of faulted writes commit and
                    # lose their reply; 30% of faulted reads are stale.
                    config = tau2_faults.FaultConfig(
                        condition, args.fault_rate, model, 4.0, 0.5, 0.3
                    )
                    for seed in range(1, args.seeds + 1):
                        env, trajectory, log = run_episode(domain, task, config, seed)
                        live = (env.get_db_hash(), env.get_user_db_hash())
                        replay, _ = grade(domain, task, trajectory)
                        graded, diverged = grade(domain, task, trajectory, live)
                        plain, plain_diverged = grade(
                            domain, task, trajectory, live, plain_replay=True
                        )
                        counts["episodes"] += 1
                        counts["with faults"] += bool(log)
                        counts["reward below 1"] += graded[1] < 1
                        counts["divergent, fault-aware replay"] += diverged
                        counts["divergent, plain replay"] += plain_diverged
                        if not replay == graded == plain:
                            mismatches.append(
                                (domain, task.id, condition, model, seed)
                                + (replay, graded, plain)
                            )

    counts["reward mismatches"] = len(mismatches)
    for name, count in counts.items():
        print(f"{name:30s} {count:5d}")
    for mismatch in mismatches[:20]:
        print("MISMATCH", *mismatch)
    return 1 if mismatches or not counts["with faults"] else 0


if __name__ == "__main__":
    sys.exit(main())
