"""Compare live-state DB grading with replay grading under injected tool faults.

Each episode runs a task's reference actions through a fault layer, retrying a
failed call up to twice, then grades the same trajectory three ways:

  replay only          no live hashes; the DB check grades the state rebuilt
                       by the tau2-faults replay, which knows whether each
                       faulted write committed
  live, fault-aware    live database hashes; the consistency check replays
  check                with the tau2-faults plug-in
  live, tau2 check     live database hashes; the consistency check replays
                       with tau2's own set_state

Both live paths grade the same live hashes, so they differ only in the
consistency check, not in what decides the DB reward. For each live path the
script counts three things separately:

  strict replay errors   the strict replay raised; a lenient replay was used
  hash mismatches        the replayed state, after any fallback, differs from
                         the live state
  grade changes          the DB or environment reward differs from the
                         replay-only grade

A strict error can still end in the live state, so the first two counts are
independent. Injected faults and deduplication events are also counted
separately.

The script exits with status 1 if a live path returns no replay diagnostics,
the fault-aware check reports a strict error or hash mismatch, any reward
differs between the three grades, the replay-only grade fails, no fault was
injected, or fewer episodes ran than requested.

No models or API keys. The fault layer is an optional package, not a tau2
dependency:

  uv run --with tau2-faults==0.1.0 python scripts/compare_live_and_replay_grading.py
"""

import argparse
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

from loguru import logger

from tau2.data_model.message import AssistantMessage, Message, ToolCall
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.evaluator import evaluator_env
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.registry import registry

DOMAINS = ("airline", "retail")
FAULT_MODELS = ("uniform", "bursty")
RETRIES = 2
LIVE_PATHS = ("live, fault-aware check", "live, tau2 check")
# tau2-faults 0.1.0 log kinds. "dedup" is a deduplicated repeat write, not an
# injected fault; "lost_response_dedup" is a lost reply on a deduplicated
# write, so it counts as both.
FAULT_KINDS = {"transient", "lost_response", "lost_response_dedup", "stale_read"}
DEDUP_KINDS = {"dedup", "lost_response_dedup"}

Hashes = tuple[Optional[str], Optional[str]]


@dataclass(frozen=True)
class Grade:
    db_reward: Optional[float]
    env_reward: float
    info: Optional[dict]
    replayed_hashes: Hashes

    @property
    def rewards(self) -> tuple[Optional[float], float]:
        return self.db_reward, self.env_reward


def diagnose(grade: Grade, live: Hashes, replay_only: Grade) -> Optional[dict]:
    """Split one live grade into its three diagnostics.

    Returns None when the grade carries no replay diagnostics, which a live
    grade always should.
    """
    info = grade.info or {}
    if "replay_error" not in info or "replay_divergence" not in info:
        return None
    return {
        "strict replay errors": info["replay_error"] is not None,
        "hash mismatches": grade.replayed_hashes != live,
        "grade changes": grade.rewards != replay_only.rewards,
    }


def count_log(log: list[dict]) -> tuple[int, int]:
    """Returns (injected faults, deduplication events) in an episode log."""
    kinds = [entry["kind"] for entry in log]
    unknown = set(kinds) - FAULT_KINDS - DEDUP_KINDS
    if unknown:
        raise ValueError(f"unknown fault log kinds: {sorted(unknown)}")
    return (
        sum(kind in FAULT_KINDS for kind in kinds),
        sum(kind in DEDUP_KINDS for kind in kinds),
    )


@contextmanager
def replayed_hashes_of(captured: list[Hashes]) -> Iterator[None]:
    """Record the replayed hashes check_db compares, after any lenient fallback."""
    original = evaluator_env.check_db

    def check_db(gold_environment, predicted_environment, *args, **kwargs):
        captured.append(
            (
                predicted_environment.get_db_hash(),
                predicted_environment.get_user_db_hash(),
            )
        )
        return original(gold_environment, predicted_environment, *args, **kwargs)

    evaluator_env.check_db = check_db
    try:
        yield
    finally:
        evaluator_env.check_db = original


def load_tasks(domain: str, limit: int) -> list[Task]:
    """The first tasks in the domain that have reference actions."""
    tasks = registry.get_tasks_loader(domain)()
    return [
        t for t in tasks if t.evaluation_criteria and t.evaluation_criteria.actions
    ][:limit]


def run_episode(faults, domain: str, task: Task, config, seed: int):
    """Run the reference actions with faults. Returns the live environment,
    the trajectory and the log of fault and deduplication events."""
    faults.CONFIG = config
    env = registry.get_env_constructor(domain)()
    if task.initial_state is not None:
        env.set_state(
            task.initial_state.initialization_data,
            task.initial_state.initialization_actions,
            task.initial_state.message_history or [],
        )
    episode = faults.make_schedule(config, task.id, seed)
    token = faults._EPISODE.set(episode)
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
        faults._EPISODE.reset(token)
    return env, trajectory, episode.log


def grade(
    domain: str,
    task: Task,
    trajectory: list[Message],
    set_state,
    live: Hashes = (None, None),
) -> Grade:
    """Grade a trajectory, replaying with the given set_state."""
    captured: list[Hashes] = []
    current = Environment.set_state
    Environment.set_state = set_state
    try:
        with replayed_hashes_of(captured):
            info = EnvironmentEvaluator.calculate_reward(
                registry.get_env_constructor(domain),
                task,
                trajectory,
                live_db_hash=live[0],
                live_user_db_hash=live[1],
            )
    finally:
        Environment.set_state = current
    return Grade(
        db_reward=info.db_check.db_reward if info.db_check else None,
        env_reward=info.reward,
        info=info.info,
        replayed_hashes=captured[-1],
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--num-tasks", type=int, default=25, help="tasks per domain")
    parser.add_argument("--seeds", type=int, default=3, help="seeds per condition")
    parser.add_argument("--fault-rate", type=float, default=0.4)
    args = parser.parse_args()
    logger.remove()

    try:
        import tau2_faults
    except ImportError:
        sys.exit("This script needs the fault layer: pip install tau2-faults==0.1.0")
    tau2_set_state = Environment.set_state
    tau2_faults.install()
    fault_aware_set_state = Environment.set_state
    paths = dict(zip(LIVE_PATHS, (fault_aware_set_state, tau2_set_state)))

    expected = (
        len(DOMAINS)
        * args.num_tasks
        * len(tau2_faults.CONDITIONS)
        * len(FAULT_MODELS)
        * args.seeds
    )
    counts: Counter[str] = Counter()
    failures = []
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
                        case = (domain, task.id, condition, model, seed)
                        env, trajectory, log = run_episode(
                            tau2_faults, domain, task, config, seed
                        )
                        live = (env.get_db_hash(), env.get_user_db_hash())
                        faults, dedups = count_log(log)
                        counts["episodes"] += 1
                        counts["episodes with injected faults"] += faults > 0
                        counts["injected faults"] += faults
                        counts["deduplication events"] += dedups
                        try:
                            replay_only = grade(
                                domain, task, trajectory, fault_aware_set_state
                            )
                        except ValueError as e:
                            failures.append(("replay-only error", *case, str(e)[:80]))
                            continue
                        counts["env reward below 1"] += replay_only.env_reward < 1
                        for path, set_state in paths.items():
                            result = diagnose(
                                grade(domain, task, trajectory, set_state, live),
                                live,
                                replay_only,
                            )
                            if result is None:
                                failures.append(("missing diagnostics", path, *case))
                                continue
                            for name, hit in result.items():
                                counts[f"{path}: {name}"] += hit
                            if result["grade changes"]:
                                failures.append(("grade change", path, *case))
                            if path == LIVE_PATHS[0] and (
                                result["strict replay errors"]
                                or result["hash mismatches"]
                            ):
                                failures.append(("fault-aware divergence", *case))

    for name, count in counts.items():
        print(f"{name:50s} {count:5d}")
    if counts["episodes"] < expected:
        failures.append(("too few episodes", f"{counts['episodes']} of {expected}"))
    if not counts["injected faults"]:
        failures.append(("no injected faults",))
    print(f"{'failed checks':50s} {len(failures):5d}")
    for failure in failures[:20]:
        print("FAIL", *failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
