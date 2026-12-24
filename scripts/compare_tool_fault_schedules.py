r"""Compare Task.faults with tau2-faults on a fixed retail call sequence.

Run with Python 3.12 and no model or API keys from the repository root:
    uv run --with websockets==15.0.1 --with tau2-faults==0.1.0 \
        python scripts/compare_tool_fault_schedules.py

The order of calls is fixed up to early stopping. A global call index cannot
be translated to a tool occurrence in advance for an arbitrary agent.
"""

import json
from collections import Counter
from multiprocessing import get_context
from typing import NamedTuple

from loguru import logger

try:
    import tau2_faults as tf
except ModuleNotFoundError as exc:
    if exc.name != "tau2_faults":
        raise
    raise SystemExit(__doc__) from exc

from tau2.data_model.message import AssistantMessage, Message, ToolCall, ToolMessage
from tau2.data_model.tasks import Task, ToolFault
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.registry import registry

ORDER = "#W5918442"
READ, WRITE = "get_order_details", "cancel_pending_order"
PLAN = (READ, WRITE) * 3
CANCEL = {"order_id": ORDER, "reason": "no longer needed"}
# Handpicked controls with clean reads and, at most, two failed writes.
# Each pair gives the same pattern under the uniform and bursty generators.
SEEDS = {
    "clean": (7, 2),
    "before": (17, 146),
    "after": (214, 172),
    "before_before": (78, 87),
    "before_after": (61, 759),
}


class Step(NamedTuple):
    name: str
    error: bool
    content: str
    status: str
    refunds: int


def project(config: tf.FaultConfig, draws: tf.Episode) -> list[ToolFault]:
    """Count every occurrence, including successful calls and intervening reads."""
    counts = Counter()
    faults = []
    for i, name in enumerate(PLAN):
        counts[name] += 1
        if draws.faulted[i]:
            lost = name == WRITE and draws.lost_roll[i] < config.lost_share
            faults.append(
                ToolFault(
                    tool_name=name,
                    nth=counts[name],
                    kind="timeout_after_commit" if lost else "timeout_before_commit",
                    message=tf.LOST_MSG if lost else tf.TRANSIENT_MSG,
                )
            )
    return faults


def run(model: str, seed: int, policy: str, native: bool) -> tuple[list[Step], str]:
    """Record public replies, actual effects and the final live database hash."""
    config = tf.FaultConfig(
        condition="baseline",
        fault_model=model,
        fault_rate=0.4,
        burst_len=4.0,
        lost_share=0.5,
        stale_rate=0.0,
    )
    draws = tf.make_schedule(config, "bridge-retail", seed)
    retail = registry.get_env_constructor("retail")
    env = retail()
    if native:
        task = Task.model_validate(
            {
                "id": "bridge-retail",
                "user_scenario": {"instructions": f"Cancel order {ORDER}."},
                "evaluation_criteria": {
                    "reward_basis": ["DB"],
                    "actions": [
                        {"action_id": "cancel", "name": WRITE, "arguments": CANCEL}
                    ],
                },
                "faults": project(config, draws),
            }
        )
        env.set_faults(task.faults)
    else:
        tf.CONFIG = config
        env._fault_episode = draws

    history: list[Message] = []
    steps = []

    def call(name: str, args: dict) -> ToolMessage:
        i = len(steps)
        if name != PLAN[i]:
            raise ValueError("Call sequence no longer matches the schedule")
        tool = ToolCall(id=f"call-{i}", name=name, arguments=args)
        reply = env.get_response(tool)
        history.extend(
            [AssistantMessage(role="assistant", content=None, tool_calls=[tool]), reply]
        )
        order = env.tools.db.orders[ORDER]
        refunds = sum(p.transaction_type == "refund" for p in order.payment_history)
        steps.append(Step(name, reply.error, reply.content, order.status, refunds))
        return reply

    for _ in range(3):
        status = json.loads(call(READ, {"order_id": ORDER}).content)["status"]
        if policy == "inspect" and status == "cancelled":
            break
        result = call(WRITE, CANCEL)
        if policy == "stop" or result.content not in (tf.TRANSIENT_MSG, tf.LOST_MSG):
            break

    final = env.get_db_hash()
    if native:
        grade = EnvironmentEvaluator.calculate_reward(
            environment_constructor=retail,
            task=task,
            full_trajectory=history,
            live_db_hash=final,
            live_user_db_hash=env.get_user_db_hash(),
        )
        if grade.db_check.db_match != (steps[-1].refunds == 1):
            raise ValueError(
                f"Live grade disagrees with refunds for {model}/{seed}/{policy}"
            )
    elif draws.calls != len(steps):
        raise ValueError("The reference injector missed a call")
    return steps, final


def collect(native: bool) -> dict:
    """Keep the reference injector's process-wide patches out of native runs."""
    logger.disable("tau2")
    if not native:
        tf.install()
    return {
        (profile, model, policy): run(model, seed, policy, native)
        for profile, seeds in SEEDS.items()
        for model, seed in zip(("uniform", "bursty"), seeds, strict=True)
        for policy in ("stop", "inspect", "ignore")
    }


def main() -> None:
    with get_context("spawn").Pool(1) as pool:
        reference = pool.apply_async(collect, (False,))
        native = collect(True)
        expected = reference.get()

    calls = 0
    for key, (steps, final) in native.items():
        profile, _, policy = key
        if (steps, final) != expected[key]:
            raise SystemExit(f"Tool trace or final database differs for {key}")

        # Guard against both engines silently running an easier schedule.
        errors = [] if profile == "clean" else profile.split("_")
        if policy == "stop":
            errors = errors[:1]
        messages = {"before": tf.TRANSIENT_MSG, "after": tf.LOST_MSG}
        expected_errors = [messages[kind] for kind in errors]
        observed_errors = [s.content for s in steps if s.error]
        redundant = policy == "ignore" and profile.endswith("after")
        if redundant:
            if steps[-1].name != WRITE or "Non-pending order" not in steps[-1].content:
                raise SystemExit(f"Expected a rejected cancellation for {key}")
            expected_errors.append(steps[-1].content)
        if observed_errors != expected_errors:
            raise SystemExit(f"Unexpected tool errors for {key}")
        committed = policy != "stop" or not profile.startswith("before")
        if steps[-1].refunds != int(committed):
            raise SystemExit(f"Unexpected refund count for {key}")
        calls += len(steps)
    print(f"Matched {calls} tool calls and {len(native)} final database states.")


if __name__ == "__main__":
    main()
