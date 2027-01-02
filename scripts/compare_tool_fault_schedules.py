r"""Compare Task.faults with tau2-faults on a fixed retail call sequence.

Run with Python 3.12 and no model or API keys from the repository root:
    uv run --with websockets==15.0.1 --with tau2-faults==0.1.0 \
        python scripts/compare_tool_fault_schedules.py

The order of calls is fixed up to early stopping. A global call index cannot
be translated to a tool occurrence in advance for an arbitrary agent.

Each call's tool, requestor and arguments are recorded before dispatch and
checked against a hand-written expected sequence, independent of the driver.
Two negative controls must then fail: changing the reason of the first
cancellation that times out before commit, which neither engine executes, and
moving the second write fault to the third cancellation in Task.faults only.
"""

import json
from collections import Counter
from multiprocessing import get_context
from typing import NamedTuple, Optional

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
POLICIES = ("stop", "inspect", "ignore")
# Calls each policy makes, worked out by hand from each profile's write faults
# rather than from the driver below. Reads and writes alternate.
EXPECTED_CALLS = {
    "clean": {"stop": 2, "inspect": 2, "ignore": 2},
    "before": {"stop": 2, "inspect": 4, "ignore": 4},
    "after": {"stop": 2, "inspect": 3, "ignore": 4},
    "before_before": {"stop": 2, "inspect": 6, "ignore": 6},
    "before_after": {"stop": 2, "inspect": 5, "ignore": 6},
}
ARGUMENTS = {READ: {"order_id": ORDER}, WRITE: CANCEL}
CONTROLS = ("reason", "shift")


class Step(NamedTuple):
    call: tuple[str, str, str]  # tool, requestor, arguments, before dispatch
    error: bool
    content: str
    status: str
    refunds: int


class Mismatch(Exception):
    pass


def expected_sequence(profile: str, policy: str) -> list[tuple[str, str, str]]:
    return [
        (name, "assistant", json.dumps(ARGUMENTS[name], sort_keys=True))
        for name in PLAN[: EXPECTED_CALLS[profile][policy]]
    ]


def project(
    config: tf.FaultConfig, draws: tf.Episode, shift: bool = False
) -> list[ToolFault]:
    """Count every occurrence, including successful calls and intervening reads.

    With shift, the second write fault moves to the next cancellation.
    """
    counts = Counter()
    faults = []
    write_faults = 0
    for i, name in enumerate(PLAN):
        counts[name] += 1
        if draws.faulted[i]:
            lost = name == WRITE and draws.lost_roll[i] < config.lost_share
            nth = counts[name]
            if name == WRITE:
                write_faults += 1
                nth += shift and write_faults == 2
            faults.append(
                ToolFault(
                    tool_name=name,
                    nth=nth,
                    kind="timeout_after_commit" if lost else "timeout_before_commit",
                    message=tf.LOST_MSG if lost else tf.TRANSIENT_MSG,
                )
            )
    return faults


def run(
    profile: str,
    model: str,
    seed: int,
    policy: str,
    native: bool,
    control: Optional[str],
) -> tuple[list[Step], str]:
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
                "faults": project(config, draws, shift=control == "shift"),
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
        # The first cancellation of a "before" profile times out before commit.
        if control == "reason" and profile.startswith("before") and i == 1:
            args = {**args, "reason": "ordered by mistake"}
        tool = ToolCall(id=f"call-{i}", name=name, arguments=args)
        sent = (tool.name, tool.requestor, json.dumps(tool.arguments, sort_keys=True))
        reply = env.get_response(tool)
        history.extend(
            [AssistantMessage(role="assistant", content=None, tool_calls=[tool]), reply]
        )
        order = env.tools.db.orders[ORDER]
        refunds = sum(p.transaction_type == "refund" for p in order.payment_history)
        steps.append(Step(sent, reply.error, reply.content, order.status, refunds))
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


def collect(native: bool, control: Optional[str] = None) -> dict:
    """Keep the reference injector's process-wide patches out of native runs."""
    logger.disable("tau2")
    if not native:
        tf.install()
    return {
        (profile, model, policy): run(profile, model, seed, policy, native, control)
        for profile, seeds in SEEDS.items()
        for model, seed in zip(("uniform", "bursty"), seeds, strict=True)
        for policy in POLICIES
    }


def collect_both(control: Optional[str] = None) -> tuple[dict, dict]:
    with get_context("spawn").Pool(1) as pool:
        reference = pool.apply_async(collect, (False, control))
        native = collect(True, control)
        return native, reference.get()


def check_calls(steps: list[Step], key: tuple, engine: str) -> None:
    """Compare each ordered call with the expected sequence."""
    profile, _, policy = key
    expected = expected_sequence(profile, policy)
    for i, (step, want) in enumerate(zip(steps, expected), start=1):
        if step.call != want:
            raise Mismatch(f"{engine} call {i} differs from expected for {key}")
    if len(steps) != len(expected):
        raise Mismatch(
            f"{engine} made {len(steps)} calls, expected {len(expected)}, for {key}"
        )


def compare(native: dict, expected: dict) -> int:
    """Raise Mismatch on the first difference. Returns the number of calls."""
    calls = 0
    for key, (steps, final) in native.items():
        profile, _, policy = key
        check_calls(steps, key, "Task.faults")
        check_calls(expected[key][0], key, "tau2-faults")
        if (steps, final) != expected[key]:
            raise Mismatch(f"Tool trace or final database differs for {key}")

        # Guard against both engines silently running an easier schedule.
        errors = [] if profile == "clean" else profile.split("_")
        if policy == "stop":
            errors = errors[:1]
        messages = {"before": tf.TRANSIENT_MSG, "after": tf.LOST_MSG}
        expected_errors = [messages[kind] for kind in errors]
        observed_errors = [s.content for s in steps if s.error]
        redundant = policy == "ignore" and profile.endswith("after")
        if redundant:
            if (
                steps[-1].call[0] != WRITE
                or "Non-pending order" not in steps[-1].content
            ):
                raise Mismatch(f"Expected a rejected cancellation for {key}")
            expected_errors.append(steps[-1].content)
        if observed_errors != expected_errors:
            raise Mismatch(f"Unexpected tool errors for {key}")
        committed = policy != "stop" or not profile.startswith("before")
        if steps[-1].refunds != int(committed):
            raise Mismatch(f"Unexpected refund count for {key}")
        calls += len(steps)
    return calls


def check_before_after(native: dict) -> None:
    """Inspect stops at call 5 after reading cancelled; Ignore makes a sixth,
    rejected call; both end with the same database."""
    for model in ("uniform", "bursty"):
        inspect, inspect_final = native[("before_after", model, "inspect")]
        ignore, ignore_final = native[("before_after", model, "ignore")]
        last_read = json.loads(inspect[-1].content)
        if len(inspect) != 5 or inspect[-1].call[0] != READ:
            raise Mismatch(f"Inspect did not stop at call 5 ({model})")
        if last_read["status"] != "cancelled":
            raise Mismatch(f"Inspect's fifth call did not read cancelled ({model})")
        if len(ignore) != 6 or ignore[-1].call[0] != WRITE:
            raise Mismatch(f"Ignore did not make a sixth cancellation ({model})")
        if not ignore[-1].error or "Non-pending order" not in ignore[-1].content:
            raise Mismatch(f"Ignore's sixth call was not rejected ({model})")
        if inspect_final != ignore_final:
            raise Mismatch(f"Inspect and Ignore end in different states ({model})")


def main() -> None:
    native, expected = collect_both()
    try:
        calls = compare(native, expected)
        check_before_after(native)
    except Mismatch as e:
        raise SystemExit(str(e)) from e
    print(f"Matched {calls} tool calls and {len(native)} final database states.")
    print("Before/after: Inspect stops at call 5, Ignore's sixth call is rejected.")

    for control in CONTROLS:
        native, expected = collect_both(control)
        try:
            compare(native, expected)
        except Mismatch as e:
            print(f"Negative control {control!r} failed as expected: {e}")
            continue
        raise SystemExit(f"Negative control {control!r} passed")


if __name__ == "__main__":
    main()
