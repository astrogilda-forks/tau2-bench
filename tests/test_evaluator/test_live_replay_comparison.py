"""The live/replay comparison script counts each diagnostic separately."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "compare_live_and_replay_grading.py"
spec = importlib.util.spec_from_file_location("compare_live_and_replay", SCRIPT)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

LIVE = ("agent", "user")
REPLAY_ONLY = compare.Grade(1.0, 1.0, None, LIVE)


def live_grade(error, replayed=LIVE, rewards=(1.0, 1.0)):
    info = {"replay_divergence": error is not None or replayed != LIVE}
    info["replay_error"] = error
    return compare.Grade(*rewards, info, replayed)


def test_strict_error_with_matching_fallback_hashes():
    result = compare.diagnose(live_grade("tool response mismatch"), LIVE, REPLAY_ONLY)
    assert result == {
        "strict replay errors": True,
        "hash mismatches": False,
        "grade changes": False,
    }


def test_hash_mismatch_without_strict_error():
    result = compare.diagnose(live_grade(None, ("other", "user")), LIVE, REPLAY_ONLY)
    assert result == {
        "strict replay errors": False,
        "hash mismatches": True,
        "grade changes": False,
    }


@pytest.mark.parametrize("rewards", [(0.0, 0.0), (1.0, 0.0)])
def test_grade_change(rewards):
    result = compare.diagnose(live_grade(None, rewards=rewards), LIVE, REPLAY_ONLY)
    assert result["grade changes"]
    assert not result["strict replay errors"] and not result["hash mismatches"]


@pytest.mark.parametrize("info", [None, {}, {"replay_divergence": False}])
def test_missing_live_diagnostics(info):
    assert (
        compare.diagnose(compare.Grade(1.0, 1.0, info, LIVE), LIVE, REPLAY_ONLY) is None
    )


def test_faults_and_deduplications_are_counted_apart():
    log = [
        {"kind": "transient"},
        {"kind": "lost_response"},
        {"kind": "stale_read"},
        {"kind": "dedup"},
        {"kind": "lost_response_dedup"},
    ]
    assert compare.count_log(log) == (4, 2)


def test_unknown_log_kind_is_refused():
    with pytest.raises(ValueError, match="unknown fault log kinds"):
        compare.count_log([{"kind": "guard_withhold"}])
