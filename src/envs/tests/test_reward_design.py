import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.envs.tau_bench_interaction import (
    _compute_reasoning_quality_score,
    _compute_prm_reward,
    _count_consecutive_errors,
    _has_thinking_features,
    _check_format_compliance,
)


def _make_action(tool, params=None, param_str=None, is_error=False, extracted_entities=None, content=""):
    return {
        "tool": tool,
        "parameters": params or {},
        "param_str": param_str or ("{}" if not params else str(sorted(params.items()))),
        "is_error": is_error,
        "extracted_entities": extracted_entities or {},
        "content": content,
    }


def test_empty_history():
    assert _compute_reasoning_quality_score([]) == 0.0


def test_placeholder_write():
    # placeholder write(-0.05)
    history = [_make_action("book_reservation", params={"reservation_id": "my_trip"})]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.05)) < 1e-6


def test_placeholder_read():
    # placeholder read(-0.03) + first-read(+0.01) = -0.02
    history = [_make_action("get_reservation_details", params={"reservation_id": "previous_reservation"})]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.02)) < 1e-6


def test_no_placeholder_valid_id():
    # first-read(+0.01)
    history = [_make_action("get_reservation_details", params={"reservation_id": "ABC123"})]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.01) < 1e-6


def test_redundancy_same_tool_params():
    # step0: first-read(+0.01) = +0.01
    # step1: redundancy(-0.03) = -0.03
    # mean = -0.01
    history = [
        _make_action("get_user_details", params={"user_id": "john_doe_123"}, param_str='{"user_id": "john_doe_123"}'),
        _make_action("get_user_details", params={"user_id": "john_doe_123"}, param_str='{"user_id": "john_doe_123"}'),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.01)) < 1e-6


def test_error_repetition():
    # step0: placeholder read(-0.03) + first-read(+0.01) = -0.02 (error)
    # step1: placeholder read(-0.03) + error-repetition(-0.04) = -0.07
    # mean = -0.045
    history = [
        _make_action("get_reservation_details", params={"reservation_id": "BAD"}, is_error=True),
        _make_action("get_reservation_details", params={"reservation_id": "BAD"}),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.045)) < 1e-6


def test_recovery_different_tool():
    # step0: placeholder read(-0.03) + first-read(+0.01) = -0.02 (error)
    # step1: recovery(+0.05) + first-read(+0.01) = +0.06
    # mean = 0.02
    history = [
        _make_action("get_reservation_details", params={"reservation_id": "BAD"}, is_error=True),
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.02) < 1e-6


def test_escalation_premature_no_read():
    # escalation(-0.10)
    history = [_make_action("transfer_to_human_agents")]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.10)) < 1e-6


def test_escalation_late_with_read():
    # step0: first-read(+0.01) = +0.01
    # step1: escalation with read(-0.05) = -0.05
    # mean = -0.02
    history = [
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
        _make_action("transfer_to_human_agents"),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.02)) < 1e-6


def test_data_chain_write():
    # step0: first-read(+0.01) = +0.01
    # step1: data-chain-write(+0.08) = +0.08
    # mean = 0.045
    history = [
        _make_action("get_user_details", params={"user_id": "john_doe_123"},
                     extracted_entities={"reservation_id": ["ABC123"]}),
        _make_action("cancel_reservation", params={"reservation_id": "ABC123"}),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.045) < 1e-6


def test_first_read_exploration():
    # step0: first-read(+0.01) = +0.01
    # step1: first-read(+0.01) = +0.01
    # mean = 0.01
    history = [
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
        _make_action("get_reservation_details", params={"reservation_id": "ABC123"}),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.01) < 1e-6


def test_read_diversity_bonus():
    # 3 different read tools
    # per-step: each gets first-read +0.01 = +0.01
    # mean before adjustments = 0.01
    # no-reasoning penalty = -0.05, diversity bonus = +0.01
    # final = -0.03
    history = [
        _make_action("get_user_details"),
        _make_action("get_reservation_details"),
        _make_action("search_direct_flight"),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.03)) < 1e-6


def test_successful_tool_call():
    # B3 removed — no success_bonus. Only first-read(+0.01) applies.
    history = [_make_action("get_user_details", is_error=False)]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.01) < 1e-6


def test_think_valid():
    # step0: think(+0.01)
    # step1: first-read(+0.01) = +0.01
    # mean = 0.01
    history = [
        _make_action("think"),
        _make_action("get_user_details"),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.01) < 1e-6


def test_think_consecutive():
    # step0: think(+0.01)
    # step1: consecutive think -> 0
    # mean = 0.005
    history = [
        _make_action("think"),
        _make_action("think"),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.005) < 1e-6


def test_think_last_step():
    # step0: first-read(+0.01) = +0.01
    # step1: last-step think -> 0
    # mean = 0.005
    history = [
        _make_action("get_user_details"),
        _make_action("think"),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - 0.005) < 1e-6


def test_think_followed_by_placeholder():
    # step0: think followed by placeholder -> 0
    # step1: placeholder write(-0.05)
    # mean = -0.025
    history = [
        _make_action("think"),
        _make_action("book_reservation", params={"reservation_id": "my_trip"}),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.025)) < 1e-6


def test_implicit_think_no_reward():
    # implicit_think reward REMOVED in v4-optimal
    history = [_make_action("implicit_think", content="x" * 150)]
    score = _compute_reasoning_quality_score(history)
    assert score == 0.0


def test_implicit_think_long_no_reward():
    # implicit_think reward REMOVED in v4-optimal
    history = [_make_action("implicit_think", content="x" * 400)]
    score = _compute_reasoning_quality_score(history)
    assert score == 0.0


def test_no_reasoning_penalty():
    # step0: first-read(+0.01) = +0.01
    # step1: first-read(+0.01) = +0.01
    # step2: (write, no first-read) = 0.0
    # mean before penalty = 0.0067
    # no-reasoning penalty = -0.05
    # final = -0.0433
    history = [
        _make_action("get_user_details"),
        _make_action("get_reservation_details"),
        _make_action("book_reservation"),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.043333333333333335)) < 1e-6


def test_clamp_bounds():
    history = [
        _make_action("transfer_to_human_agents"),
        _make_action("transfer_to_human_agents"),
        _make_action("transfer_to_human_agents"),
        _make_action("transfer_to_human_agents"),
        _make_action("transfer_to_human_agents"),
    ]
    score = _compute_reasoning_quality_score(history)
    assert score >= -0.5


def test_length_penalty():
    # 10 identical transfer_to_human_agents (ntools=10 > 8)
    # step0: escalation(-0.10)
    # step1-9: escalation(-0.10) + redundancy(-0.03) = -0.13 each
    # mean = (-0.10 + 9*-0.13) / 10 = -0.127
    # no-reasoning penalty = -0.05
    # length penalty = -0.01 * (10-8) = -0.02
    # final = -0.197
    history = [_make_action("transfer_to_human_agents") for _ in range(10)]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.197)) < 1e-6


def test_prm_reward_v4_formula():
    state = {
        "total_reward": 1.0,
        "action_history": [
            _make_action("think"),
            _make_action("get_user_details"),
        ]
    }
    reward = _compute_prm_reward(state)
    assert reward > 1.0 and reward < 1.1


def test_task49_like_trajectory():
    history = [
        _make_action("get_reservation_details", params={"reservation_id": "MDCLVA"},
                     extracted_entities={"reservation_id": ["MDCLVA"]}),
        _make_action("cancel_reservation", params={"reservation_id": "MDCLVA"}),
        _make_action("get_reservation_details", params={"reservation_id": "previous_reservation"}),
        _make_action("get_user_details", params={"user_id": "emma_kim_9957"}),
        _make_action("get_user_details", params={"user_id": "emma_kim_9957"}),
        _make_action("get_reservation_details", params={"reservation_id": "previous_reservation"}),
    ]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.043333333333333335)) < 1e-6


# ============================================================================
# P10: Repeated failure penalty (exponential, Action Cost)
# ============================================================================

def test_consecutive_error_single():
    # 1 error → -0.1
    history = [_make_action("get_reservation_details", params={"reservation_id": "BAD"}, is_error=True)]
    score = _compute_reasoning_quality_score(history)
    assert abs(score - (-0.1)) < 1e-6, f"Expected -0.1, got {score}"

def test_consecutive_error_double():
    # 2 consecutive errors → -0.1 + -0.2 = -0.3 (mean = -0.15)
    # Plus P1 placeholder (-0.03 each × 2 = -0.06) → mean -0.03
    # Actually: step0: P1(-0.03) + P10(-0.1) = -0.13; step1: P1(-0.03) + P10(-0.2) = -0.23
    # mean = (-0.13 + -0.23) / 2 = -0.18
    history = [
        _make_action("get_reservation_details", params={"reservation_id": "BAD"}, is_error=True),
        _make_action("get_reservation_details", params={"reservation_id": "BAD"}, is_error=True),
    ]
    score = _compute_reasoning_quality_score(history)
    assert score < -0.15, f"Expected < -0.15, got {score}"

def test_consecutive_error_reset_on_success():
    # step0: error (-0.1 + P1:-0.03=-0.13), step1: success (P10 resets, 0)
    # mean = -0.065
    history = [
        _make_action("get_reservation_details", params={"reservation_id": "BAD"}, is_error=True),
        _make_action("get_reservation_details", params={"reservation_id": "ABC123"}, is_error=False),
    ]
    score = _compute_reasoning_quality_score(history)
    assert score > -0.1, f"Expected > -0.1 (reset on success), got {score}"

def test_consecutive_error_exponential_cap():
    # 5 consecutive errors: -0.1, -0.2, -0.4, -0.8, -0.8 (capped)
    errors = [
        _make_action("get_reservation_details", params={"reservation_id": "BAD"}, is_error=True)
        for _ in range(5)
    ]
    score = _compute_reasoning_quality_score(errors)
    # All errors + repeated params → very negative, should be clamped at -0.5
    assert score >= -0.5, f"Should be clamped at -0.5, got {score}"

# ============================================================================
# P11: Token length gating
# ============================================================================

def test_think_below_length_gate_no_bonus():
    # think with 10 chars → below 50 char gate → no think bonus
    history = [
        _make_action("think", content="short"),
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
    ]
    score = _compute_reasoning_quality_score(history)
    # No think bonus due to P11, only B2 first-read +0.01 → mean = 0.005
    assert abs(score - 0.005) < 1e-6, f"Expected 0.005, got {score}"

def test_think_above_length_gate_with_features():
    # think with 60 chars + logical features → gets bonus
    history = [
        _make_action("think", content="假设用户需要改签，我需要首先检查他的预订信息以确认航班状态。" * 2),
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
    ]
    score = _compute_reasoning_quality_score(history)
    # B4 think bonus +0.01 + B2 first-read +0.01 → mean = 0.01
    assert abs(score - 0.01) < 1e-6, f"Expected 0.01, got {score}"

def test_all_think_below_gate_trajectory_penalty():
    # 3 steps, all think below gate → trajectory-level P11 penalty -0.03
    history = [
        _make_action("think", content="ok"),
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
        _make_action("think", content="yes"),
    ]
    score = _compute_reasoning_quality_score(history)
    # P11 traj penalty -0.03 applies
    assert score < 0.0, f"Expected negative, got {score}"

# ============================================================================
# P12: Thinking feature gating
# ============================================================================

def test_thinking_features_hypothesis():
    assert _has_thinking_features("假设用户想要取消预订")
    assert _has_thinking_features("如果用户没有预订，那么需要告知")

def test_thinking_features_error_correction():
    assert _has_thinking_features("错误：之前的预订号不对，重新计算")
    assert _has_thinking_features("修正：用户ID应该是 john_doe_123")

def test_thinking_features_planning():
    assert _has_thinking_features("首先查询用户信息，然后检查预订详情")
    assert _has_thinking_features("第一步：获取用户详情")

def test_thinking_features_verification():
    assert _has_thinking_features("需要检查预订状态并确认航班信息")

def test_thinking_features_missing():
    assert not _has_thinking_features("ok let me check")
    assert not _has_thinking_features("calling the tool now")
    assert not _has_thinking_features("")
    assert not _has_thinking_features("12345")

def test_think_no_logical_features_no_bonus():
    # think with 60 chars but no logical features → P12 strips bonus
    history = [
        _make_action("think", content="Let me now proceed to check the user information as the next step." * 2),
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
    ]
    score = _compute_reasoning_quality_score(history)
    # P12: no logical features → think bonus 0. Only B2 +0.01 → mean = 0.005
    assert abs(score - 0.005) < 1e-6, f"Expected 0.005 (no think bonus), got {score}"

def test_reasoning_poverty_trajectory_penalty():
    # 3 steps with think but no logical features in any → P12 traj penalty -0.02
    history = [
        _make_action("think", content="Let me check the user details first before proceeding." * 2),
        _make_action("get_user_details", params={"user_id": "john_doe_123"}),
        _make_action("think", content="Now I need to look at the reservation information." * 2),
    ]
    score = _compute_reasoning_quality_score(history)
    # P12 traj penalty -0.02 should apply (no logical features in any think)
    assert score < 0.0, f"Expected negative (reasoning poverty), got {score}"

# ============================================================================
# B8: Format compliance reward
# ============================================================================

def test_format_compliance_with_tool_call():
    assert _check_format_compliance("Let me check the user details.\n\n<tool_call>\n{...}\n</tool_call>")

def test_format_compliance_pure_text():
    assert _check_format_compliance("I have completed the task. Your reservation is confirmed.")

def test_format_compliance_empty_tool_call():
    assert not _check_format_compliance("<tool_call>\n{...}\n</tool_call>")

def test_format_compliance_empty():
    assert not _check_format_compliance("")

def test_format_compliance_bonus_applied():
    # step with compliant format gets +0.005
    history = [
        _make_action("get_user_details", params={"user_id": "john_doe_123"},
                     content="Let me check the user details.\n\n<tool_call>\n{...}\n</tool_call>"),
    ]
    score = _compute_reasoning_quality_score(history)
    # B2 first-read +0.01 + B8 format +0.005 = 0.015
    assert abs(score - 0.015) < 1e-6, f"Expected 0.015, got {score}"

def test_format_compliance_no_bonus_bad_format():
    # step with empty content before tool_call → no B8 bonus
    history = [
        _make_action("get_user_details", params={"user_id": "john_doe_123"},
                     content="<tool_call>\n{...}\n</tool_call>"),
    ]
    score = _compute_reasoning_quality_score(history)
    # B2 first-read +0.01, B8=0 (bad format) → 0.01
    assert abs(score - 0.01) < 1e-6, f"Expected 0.01, got {score}"


if __name__ == "__main__":
    import traceback
    tests = [
        test_empty_history,
        test_placeholder_write,
        test_placeholder_read,
        test_no_placeholder_valid_id,
        test_redundancy_same_tool_params,
        test_error_repetition,
        test_recovery_different_tool,
        test_escalation_premature_no_read,
        test_escalation_late_with_read,
        test_data_chain_write,
        test_first_read_exploration,
        test_read_diversity_bonus,
        test_successful_tool_call,
        test_think_valid,
        test_think_consecutive,
        test_think_last_step,
        test_think_followed_by_placeholder,
        test_implicit_think_no_reward,
        test_implicit_think_long_no_reward,
        test_no_reasoning_penalty,
        test_clamp_bounds,
        test_length_penalty,
        test_prm_reward_v4_formula,
        test_task49_like_trajectory,
        # P10: Repeated failure penalty
        test_consecutive_error_single,
        test_consecutive_error_double,
        test_consecutive_error_reset_on_success,
        test_consecutive_error_exponential_cap,
        # P11: Token length gating
        test_think_below_length_gate_no_bonus,
        test_think_above_length_gate_with_features,
        test_all_think_below_gate_trajectory_penalty,
        # P12: Thinking feature gating
        test_thinking_features_hypothesis,
        test_thinking_features_error_correction,
        test_thinking_features_planning,
        test_thinking_features_verification,
        test_thinking_features_missing,
        test_think_no_logical_features_no_bonus,
        test_reasoning_poverty_trajectory_penalty,
        # B8: Format compliance reward
        test_format_compliance_with_tool_call,
        test_format_compliance_pure_text,
        test_format_compliance_empty_tool_call,
        test_format_compliance_empty,
        test_format_compliance_bonus_applied,
        test_format_compliance_no_bonus_bad_format,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL {t.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'='*50}")
    print(f"Results: {passed}/{len(tests)} passed")
    if failed:
        sys.exit(1)
