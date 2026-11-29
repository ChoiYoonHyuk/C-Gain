"""Replay three archived benchmark examples from the included counts."""

import json
from pathlib import Path

from policy import gain_bound, group_bound, joint_bound_small, select_candidate


def replay_policy(case, order, alpha):
    expected = case["expected"]
    proposal = select_candidate(order, case["design_gains"], case["design_switches"])
    counts = case["verified_counts"]
    args = (counts["wins"], counts["losses"], counts["neutral"], case["target_switches"])
    bound = gain_bound(*args, case["classes"], alpha)
    deployed = proposal if bound > 0 else "retain"
    candidate_gain = expected["candidate_target_gain"]
    assert (proposal, bound, deployed) == (
        expected["proposal"], expected["separate_lower_bound"], expected["primary_action"]
    )
    print(f"{case['graph']} split {case['split']} | proposal {proposal} | "
          f"primary lower bound {bound:+d} | primary decision {deployed} | "
          f"candidate gain {candidate_gain:+d} | deployed gain {candidate_gain if bound > 0 else 0:+d}")

    if "joint_lower_bound" in expected:
        verified = case["verified_outcomes"]
        assert [verified.count(z) for z in (1, -1, 0)] == list(args[:3])
        target = case["retrospective_target_outcomes"]
        assert len(target) == case["target_switches"] and sum(target) == candidate_gain
        joint = joint_bound_small(*args, alpha)
        assert joint == expected["joint_lower_bound"]
        print(f"  Joint-inversion comparison | lower bound {joint:+d} | "
              f"realized gain {candidate_gain:+d} on {case['target_size']} targets")


def main():
    data = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    for case in data["cases"]:
        replay_policy(case, data["candidate_order"], data["alpha"])
    g = data["group_example"]
    bound = group_bound(g["target_switches"], g["incoming"], g["outgoing"], g["internal"],
                        g["minimum_wins"], g["maximum_losses"])
    assert bound == g["expected_lower_bound"]
    print(f"{g['graph']} split {g['split']} | classes {g['classes']} | group bound {bound:+d} | "
          f"realized group gain {g['actual_group_gain']:+d} | overall gain {g['actual_overall_gain']:+d}")


if __name__ == "__main__":
    main()
