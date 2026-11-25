"""A late score moves an open answer, and does not move a decision that was taken."""

SCENARIO = {
    "id": "late_score",
    "says": "A third of the scores come late. They move the open answer. Then new is adopted, a judge reads its runs again "
            "and gives each almost nothing, and the decision stands.",
    "seed": 1,
    "truth": {
        "arms": {"old": {"quality": 0.5, "usd": 1.0, "base": True}, "new": {"quality": 0.75, "usd": 1.0}},
        "tasks": {"t1": -0.1, "t2": 0.0, "t3": 0.1},
        "late": 0.35,
    },
    "experiment": {"id": "late-1", "goal": {"kind": "best_under_cost"}, "budget": {"runs": 48}},
    "steps": [
        {"do": "define"},
        {"do": "loop", "expect": {"verdict_not": "keep"}},
        {"do": "late", "expect": {"moved": True}},
        {"do": "loop", "late": True, "expect": {"action": "stop", "verdict": "adopt", "candidate": "new"}},
        {"do": "score", "candidate": "new", "judge": "j1", "value": 0.05, "expect": {"moved": True,
                                                                                   "verdict_not": "adopt"}},
        {"do": "score", "candidate": "new", "judge": "j1", "value": 0.8, "expect": {"moved": True, "verdict": "adopt",
                                                                                  "candidate": "new"}},
        {"do": "act", "did": "adopt", "expect": {"verdict": "adopt", "candidate": "new", "decided": True}},
        {"do": "score", "candidate": "new", "judge": "j1", "value": 0.05, "expect": {
            "action": "stop", "verdict": "adopt", "candidate": "new", "decided": True}},
        {"do": "describe"},
    ],
    "holds": {"action": "stop", "verdict": "adopt", "candidate": "new", "decided": True},
}
