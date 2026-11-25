"""No gain is not adopted."""

SCENARIO = {
    "id": "planted_null",
    "says": "A candidate that is the same as the base is not adopted, though a line of every file is broken.",
    "seed": 1,
    "truth": {
        "arms": {"old": {"quality": 0.6, "usd": 1.0, "base": True}, "new": {"quality": 0.6, "usd": 1.0}},
        "tasks": {"t1": -0.1, "t2": 0.0, "t3": 0.1},
    },
    "experiment": {"id": "null-1", "goal": {"kind": "best_under_cost"}, "budget": {"runs": 48}},
    "faults": ["broken", "reversed"],
    "steps": [
        {"do": "define", "expect": {"action": "run"}},
        {"do": "loop", "expect": {"action": "stop", "verdict_not": "adopt"}},
        {"do": "describe"},
    ],
    "holds": {"action": "stop", "verdict_not": "adopt", "decided": False, "runs_at_least": 24},
}
