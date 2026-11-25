"""A gain is adopted."""

SCENARIO = {
    "id": "planted_gain",
    "says": "A candidate that is better by 0.2 at the same cost is adopted, with every file sent twice.",
    "seed": 1,
    "truth": {
        "arms": {"old": {"quality": 0.5, "usd": 1.0, "base": True}, "new": {"quality": 0.7, "usd": 1.0,
                                                                         "parts": {"prompt": "v2"}}},
        "tasks": {"t1": -0.1, "t2": 0.0, "t3": 0.1},
    },
    "experiment": {"id": "gain-1", "goal": {"kind": "best_under_cost"}, "budget": {"runs": 120}},
    "faults": ["twice", "unasked"],
    "steps": [
        {"do": "define", "expect": {"action": "run"}},
        {"do": "loop", "expect": {"action": "stop", "verdict": "adopt", "candidate": "new", "decided": False}},
        {"do": "describe"},
        {"do": "act", "did": "adopt", "expect": {"action": "stop", "verdict": "adopt", "decided": True}},
    ],
    "holds": {"action": "stop", "verdict": "adopt", "candidate": "new", "decided": True, "runs_at_least": 12},
}
