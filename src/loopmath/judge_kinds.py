"""Scripted judges use program in the log and command in study and OCP documents."""

SCORE_BY = {"model": "model", "person": "person", "command": "program"}
STUDY_KIND = {by: kind for kind, by in SCORE_BY.items()}
INPUT_KINDS = (*STUDY_KIND, "command")
ALIAS_NOTE = '"command" is an alias for "program"'
