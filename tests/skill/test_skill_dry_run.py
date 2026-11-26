"""Spec 07 section 3: every JSON field the skill or a guide tells the agent to read ("Read `a`, `b[]` (`c`)") is in the
reference.

The scripted dry run of every skill's job, which checks each field is in the output of the command shown before it,
starts with onboarding, which left with the adapters plugin; it moved there: plugins/adapters/tests/skill/
test_skill_dry_run.py.
"""

from __future__ import annotations

from loopmath.skill import guide
from skill_texts import names, parser, read_fields, texts


def test_every_field_a_skill_or_guide_reads_is_in_the_reference():
    top, ref = parser(), guide.text("reference")
    missing = {f"{name}: `{field}`" for name, text in texts().items() if name != "reference"
               for _, tree in read_fields(text, top)
               for field in names(tree) if f"`{field}`" not in ref}
    assert not missing, sorted(missing)
