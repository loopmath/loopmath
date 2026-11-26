"""`loopmath guide [TOPIC]` of the command line of 0.5: the topics, one topic's text, in text and with `--json`, and a
topic that is not there. The topics are packaged files, one for each thing a customer wants (plans/03-widen.md
section 4.4), beside the old command line's topics until it goes."""

from __future__ import annotations

import json
from importlib import resources

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.skill import guide

WANTS = ("check", "frontier", "improve", "late-scores", "judges", "live", "pipeline", "from-scores", "upgrade", "files")


@pytest.fixture
def lm(tmp_path, capsys):
    app = build(home=tmp_path / "home")

    def run(*argv: str) -> tuple[int, str, str]:
        capsys.readouterr()
        try:
            code = cmd.main(list(argv), app)
        except SystemExit as exc:
            code = exc.code
        out = capsys.readouterr()
        return code, out.out, out.err

    return run


def test_there_is_one_topic_for_each_thing_a_customer_wants_and_each_is_packaged():
    assert tuple(guide.GUIDES) == WANTS
    folder = resources.files("loopmath.skill").joinpath("guides")
    for topic in WANTS:
        assert folder.joinpath(f"{topic}.md").is_file(), topic
        assert guide.guide_text(topic).startswith("# "), topic
    assert not set(guide.GUIDES) & set(guide.TOPICS), "a new topic would take an old topic's file"


def test_the_listing_names_every_topic_in_order_with_when_to_read_it(lm):
    code, out, err = lm("guide")
    assert (code, err) == (0, "")
    assert out == guide.guide_listing()
    rows = [line.split()[0] for line in out.splitlines() if line.startswith("  ")]
    assert rows == list(WANTS)
    assert out.rstrip().endswith("Run `loopmath guide <topic>` and follow it.")


def test_the_listing_as_json(lm):
    code, out, _ = lm("guide", "--json")
    got = json.loads(out)
    assert code == 0 and got["schema"] == "loopmath.guide/1"
    assert [t["name"] for t in got["topics"]] == list(WANTS)
    assert all(t["when"] == guide.GUIDES[t["name"]] for t in got["topics"])


@pytest.mark.parametrize("topic", WANTS)
def test_a_topic_prints_its_text_and_as_json_the_same_text(lm, topic):
    code, out, err = lm("guide", topic)
    assert (code, err, out) == (0, "", guide.guide_text(topic))
    code, out, _ = lm("guide", topic, "--json")
    assert code == 0 and json.loads(out) == {"schema": "loopmath.guide/1", "topic": topic,
                                             "text": guide.guide_text(topic)}


def test_a_topic_that_is_not_there_names_the_topics(lm):
    code, out, err = lm("guide", "onboard")
    assert code == 2 and out == ""
    assert "there is no guide 'onboard'" in err and "the topics are check, frontier," in err
    code, out, _ = lm("guide", "onboard", "--json")
    assert code == 2 and "onboard" in out


def test_the_guide_writes_nothing(tmp_path, lm):
    lm("guide")
    lm("guide", "check")
    log = tmp_path / "home" / "log"
    assert not log.exists() or not any(log.iterdir())


def test_each_topic_but_upgrade_sends_members_to_files_and_never_to_help():
    for topic in WANTS:
        text = guide.guide_text(topic)
        if topic not in ("files", "upgrade"):
            assert "`loopmath guide files`" in text, topic
            assert "Do not run `--help`" in text, topic
