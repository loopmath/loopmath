"""What `quiet` does to the standard streams, in every state they may be in. Each state is made in a process of its own."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import loopmath
from loopmath.plugin import load_plugins

SRC = Path(loopmath.__file__).parents[1]
STATE = """
import contextlib, os, subprocess, sys
def shape():
    out = []
    for fd in (0, 1, 2):
        try:
            out.append((os.fstat(fd).st_ino, os.get_inheritable(fd)))
        except OSError:
            out.append(None)
    return out, sorted(os.listdir('/dev/fd')), sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__
from loopmath.plugin.load import quiet
import ctypes
"""
NOISE = """
    print('python')
    os.write(1, b'descriptor\\n')
    subprocess.run([sys.executable, '-c', 'print("child")'])
"""
CHECK = """
after = shape()
with open(os.environ['SEEN'], 'w') as out:
    out.write('same' if before == after else f'{before} {after}')
"""


@pytest.fixture
def process(tmp_path):
    """Runs a script in a process of its own, where descriptors may be closed at the start. Gives its output, and what it
    found out about the state it left."""
    def run(code, closed=()):
        close = " ".join(f"{fd}>&-" for fd in closed)
        got = subprocess.run(["/bin/sh", "-c", f'exec "$@" {close}', "sh", sys.executable, "-c", STATE + code],
                             capture_output=True, text=True, timeout=120,
                             env={**os.environ, "PYTHONPATH": str(SRC), "SEEN": str(tmp_path / "seen")})
        seen = tmp_path / "seen"
        return got, seen.read_text() if seen.exists() else None

    return run


QUIET = "before = shape()\nwith quiet():" + NOISE + CHECK + "print('after')\n"
AT_RUN_TIME = {"descriptor 2 closed": "os.close(2)\n", "descriptor 1 closed": "os.close(1); sys.stdout = None\n",
               "no stream for errors": "sys.stderr = None\n",
               "nothing at all": "os.close(1); os.close(2); sys.stderr = sys.stdout = None\n"}


def test_what_is_printed_goes_to_standard_error(process):
    got, seen = process(QUIET)
    assert seen == "same" and got.stdout == "after\n"
    assert sorted(got.stderr.split()) == ["child", "descriptor", "python"]


@pytest.mark.parametrize("state", sorted(AT_RUN_TIME))
def test_a_stream_that_is_not_there_gets_nothing_and_is_not_there_after(state, process):
    got, seen = process(AT_RUN_TIME[state] + QUIET.replace("print('after')", "sys.stdout and print('after')"))
    assert got.returncode == 0, got
    assert seen == "same" and got.stdout in ("", "after\n")
    assert (got.stdout == "after\n") == (state in ("descriptor 2 closed", "no stream for errors"))
    assert sorted(got.stderr.split()) == (["child", "descriptor", "python"] if state == "descriptor 1 closed" else [])


@pytest.mark.parametrize("closed", [(2,), (1,), (1, 2), (0, 1, 2)])
def test_a_descriptor_that_is_closed_at_the_start_is_closed_after(closed, process):
    got, seen = process(QUIET.replace("print('after')", "sys.stdout and print('after')"), closed)
    assert got.returncode == 0, got
    assert seen == "same" and got.stdout == ("" if 1 in closed else "after\n")


def test_what_is_written_reaches_standard_error_when_standard_output_is_closed(process):
    got, seen = process(QUIET.replace("print('after')", "pass"), (1,))
    assert seen == "same" and sorted(got.stderr.split()) == ["child", "descriptor", "python"]


def test_a_plugin_that_closes_its_stream_closes_no_other(process):
    got, seen = process("before = shape()\nwith quiet():\n    sys.stdout.close()" + CHECK
                        + "print('after'); print('fine', file=sys.stderr)\n")
    assert (got.returncode, got.stdout, got.stderr, seen) == (0, "after\n", "fine\n", "same")


INTERRUPT = """
class Stream:
    calls = 0
    def write(self, text):
        return len(text)
    def flush(self):
        Stream.calls += 1
        if Stream.calls == 2:
            raise KeyboardInterrupt
os.set_inheritable(1, False)
sys.stdout = Stream()
before = shape()
try:
    with quiet():
        os.write(1, b'inside\\n')
except KeyboardInterrupt:
    raised = True
assert raised
os.write(1, b'after\\n')
"""


def test_an_interrupt_while_it_ends_leaves_nothing_behind(process):
    got, seen = process(INTERRUPT + CHECK)
    assert got.returncode == 0 and seen == "same" and (got.stdout, got.stderr) == ("after\n", "inside\n"), got


def test_the_descriptor_that_was_not_for_children_is_not_for_them_after(process):
    got, seen = process("os.set_inheritable(1, False)\n" + QUIET)
    assert seen == "same" and got.stdout == "after\n"


# More than one at a time.


def test_overlapping_redirections_leave_the_caller_s_streams(process):
    code = """
import threading, time
before = shape()
def part(enter, hold):
    time.sleep(enter)
    with quiet():
        time.sleep(hold)
threads = [threading.Thread(target=part, args=a) for a in ((0, .3), (.1, .5))]
for t in threads: t.start()
for t in threads: t.join()
"""
    got, seen = process(code + CHECK + "print('after')\n")
    assert (got.returncode, got.stdout, seen) == (0, "after\n", "same"), got


def test_two_threads_that_load_call_a_plugin_once(module):
    made = module("plug_slow", "import time\ncalls = []\ndef join(host):\n    calls.append(1)\n    time.sleep(.3)\n"
                               "    host.add_adapter('a', print)\n")
    hosts, out, inode = [], sys.stdout, os.fstat(1).st_ino

    def part(wait):
        time.sleep(wait)
        hosts.append(load_plugins([made]))

    threads = [threading.Thread(target=part, args=(w,)) for w in (0, .1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sys.modules["plug_slow"].calls == [1]
    assert [h.warnings for h in hosts] == [[], []] and [list(h.added) for h in hosts] == [[("adapter", "a")]] * 2
    assert sys.stdout is out and os.fstat(1).st_ino == inode


def test_the_lock_lets_a_plugin_ask_for_the_plugins(module):
    """The lock is one that the thread that holds it may take again."""
    made = module("plug_asks", "from loopmath.plugin import load_plugins\ndef join(host):\n    load_plugins([])\n"
                               "    host.add_adapter('a', print)")
    assert list(load_plugins([made]).added) == [("adapter", "a")]

