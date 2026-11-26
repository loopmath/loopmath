"""The error study: how often a verdict is wrong, measured by simulation (plans/03-widen.md section 4.3, D4).

A made up customer (`contracts.builders`) runs experiments whose truth is planted, through an application the caller
builds, with the real policy and engine. Every look at the verdict is written down with the line out of reach; a line
is then read back on the written paths, so one set of paths gives the error of every line.

| Module | Holds |
|---|---|
| `truths` | the planted truths, by goal and family, and what each says is right |
| `record` | play one experiment and write down each look; play one as it ships, at a stated line |
| `replay` | the verdict a line gives on a written path; the counters of many paths |
| `study` | many paths in several processes, to files and back |
| `pairs` | the yardstick: today's pair test on the same runs |
| `calibrate` | the lowest line that holds a wanted error rate on a set of paths |
| `table` | the table of lines that comes out, and the line it gives an experiment |
| `size` | the size table: how often a planted gain is found, by budget |

This package imports the contracts and the carried math, and no station: the caller hands in the application.
"""
