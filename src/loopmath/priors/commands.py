"""The handler of `loopmath prior show`: the bundle's contents and provenance from its manifest.

`prior build`, which rebuilt the bundle from our research data, left with the research plugin
(`loopmath research prior-build`, in `loopmath_research.priors.commands`)."""

from __future__ import annotations

import argparse

from ..output import EXIT_NOT_FOUND, EXIT_OK, EXIT_USER, emit_json, fail


def show(args: argparse.Namespace) -> int:
    from . import bundle_dir, manifest
    from .show import starting_prior

    data = manifest()
    if not data.get("sources"):
        return fail(f"no prior bundle at {bundle_dir()}; the research plugin builds one: "
                    "`loopmath research prior-build`", EXIT_NOT_FOUND)
    if args.json:
        emit_json("loopmath.prior.show/1", {"bundle": str(bundle_dir()), "manifest": data, "prior": starting_prior()})
        return EXIT_OK
    print(starting_prior()["line"])
    print(f"Prior bundle: {sum(e['runs'] for e in data['sources'].values())} runs from "
          f"{len(data['sources'])} sources, {data['size_bytes'] / 1e6:.2f} MB, built {data['built_at']}.")
    print(f"OCP {data['ocp']}; config ids by {data['config_id_impl']}; tariff {data['tariff']['id']} "
          f"({data['tariff']['date']}); shared form: no titles, paths, commands or free text, "
          "private repo names hashed.")
    for name, e in data["sources"].items():
        s = e["summary"]
        types = ", ".join(f"{k} {v}" for k, v in s["types"].items())
        outcomes = ", ".join(f"{k} {v}" for k, v in s["outcomes"].items())
        print(f"\n{name}: {e['runs']} runs ({types}); {outcomes}")
        gaps = [f"{s[key]} {what}" for key, what in (("cost_unknown_attempts", "attempts with unknown usage"),
                                                      ("unpriced_attempts", "attempts with no price")) if s.get(key)]
        left_out = f" (not counting {' and '.join(gaps)})" if gaps else ""
        print(f"  {s['tokens']:,} tokens, ${s['usd']:,.2f}{left_out}; converter {e['converter']}; "
              f"{e['inputs'].get('files', '?')} input files, sha256 {str(e['inputs'].get('sha256', ''))[:12]}")
        by_model = sorted(s["attempts_by_model"].items(), key=lambda kv: -kv[1])
        top = f" (top 6 of {len(by_model)})" if len(by_model) > 6 else ""
        print(f"  attempts by model{top}: {', '.join(f'{k} {v}' for k, v in by_model[:6])}")
        print(f"  validation: {e['validation']['errors']} errors, {e['validation']['warnings']} warnings "
              f"({e['validation']['checker']})")
    return EXIT_OK if not data.get("problems") else EXIT_USER
