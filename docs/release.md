# Release policy

The distribution published to the Python Package Index is named `loopmath`.
Installing it provides the Python import package `loopmath` and the `loopmath` console
command, plus `loop`, a short alias for the same command. If another `loop` is
already on the PATH, use `loopmath`.

## Version meaning

loopmath versions follow PEP 440 and use Semantic Versioning intent. A final release
has the form `MAJOR.MINOR.PATCH`. Before 1.0, a minor release may contain an
incompatible change because the public Python and command-line interfaces are
still evolving. A patch release remains backward compatible and contains fixes
only. Starting with 1.0, MAJOR changes for an incompatible public-interface
change, MINOR changes for backward-compatible functionality, and PATCH changes
for backward-compatible fixes.

A `.devN` suffix identifies an unreleased development snapshot, and `aN`, `bN`,
and `rcN` identify alpha, beta, and release-candidate builds. For example,
`0.1.0.dev0` is development work leading toward `0.1.0`; it is not the final
`0.1.0` release. Local version identifiers are not published to the public
index. The version in `pyproject.toml` and `loopmath.__version__` must always match
so package metadata and `loopmath --version` report the same value.

## When the version moves

The version changes only on an intentional release transition, not on every
merged change. Release preparation replaces the development or prerelease
suffix with the chosen final version after the release scope is frozen. After
that version is published, development advances to the next planned release
with a `.dev0` suffix. Further development snapshots increment `N` only when a
snapshot is intentionally distributed. Because an index version cannot be
replaced, any correction after publication receives a new patch version rather
than rebuilding a different artifact under an existing version.

## Release requirements

A release comes from a clean, reviewed commit. The release owner updates
`pyproject.toml` and `loopmath.__version__` together, confirms that the version is
not a development or prerelease version for a final release, and verifies that
the root `README.md` and all required package data are present. An explicitly
approved SPDX license expression must be declared in `pyproject.toml`, and the
corresponding root license file must be included in both distribution
artifacts. The full test suite must pass in the release worktree.

`scripts/release-check.sh` builds the source distribution and then the wheel
from it with `python -m build` (no isolation), requires `twine check --strict
dist/*` to pass, checks that the wheel holds every file under `src/loopmath`
but the READMEs, and installs the wheel, not the source tree or an editable
install, into a genuinely fresh virtual environment under `/tmp`. It checks
that `loopmath` imports from that environment and not from the tree. There,
from outside the tree, with a temporary home and store, these must succeed:
`loopmath --version`, `loop --version`, `loopmath --help`,
`loopmath route task-types --json`, `loopmath self skill install --target both --json`,
`loopmath self skill show`, `loopmath guide`, `loopmath guide check`,
`loopmath self doctor --json`, and the loop on the empty store:
`loopmath route workflows --json`, `loopmath prior show --json`,
`loopmath self prices --json`, the OCP checker
(`python -m loopmath.ocp.conformance`) on the OCP v0.3 examples in
`spec/examples/v0.3/`, `loopmath self refit --json`,
`loopmath experiment list --json`, `loopmath record check --json`,
`loopmath describe --json`, `loopmath ui report --out FILE`,
`loopmath ui runs --out FILE` and `loopmath self status --json`.
`loopmath score study import CHECKOUT/docs/examples/eval-recording/study --study example --allow-simulated --json`,
where `CHECKOUT` is the checkout the script runs in, must read the example study of the eval tutorial (simulated
runs), and
`loopmath score fit example --engine pymc --allow-simulated` on it must fail
and name the missing `loopmath[bayes]` extra.
This check catches a missing console entry point or package data, including
`loopmath/prices.toml`, the skill under `loopmath/skill/skills/`, the guides under
`loopmath/skill/guides/`, the OCP schemas, the workflow catalog, the prior
bundle and the view pages.
The environment holds the wheel's declared core dependencies and nothing else:
no extra, and nothing borrowed from another environment, so these checks show
that a plain `pip install loopmath` runs the loop. The check also confirms that
the extras' packages (PyMC, PyTensor, ArviZ, Matplotlib, h5netcdf) are absent.
The check makes no network requests: every loopmath command in it runs with
`LOOPMATH_NO_UPDATE_CHECK=1`, so the daily update check stays off, and a last
step fails if an `update.json` was written. uv resolves the dependencies offline from
its cache when it can. Otherwise the build interpreter's installed copies of the
declared core dependencies, and of their own dependencies, are repacked as
wheels in a temporary folder, and pip resolves the wheel against that folder
alone (`--no-index`). The versions installed are then those copies, not the
newest on the index. The last lines say which way the dependencies came, and
`release check: all checks passed` or how many failed; the exit is 0 only when
every check passes. `--python PY` picks the interpreter that builds and
supplies the dependencies (default `$LOOPMATH_PY`, then `python3`; it needs
`build`, `twine` and the core dependencies), and `--keep` leaves the temporary
folder in place.

Both artifacts carry one fixed time and name no one. Unless `SOURCE_DATE_EPOCH`
is already set, the check sets it to the version's release date in
`CHANGELOG.md` at midnight UTC before the build, which the wheel honours. The
sdist is then rewritten with that time on every member, uid and gid 0, empty
user and group names and no PAX record but a long path, in a gzip stream with
that time and no file name; its member names, modes and bytes are unchanged.
The check fails if a gzip, tar or zip header in either artifact carries an
owner, a file name, a comment, an extra field or another time.

The installed package must carry the prior we fit with. Every file of the
installed `loopmath/priors/bundle/` and `loopmath/priors/benchmarks.toml` must
have the same SHA-256 as the checkout the script runs in
(`src/loopmath/priors/...`), with no file on one side only; the installed
manifest's runs per source must equal the checkout's, and each installed source
file must be the one its manifest names (SHA-256) with that many runs. The
check prints one line per file group with the runs per source, for example
`prior bundle equals the checkout PASS (sweep 700, e0 809, rq1 44, lanes 49; 6 files)`
and `benchmarks.toml equals the checkout PASS (4 benchmark entries)`.
`scripts/release-check.sh --prior-only DIR` runs this comparison alone on an
installed `loopmath` folder.

Right after an upload, `scripts/release-check.sh --online testpypi` (then
`--online pypi`) installs the published `loopmath==VERSION` into a fresh
virtual environment with pip, the network and no cache, as a user would, and
runs the same checks on it, so the real published dependency closure is what
is tested. It builds nothing. `--version X` picks the version (default: this
tree's), and `--online URL` takes any simple index. For TestPyPI the
dependencies come from PyPI. The report lists every distribution pip installed
and the hosts it came from. The prior comparison runs here too, so run the
online check from the commit that was released: from a later checkout with
another bundle it fails.

The artifacts must be built from the exact commit tagged `vMAJOR.MINOR.PATCH`,
and the tag, artifact filenames, and embedded metadata must agree. Any failed
check, dirty worktree, version mismatch, missing artifact, or unexpected file
in an artifact blocks publication. Only the release owner uploads the verified
artifacts with the owner's publishing credentials. Automation and contributors
must never upload to PyPI or TestPyPI on the owner's behalf.
