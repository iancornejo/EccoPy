# Contributing to EccoPy

## Development setup

```bash
git clone <this-repo>
cd eccopy
pip install -e ".[dev,plot]"
pytest eccopy/tests/
```

Coverage must be measured with the JIT off, or the hot loops look
untested:

```bash
NUMBA_DISABLE_JIT=1 pytest eccopy/tests/ --cov=eccopy
```

Numba-compiled functions are invisible to coverage.py, which understates
`core/texture.py` and `core/temperature.py` by roughly 55 points each.

All 998 tests should pass before and after any change (one more, the
Octave texture check in `validation/`, skips unless GNU Octave is
installed); GitHub Actions runs them on every pull request. If you add a
feature, add tests for it in `eccopy/tests/` — see the existing files
for the project's style (plain `pytest` functions, synthetic data
generated in the test file itself, no fixtures files).

## The ground-truth-first standard

This is the single most important convention in this codebase, and the
reason EccoPy exists as a faithful *port* rather than a reimplementation:

**Every fix to the classification algorithm itself (texture, detrending,
convectivity, morphology, clumping, sub-classification) must be proven
against real reference output** — the original MATLAB ECCO-V source
(`f_classBasic.m`, `f_classSub.m`, etc.) or the C++
ConvStratFinder/StormClump source, or real intermediate arrays/output
from running that reference code. Pattern-matching a fix that "looks
right", or one based on assumptions about what the algorithm *should* do
without checking the source, is not acceptable for anything on the
classification critical path — see `eccopy/core/classification.py`'s
module docstring for the kind of subtle, easy-to-miss bugs (off-by-one
indexing, wrong default border values, decomposition-vs-single-op
morphology) that this standard has caught in the past.

**Evidence hierarchy, strongest first:**
1. Direct line-by-line comparison against the real source file.
2. Array-level comparison against real reference *output* (e.g. a real
   LROSE-ECCO case's `ECCO_OUT_*.npz`, or real MATLAB intermediate
   arrays).
3. Anything else (physical reasoning, "this seems more correct") is a
   *hypothesis* to go check against (1) or (2), not a fix to merge on
   its own.

If you don't have access to the original MATLAB/C++ source or a real
reference case and want to propose a change to the classification path,
please open an issue describing what you've observed rather than a PR —
someone with source/reference access can help verify it properly.

**This standard does NOT apply** to code that doesn't affect
classification numerics: the `eccopy.stats` module, plotting/colormaps,
packaging, documentation, and the debug/intermediate-output machinery
(`return_intermediates`, `core.debug`) are all validated against the
*production code they're derived from* (e.g. "does this debug function's
texture output exactly match the production texture function's output"),
not against an external MATLAB/C++ reference — normal software-engineering
testing practices apply there.

## Honest validation accounting

If you add support for a new configuration (e.g. a new parameter
combination, a new module code path), please update the "Validation
status" section of `README.md` to say plainly whether it's been checked
against real reference output, and at what agreement level — don't leave
new code paths silently implied to be validated when they haven't been.
This project's credibility rests on that section being accurate, not
optimistic.

## Code style

- No enforced formatter/linter currently — match the surrounding code's
  style (docstrings on every public function, type hints on parameters,
  dataclasses for `Result*` objects).
- Numba-accelerated cores (`@njit` functions) should stay small,
  self-contained, and have a plain-Python or already-validated debug
  equivalent that can be cross-checked against them (see
  `eccopy/tests/test_numba_cross_validation.py` and
  `test_debug.py` for the pattern).
- The 2-D texture stage (`refl_texture_2d`, used by `eccopy2d_h` and
  `eccopy3d`) must reproduce the frozen EccoPy 1.0.1 driver in
  `eccopy/tests/_reference_impls/refl_texture_2d_v1_0_1.py` bit for bit,
  in both kernel modes. A performance change there that cannot meet that
  bar is a change to the algorithm, and falls under the ground-truth-first
  standard above.
- Prefer adding a new function over modifying a validated one in place
  when the new behavior is opt-in/debug-only — see
  `core/texture.py`'s `_sliding_texture_core_with_fit` next to
  `_sliding_texture_core` for the convention: the hot, validated path
  is never touched by an unrelated feature addition.

## Running the full test suite, including the slower packaging check

```bash
pytest eccopy/tests/ -q                 # fast, ~10-15s, run this normally
pytest eccopy/tests/ -q -m slow         # includes building a real wheel; slower
```

GitHub Actions runs the fast suite on Python 3.10 to 3.13 for every pull
request and push to `main`, and the slow tests (the wheel build and every
example end to end) on Python 3.12; see `.github/workflows/tests.yml`.

## Benchmarks

```bash
python benchmarks/run_benchmarks.py           # every module, standard synthetic cases
python benchmarks/run_benchmarks.py 3d        # just the 3-D cases
```

prints a table of run time and peak memory per case, each measured in its
own process after Numba is warmed up. The cases are fixed and seeded, so a
CHANGELOG entry that quotes speed or memory can say which case it used and
anyone can rerun it on the same machine.

## Documentation site and type checks

```bash
pip install -e ".[docs]"
mkdocs serve                  # the site at http://127.0.0.1:8000, rebuilt on save
python -m mypy                # settings in pyproject.toml; CI runs this too
```

The site (`mkdocs.yml`, `docs/`) is the README, an API reference built
from the docstrings and the CHANGELOG. `.github/workflows/docs.yml`
publishes it with GitHub Pages on every push to `main`.
Its look is Ian's "Art glass" design: `docs/assets/stylesheets/artglass.css`
starts with a verbatim copy of `src/styles/tokens.css` from
iancornejo.github.io and precip-science, so a change there should be copied
here too.

## Validation harnesses

`validation/README.md` lists what each module has been checked against
and holds the scripts for the checks still to run with MATLAB or LROSE
(`eccopy1d` classification, `eccopy2d_h`).
