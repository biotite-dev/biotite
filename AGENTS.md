# Instructions for AI agents

The contributor guide in [`doc/contribution/`](doc/contribution/) is the
reference for working on *Biotite*.
It covers the development setup (`index.rst`),
the source code (`development.rst`), the tests (`testing.rst`)
and the documentation (`documentation.rst`).
Read the pages that are relevant for your task before you start.
The instructions below add to this guide.

## Code style

- Put effort into writing code that is elegant, maintainable and easy to
  understand for humans.
- If a functionality takes considerable run time, think about how to improve its
  performance.
  However, do not regress code quality for a speedup of less than 2x.

## Documentation

- Read the
  [numpydoc style guide](https://numpydoc.readthedocs.io/en/latest/format.html)
  and adhere to it as closely as possible when writing docstrings.
- Before writing a new tutorial, understand the style of the existing ones in
  `doc/tutorial/` and conform to it.
  The same applies to the example gallery in `doc/examples/scripts/`.

## Testing

Focus on few valuable tests, which ideally check easily understandable
properties.
Do not write

- a test for a trivial change, or a test that is longer than the change itself,
- tests of third-party behavior,
- largely tautological tests, i.e. tests that reimplement the logic under test
  or mock most of it away,
- assertions on performance or implementation details.

When a test is warranted:

- When adding a new function or class, adding a `doctest` can serve as basic
  test.
- Extend an existing parametrized or property-based test before adding a new
  one.
- Property-based testing does not require `hypothesis`:
  Iterate over the existing test files or over several seeds of a random number
  generator.
- Use the files in the test data directories (`tests/*/data/`, located via
  `data_dir()` from `tests/util.py`) instead of hand-built structures.
  The `README.rst` next to the files usually describes what each of them is
  suited for.
- Every test has a docstring that says what it checks and how.
- It should be clear in assertion, why we expect the assertion to be true.

## Skills

Follow the corresponding skill in `.agents/skills/` for these tasks:

- [`add-reference`](.agents/skills/add-reference/SKILL.md):
  Cite an article that is not part of `doc/references.bib` yet.
- [`release-notes`](.agents/skills/release-notes/SKILL.md):
  Write the release notes for a new release.

If a problem with a skill appears while you follow it, e.g. an outdated command
or a missing step, tell the user about it.
