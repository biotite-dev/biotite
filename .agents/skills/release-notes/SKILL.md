---
name: release-notes
description: >-
  Write the release notes for the latest Biotite release from the pull
  requests merged since the previous release and upload them to the GitHub
  release. Use when a maintainer asks for the release notes or changelog of a
  new release.
---

# Write the release notes of a release

A maintainer creates a *GitHub* release without a description, as described in
`doc/contribution/deployment.rst`.
This skill adds the release notes to it afterwards.
All commands below use the `gh` CLI on the repository `biotite-dev/biotite`.

## Steps

1. Check whether the latest release misses its release notes.

   ```sh
   gh release view --repo biotite-dev/biotite --json tagName,body
   ```

   If `body` is not empty, tell the user and stop:
   Nothing needs to be done.
   Never overwrite existing release notes.

2. Read the notes of the 10 most recent releases with a description to learn
   their style:
   How verbose they are, which kinds of changes they include and how they are
   worded.

   ```sh
   gh release list --repo biotite-dev/biotite --limit 11
   gh release view <tag> --repo biotite-dev/biotite --json body --jq .body
   ```

3. Find the pull requests merged since the previous release.
   List the merged pull requests and keep those whose merge commit is part of
   the latest release, but not of the previous one.
   Do not filter by the merge date instead, as a release may also contain pull
   requests that were merged into another branch before the previous release.

   ```sh
   git fetch --tags https://github.com/biotite-dev/biotite.git
   git describe --tags --abbrev=0 --match 'v[0-9]*' <tag>^
   git rev-list <previous tag>..<tag> > <commit file>
   gh pr list --repo biotite-dev/biotite --state merged --limit 1000 \
     --json number,title,mergeCommit \
     --jq '.[] | "\(.mergeCommit.oid) #\(.number) \(.title)"' \
     | grep -F -f <commit file>
   ```

   Read each of these pull requests, including the linked issues if the
   description is not sufficient.

   ```sh
   gh pr view <number> --repo biotite-dev/biotite \
     --json title,body,author,files
   ```

4. Write the release notes into a Markdown file in a temporary directory
   outside of the repository, in the style learned in step 2 and the layout
   described below.
   The release notes should be digestible for a human reader, hence they are
   not a list of pull requests:

   - Omit a pull request if its change is minimal, not user-facing
     (e.g. tests, CI, refactoring) or only concerns the documentation.
   - Group closely related pull requests into a single bullet point.
   - Split a pull request into multiple bullet points if it addresses
     different things.

   Describe what changed for the user instead of repeating the title of the
   pull request.
   If the description of a pull request leaves open what changed, read its
   diff instead of guessing.

5. Present the file to the user:
   Give its path, show its content and list the omitted pull requests with a
   short reason each.
   The user may edit the file themselves or ask you for changes.
   If the user edited the file, read it again before changing or uploading it.

6. Only when the user explicitly agrees with the release notes, upload them.

   ```sh
   gh release edit <tag> --repo biotite-dev/biotite --notes-file <file>
   ```

   Report the URL of the release to the user.

## Layout

The release notes start with the heading `# Changelog #`, followed by up to
three sections in this order.
A section without entries is left out.

| Section           | Content                                                |
| ----------------- | ------------------------------------------------------ |
| `## Additions ##` | New functionality, new parameters, supported Python    |
|                   | versions and platforms, performance improvements       |
| `## Changes ##`   | Changed behavior of existing functionality, renamings, |
|                   | deprecations, removals, dropped Python versions        |
| `## Fixes ##`     | Bug fixes                                              |

Each section is a bullet point list, where a bullet point looks like this:

```markdown
- Added `structure.filter_heavy()` to filter non-hydrogen atoms. (#845)
```

- A bullet point is a single line, as *GitHub* renders line breaks in a release
  description literally.
  Hence, the limit on the line length does not apply to this file.

- A bullet point consists of one sentence that ends with a period.

- The numbers of the corresponding pull requests follow after the period in
  parentheses, e.g. `(#949)` or `(#928, #949)`.

- Functions, classes, parameters and other code are put in backticks.
  They are given with their subpackage but without the leading `biotite.`,
  e.g. `structure.io.pdbx.get_structure()`.
  The subpackage may be omitted if the same bullet point already named it.
  Functions and methods get trailing parentheses.
  A subpackage on its own is written in full, e.g. `biotite.application`.

- Names of software, file formats and technical terms are set in italics as
  in the documentation, e.g. `*MMseqs2*` or `*k-mer*`.

- The wording depends on the section:
  Additions start with `Added`.
  Changes state the new behavior in present tense or start with `Renamed`,
  `Removed` or `Deprecated`, and name the replacement of deprecated or removed
  functionality.
  Fixes start with `Fixed`, followed by the faulty behavior, not the way it
  was fixed.

- Details that do not fit into the sentence go into sub-points, which are
  indented by two spaces and have no pull request number on their own.
  Typical details are the previous behavior, a required migration or the
  individual functions of a larger addition.

  ```markdown
  - Renamed `structure.AffineTransformation` to `RigidTransformation`. (#949)
    - Transformations can be composed via `*` and inverted via unary `-`.
  ```

- If a bullet point groups pull requests that are only related by topic, the
  pull request numbers are put at the sub-points instead.
  This is the usual form for performance improvements, which also give the
  approximate speedup, if it is known.

  ```markdown
  - Improved performance of multiple functions
    - `structure.lddt()` with `symmetric=True` (~5x). (#955)
    - `structure.superimpose()`. (#935)
  ```
