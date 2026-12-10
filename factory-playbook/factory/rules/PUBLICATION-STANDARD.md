---
id: PUBLICATION-STANDARD
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-07 (cards and READMEs on every upload)
scope: [public uploads, dataset hub publication, code repo publication, floor-1-data-sourcing]
owner: publication lead
implementation: none
operative: Every upload updates the human-facing overviews at every level it touches, in the same pass, or the upload is incomplete.
---

## What the rule requires

- Whenever anything is uploaded to the public dataset hub or the
  code repo, the same upload updates the human-facing overviews at
  every level it touches:
  - model cards,
  - dataset cards,
  - organization cards,
  - collection cards, and
  - the main README files.
- Each overview carries a plain high-level explanation of what the
  thing is and what it is for.
- No cryptic file or directory names stand unexplained: every level
  a person navigates gets an overview that says what lives there
  and why.
- An upload whose cards and READMEs were not updated in the same
  pass is incomplete, and is reported as incomplete.

## Why

Ruled 2026-12-07. Published artifacts are the factory's public
record. A file that only its uploader can interpret is, for every
other reader, indistinguishable from clutter — and collections and
organizations accumulate exactly that clutter when each upload
updates only its own level.

Updating every touched level in the same pass keeps the public
record navigable as it grows, instead of requiring a later cleanup
that reconstructs intent from filenames.

## What compliance looks like

- The upload checklist lists every level touched and the overview
  update made at each.
- A reader arriving at any level can say what the artifact is, what
  it is for, and where its neighbours live.
- Incomplete uploads are finished or explicitly reported incomplete.

## What this rule does not do

- It does not govern what may be published; admission and
  certification rules decide that.
- It does not require rewriting overviews at levels the upload does
  not touch.
- It does not substitute a generated file listing for a plain
  explanation written for a human reader.
