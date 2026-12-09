# Floor Pack Template

Every floor is documented the same way, so a worker moving between
floors always finds the same five files in the same shape. A floor
pack lives at `floors/<floor-name>/` and contains exactly these
files. Use this template when a new floor is created, or when an
existing floor's pack is brought up to standard.

---

## 1. `blueprint.md` — the floor's blueprint

Guidance:

- The floor's purpose in one paragraph: what it exists to produce.
- Its inputs: which conveyor belt feeds it, what crosses that belt,
  and what records the incoming assets must carry.
- Its process at the level a new worker can follow: the stages work
  moves through inside the floor, and the gate at each internal
  boundary.
- Its outputs: what it produces, in what form, and which belt carries
  each output onward.
- The machines, tools, and shared resources it uses, and the safety
  bounds that apply to them (link to the factory-wide safety
  procedure rather than restating it).
- The oversight over the floor: its lane coordinators and how routine
  quality control watches it.

## 2. `onboarding.md` — the floor's onboarding

Guidance:

- The read order inside the pack, after the factory-wide onboarding.
- The floor-specific standing rules a new worker must know before
  their first task, one line each, with links to the rule files.
- The floor's tools and how to run a first miniature job safely,
  under the job guard, end to end.
- Who the floor's lane coordinators are by role, and how assignment
  works on this floor.
- The floor's common failure modes and what a new worker does when
  they hit each one.
- A first-shift checklist for this floor.

## 3. `metrics.md` — the floor's key metrics

Guidance:

- Each metric the floor is judged by: its name in plain words, its
  exact definition (what is counted, from which primary record, over
  what period), and who owns the ledger it comes from.
- How each metric is reported: daily, weekly, or per run — and where
  the report is filed.
- Every number in this file carries its source: a founder ruling
  with its date, or a measurement. A target that has not been ruled
  is written as "not yet ruled", never filled in with a plausible
  number.
- Keep distinct counts visibly distinct: if the floor handles both
  episodes and segments (or scenes and solutions), the metrics name
  which unit each number counts, every time.

## 4. `handover.md` — the floor's handover

Guidance:

- The conveyor belts touching this floor, one section per boundary:
  what crosses, in what form, with what records attached.
- The quality gate at each boundary: what is checked, by whom or by
  which panel, and what evidence the verdict leaves.
- What happens when the gate rejects an asset: where it goes back
  to, what record the rejection leaves, and who is told.
- The receiving floor's obligations: what it must verify on arrival
  before treating an asset as usable, rather than trusting the
  sending floor's word.

## 5. `rules/` — the floor's rules

Guidance:

- One rule per file, named after its `id`, in the format described
  in the playbook map and the rule file template
  (`../../templates/rule-file-template.md`).
- Only rules that govern this floor's decisions live here;
  factory-wide rules live in the factory's own `rules/` directory,
  not copied into the floor pack. One canonical home per rule.
- The pack is not complete until the lint passes over the floor's
  rules:

  ```
  python3 factory-playbook/tools/rule_lint.py
  ```

---

## Completeness check

A floor pack is complete when:

- [ ] All five parts exist and follow the guidance above.
- [ ] Every link inside the pack resolves inside the playbook.
- [ ] Every number carries its source, or is marked "not yet ruled".
- [ ] No file names a person, a private path, or a private
      identifier; people appear by role only.
- [ ] The lint passes over the floor's rules.
