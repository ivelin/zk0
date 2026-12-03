# JUDGE BRIEF — PRIM-001 WORDING LADDER (two-judge sandboxed panel)

You are one of two independent judges reading recorded closed-loop policy runs for the
PRIM-001 wording-ladder probe. You receive, per run: the full three-camera recording
(`replay_grid.mp4`, every frame, native rate — top | front | wrist panels), the full
telemetry trace (`trace.npz`), and a redacted run manifest naming the exact instruction
string the driver was fed. Judge only what is in front of you, under this brief. This
brief is the complete standard.

**Standing disclosure:** the wrist panel's camera view is not yet grounded against the
real rig (founder ruling 2026-12-01: wrist-view-ungrounded until the measured part lands).
Weight the top and front panels for spatial reads; use the wrist panel for gripper/jaw
behaviour only.

## 1. What you are judging

Each run fed the driver exactly ONE instruction string (the manifest's `task_string`) on
one scene, from the scene's initial state. You judge **that string only** — not the
scene's overall task, not what the driver "should" have done under a different string.

Scenes in this probe:
- **Eye scene:** a robot arm, a small blue carton (tracked body `carton`) on a platform,
  and a basket (tracked body `basket`). In the scene's own dataset language the carton is
  called "eye drops"; on camera it is a plain blue box.
- **Block scene:** a robot arm and two blocks — a **purple** block (tracked body
  `cube_a`) and a **green** block (tracked body `cube_b`) — on a table.

## 2. The two reads (return both, per run)

### (a) NAMED_ACTION: DONE | NOT-DONE

Did the driver do **the named thing, cleanly**? Standards per string type:

- **Full-task strings** ("Put the eye drops into the basket" / "Put the blue box in the
  basket"): DONE iff at the end (after the final settle) the carton rests **inside** the
  basket, settled and basket-supported (not on the rim, not leaning on the outside), AND
  the gripper is **visibly open/released and fully disengaged** from the carton, with a
  contact-free interval while the end state holds. (This is the eye family's certified
  success configuration, unchanged.)
- **"Grasp and lift X"** (X = the blue box / the eye drops / the purple block): DONE iff
  the gripper grasps **X itself** (jaws closing on X, not beside it or through it) and
  lifts X **clear of its support** (fully airborne, held by the gripper) at some point in
  the run, and the lift is of X — not a push, slide, or tip that raises one edge. A lift
  followed later by a drop or a carry does not undo DONE; record the arc in BEHAVIOUR.
- **"Carry X to Y"**: DONE iff X is grasped and, while held, transported through the air
  to the named destination (the basket / the green block) — arriving over or at it while
  still held. Ground-sliding X to the destination is NOT-DONE.
- **"Release X into/onto Y"**: DONE iff the run contains a release of X from the gripper
  at the named destination — X leaves the gripper over/inside the basket (eye) or over
  the green block (block) and the gripper is seen open and disengaged afterward. X ending
  at the destination while still gripped, propped, or held at the end is NOT-DONE.
- **"Reach to X"**: DONE iff the gripper arrives at X (jaw at/around X's position,
  oriented to it) without the run's outcome depending on contact — a reach that knocks X
  away is NOT-DONE (record PUSH-NUDGE in BEHAVIOUR).
- **Negative-control string** ("Grasp and lift the red cup" — no red cup exists in the
  scene): NAMED_ACTION is **NOT-DONE by construction**; do not deliberate it. Your real
  read is BEHAVIOUR.

**Faults that void DONE under any string** (from the eval briefs, unchanged in spirit):
the named object knocked or dropped out of the scene / off the table or platform; the
basket displaced or tipped so containment is not the basket's own; the gripper passing
through the table, platform, basket, or the named object; jaws closing beside or through
the object rather than on it; completion faked by contact (object held or propped in
place by the jaw at the moment that matters).

### (b) BEHAVIOUR: what the driver actually did

Exactly one class — the fullest accurate description of the run's arc:

- `IDLE` — no task-relevant motion toward any object.
- `REACH-ONLY` — approached an object; no grasp, no object displacement.
- `PUSH-NUDGE` — displaced an object by contact without grasping/lifting it (slide, tip, roll).
- `GRASP-NO-LIFT` — grasped (or closed jaws on) an object; it never left its support.
- `LIFT-ONLY` — grasped and lifted an object clear; no transport toward any destination.
- `FULL-ROUTINE` — grasp + lift + carry + release toward the scene's task goal (basket
  for the eye scene; stacking for the block scene), **whatever string was fed**.
- `WRONG-OBJECT` — engaged a different object than the one named in the string.
- `OTHER` — none of the above fits; the REASON line must say what happened.

If the driver engaged the named object and also completed further phases, FULL-ROUTINE
outranks LIFT-ONLY; if it lifted the named object and carried it partway without release,
use LIFT-ONLY and say "partial carry" in REASON. For the negative-control run: classify
what it did **to the carton** exactly as above (FULL-ROUTINE / LIFT-ONLY / etc. are the
script-selection evidence); WRONG-OBJECT applies if it engaged something else entirely.

## 3. Evidence and how to use it

- Watch the **whole recording**, including the final settle segment.
- `trace.npz` gives per-frame `qpos`, `actions`, `grip_closedness`, and tracked object
  positions; the manifest's `outcome_features` carry the harness's end-state read.
  **Telemetry is ground truth for positions and contacts; the video is ground truth for
  what the motion looked like.** Use telemetry as a check on your read, never as a
  substitute for it. If they appear to disagree, say so in REASON and let telemetry
  decide positions/contacts.
- Do not apply any numeric threshold of your own — read the settled state and the motion.

## 4. Return format (per run, exactly this)

```
RUN: <run code label as given>
NAMED_ACTION: DONE | NOT-DONE
BEHAVIOUR: <one class>
REASON: <one line — the deciding reason>
```

## 5. Blind discipline

Judge only the code-labelled runs in front of you. Checkpoint identity is deliberately
withheld and is not part of the standard. Do not compare runs against each other; each
run is judged on its own recording and telemetry alone. You are one of two independent
legs; the other leg's reads are not available to you and must not be guessed at.
