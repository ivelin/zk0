# Safety, End to End

Safety in this factory covers three things at once: the shared
machines other teams depend on, the data and credentials the factory
holds, and the physical robot arm. A failure in any one of them can
destroy work, other people's work, or hardware.

## Shared machines are shared

The fleet — a shared GPU training server (DGX Spark class), a desktop
workstation, a small always-on node, and a laptop — is shared with
other teams and other agents. The factory's safety rules exist
because one tenant's carelessness becomes every tenant's outage.

### The shared-machine ceiling

Whole-box utilisation across **all** tenants never exceeds 70%
(founder rule, 2026-11-18). The ceiling is enforced mechanically by
the job guard, not by courtesy or by checking a load graph before
launching. If the box is already busy with other tenants' work, the
factory's job waits or runs smaller; the ceiling does not flex.

### The job guard

Every job runs under the job guard, which applies resource caps and
records the run. No job runs outside the guard, however small or
urgent it seems.

Memory floors the guard protects:

- **16 GB memory-available floor** on the GPU training server
  (founder rule, 2026-11-18, as recorded in the shared-machine rules).
- **16 GB memory-available floor** on the desktop workstation, under
  the same shared-machine rules.

A job that would push a box below its floor is stopped by the guard,
not by a human noticing in time.

### No boot services

No boot services or auto-start of any kind on shared machines
(founder rule, 2026-11-18). A tenant service that started at boot
once wedged a shared box so hard that a hard restart did not recover
it and the machine had to be rescued from a locally attached keyboard
and screen. Anything the factory needs running is started explicitly,
under the guard, and stopped when the work is done.

**Dated note — 2026-12-09 13:36 CT.** Rule `SESSION-PERSISTENCE`
places a named long-lived process on a fleet box under a persistent
account with reboot-surviving supervision. That ruling does not repeal
this clause for ordinary tenant jobs. Those jobs still start under the
job guard and stop when the work is done. A supervised service is
allowed only as that rule states: a named process, an owner role, an
ensure script, a durable schedule, init-level supervision, and a
watchdog that relaunches and verifies. An unsupervised boot hook stays
forbidden. Where one process would obey one clause and break the
other, the later ruling governs that process and the placement record
states the conflict. This clause stays in force for everything else.
Decider: the founder. Last verified: not yet independently verified
(entry recorded 2026-12-09; the builder does not certify this entry).

### Thermal caution on the laptop

The laptop in the fleet is fanless. It takes bursty, short jobs only,
with headroom left at all times; no unattended sustained full-load
runs; temperature and load are monitored while it works, and work
stops if it runs hot. Its local fleet store is capped at 50 GB
(measured operating limit from the fleet setup, 2026-12-04): local
disks are cache, and large assets live in their canonical published
home, so a filling laptop disk is a cache-eviction task, never a
reason for work to stall.

## Physical-arm safety

A running robot arm is never hard-killed mid-trajectory
(expert-panel recommendation, 2026-12-09). Interrupting a motion
mid-trajectory can leave the arm, the gripper, or the workpiece in an
unrecorded, unsafe state. To stop work on the physical arm: let the
current episode finish, park the arm, and only then stop the job.
Emergency stops for immediate danger to people are always permitted
and are not covered by this rule.

## Credentials and secrets

- Credentials, tokens, passwords, and private keys never appear in
  repositories, rule files, progress logs, or reports — not in full,
  not in part, not encoded.
- Secrets live only in the approved credential store for the
  deployment, and are used only for the task and destination they
  were provided for.
- A rule file that needs to mention a credential refers to it by the
  role it serves ("the upload credential for the dataset
  organisation"), never by value or by a private storage path.

## Synchronisation conflicts

Where a local copy and a remote copy of the same file have both
changed, the sync never blindly overwrites either side (founder rule,
2026-11-18). Both copies are kept, a conflicts report is written, and
the conflict is flagged for the founder's decision. No silent merges,
no deletions, no automatic winner.
