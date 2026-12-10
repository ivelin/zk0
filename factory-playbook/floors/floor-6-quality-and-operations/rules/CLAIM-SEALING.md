---
id: CLAIM-SEALING
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder ruling, 2026-11-16"
scope: [all-floors, verification, seal-registry]
owner: floor-6-quality-and-operations
implementation: none
operative: "A verified claim is sealed to its exact input set and reused without re-verification while the seal is intact; quoting it outside that set makes it a new claim, and seal-integrity rulings belong to the independent auditor."
---

# Claim Sealing

A claim verified against a recorded input set is sealed to that exact input set.

The seal covers the verification package too: the process, the code, and the rules and thresholds the verification used — not only the claim's wording.

## Provisional seals

A seal whose verification package includes a fallback panel — a panel
not composed of two judges from different model families — is
recorded as a provisional seal (founder ruling, 2026-12-09 17:53 CT).
Panel composition is part of the verification package a seal covers.
A provisional seal becomes final when a different-family panel
confirms the claim on the same input set; the confirmation is
recorded in the registry alongside the seal. While a seal is
provisional, citing the claim cites the provisional state with it.

## Reuse

A sealed claim is reused without re-verification while the seal is intact. Check the seal registry before relying on, re-verifying, or quoting a claim: re-verifying an intact sealed claim wastes the capacity the seal exists to save.

## Outside the set, it is a new claim

A claim quoted outside its sealed input set — a different object, a different engine version, a different scene, different thresholds — is a new claim, not a sealed one. It goes through verification like any other new claim.

## Who rules on seal integrity

Whether a change is material enough to break a seal is an explicit, recorded judgement belonging to a third role: the independent auditor, in its own separate context.

Builder and verifier are both disqualified from ruling on their own seals. The auditor's ruling is recorded in the registry alongside the seal.
