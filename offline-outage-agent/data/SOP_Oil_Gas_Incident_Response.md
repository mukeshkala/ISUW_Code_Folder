# SOP: Plant Restart Readiness and Safe Startup Playbook (Synthetic)

## Safety First (mandatory)
- Confirm process isolation and depressurization before any field work.
- If confirmed release, fire, gas detection, or H2S alarm is present, treat as high risk.
- Never recommend restart, bypass, or remote isolation changes if protection or permit status is unknown.

## Severity Classification
- SEV-1 (Critical): confirmed release/fire/H2S OR HSE-critical operations affected OR production impact > 2000 BOE/day.
- SEV-2 (Major): 500-2000 BOE/day at risk OR repeated restart blockers within 30 minutes OR major equipment alarm.
- SEV-3 (Moderate): < 500 BOE/day at risk, single event, no confirmed HSE impact.
- SEV-4 (Minor): localized advisory, no open restart blockers, no HSE or production impact.

## Standard Restart Readiness Steps
1. Validate restart blocker status via SCADA/PI historian and confirm affected asset train.
2. Correlate blockers with asset history, maintenance records, and permit-to-work status.
3. If blockers remain open: dispatch maintenance team and restrict restart, bypass, or ramp-up changes until HSE clearance.
4. Prepare restart readiness recommendation only; execute startup only through approved permit-to-work and control-room authorization.
5. Create ERP/EAM work order with correct priority and safety notes.
6. Stakeholder communications: initial restart update + ready-to-restart window, then periodic updates if blockers or ETA change.

## Work Order Guidance (ERP/EAM)
- Priority: P1 for SEV-1, P2 for SEV-2, P3 otherwise
- Job Type: Plant Restart Readiness Clearance for startup or restart blockers
- Safety Notes: include process isolation, depressurization, gas testing, permit-to-work, and LOTO requirements
- Attach reference: restart ticket ID + facility/asset identifiers
