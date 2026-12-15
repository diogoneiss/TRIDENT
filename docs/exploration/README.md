# Exploration notes (CLAUDE.md, "Two modes: exploration and confirmation")

One running file per line of work, `<date>-<topic>.md`: a few lines per batch (what changed, where, the numbers,
what next). No ticket, ADR, log entry or pre-registration; runs carry `stage=explore` and `experiment=<short name>`.

## The split (the user's "ok concordo", 2026-12-15)

- **Exploration set (6 tables):** `kc2` (small numerical), `electricity` (large numerical), `spambase` (medium
  numerical), `kr-vs-kp` (categorical), `credit-g` (mixed), `mimic-sofa` (clinical, natural gaps). Any rate, 1–2
  seeds.
- **Confirmation, primary:** the 12 OpenML tables of E197, E198 and E200, on seeds none of their runs used (picked
  when the confirmation is pre-registered). Disclosed: their earlier runs (E197–E201, E211, E216, E221) were read,
  but no default or v2 choice was made on them.
- **Confirmation, secondary (seen by earlier decisions, stated as such):** `pendigits`, `letter`, `vehicle`, `biodeg`
  and `mimic-cardio`.
- The exploration never runs a confirmation table, and a confirmation table never steers a v2 choice.
