
- **2026-12-10 13:32 GMT-3, first cells checked by hand (no score).** Output in `<state>/manual-first/` on each
  machine, not in `checks_small.*`. medusa1, 12 cells (`splice`, `texture`, `churn` at four levels): `--checks
  --partial` exit 0, stderr empty, "checks passed: 12 cells … 8 with numerical metrics"; `--gate` "12 finished cells of
  36": loss epoch, induced epoch, K beside, K beside on the masked cells and the baselines equal on 12 of 12, exactly
  and within 1e-9; KC beside equal on 9 of 9. gorgona8, 8 cells (`wall-robot-navigation` at four levels, two
  `climate-model-simulation-crashes`, two `tic-tac-toe`): `--gate` "8 finished cells of 52", all equal on 8 of 8, KC
  on 6 of 6; `--checks --partial` first stopped twice (13:25 and 13:31) on "('climate-model-simulation-crashes_60nan',
  6237, 'mirror')": that cell's parent was `FINISHED` at 13:28:31 but its process had not yet written the mirror run
  (written after the parent closes, with the parent's times). Rerun at 13:32 once it existed: exit 0, stderr empty,
  "checks passed: 8 cells … store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 8".
  So `--checks` run while a queue trains can catch a cell between its parent and its mirror; the chain runs it only
  after queues 1 to 4 end, where this cannot happen. The cache hit on every cell so far: `splice` about 7 minutes a
  cell against 31 to 35 recorded, `wall-robot-navigation` about 24 against 52 to 67.
