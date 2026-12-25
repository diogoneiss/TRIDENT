# Caminho 1, strongest defensible form: design and smoke test

## Verdict
Caminho 1 as written does not survive: two of its three links are inert, and two stages defend against a failure that never happened. What survives is a **single-stage model of the observed-data law** $p(x_{obs}, m)$ with two heads and two readouts. Its token split is predicted to buy 1–2%, and only where one column's gap informs another column's value; the only large lever is an assumption-bound dial that is harmful under MAR. I expect the token arms to miss the keep rule on the exploration set. B2's largest replicated deficit (MCAR against TabPFN v2; headroom audit, not re-read) is untouched.

## Dropped
- **Two stages.** E53: decode keeps CKA 0.40/0.60 with the pre-trained start and "both starts end at about the same score" (log L2000-2002, read). The entry calls this washout; "redundancy" is my relabel.
- **Loss IPW (a).** $\arg\min_f E[w(c)(X_j-f(c))^2\mid M_j=0]=E[X_j\mid c,M_j=0]$ for every $w>0$, and $\hat\pi(c)$ is such a weight. Inert in the population, and it costs effective sample (estimator audit).
- **$\hat\pi$ as input or attention bias.** It is a deterministic function of the encoder state.
- **Shape-identified selection likelihoods.** They read skew as selection under MCAR (+49% to +63%, oracle audit).

## Design
**Token roles.** A cell is the pair $(M_{ij},X_{ij})$. Visible value: $M=0$, $X=x$. $[NULL]_k$: the evidence $M_k=1$. $[MASK]_j$: the query, with $M_j$ and $X_j$ both withheld. B2 merges the last two, so its $[MASK]_k$ is a real gap with purity $\kappa_k=\pi_k/(\pi_k+(1-\pi_k)\bar p)$: 0.77 at 60% missing, 0.36 at 20% ($\bar p=0.45$). B2 is pattern-diluted, not pattern-blind; the split recovers only the $1-\kappa$ remainder.

**Sampling $S$** (per row and epoch; one stage, 750 epochs):
- View $v_i\sim\mathrm{Bern}(\rho)$. $v_i=1$, U-view: B2 unchanged (`draw_row_mask`, gaps shown as $[MASK]$).
- $v_i=0$, P-view: $p_i\sim U(0.15,0.75)$; $S_{ij}\sim\mathrm{Bern}(p_i)$ i.i.d. over all $d$ cells, never reading `null_values`; if $S_i=\emptyset$, add one uniform column. No "keep one visible" repair: B2's reads $M$ (origin `src/utils.py` L114-130). Cells in $S$ become $[MASK]_j$; gaps outside $S$ stay $[NULL]_k$.
- P-view draws use a private `Generator(seed, fold, epoch)`, so the global stream is B2's when $\rho=1$.

**Loss.**
$L=\frac{1}{|H|}\sum_{j\in S_i,\,M_{ij}=0}\ell_j(x_{ij},\hat\mu_j(c_i))+\frac{\lambda}{|S|}\sum_{i}\sum_{j\in S_i}\mathrm{BCE}\big(M_{ij},\sigma(g_j(\mathrm{sg}_\gamma h_{ij})-v_i\log p_i)\big)$, with $\mathrm{sg}_\gamma h=\gamma h+(1-\gamma)\,\mathrm{stopgrad}(h)$ and $|S|$ the number of hidden cells.
$\ell_j$ is B2's MSE or CE. On P rows $S\perp(X,M)$, so $\sigma(g_j)$ converges to $\pi^*_j(c)=P(M_j=1\mid x_{O\setminus S},M_{\bar S})$ with no offset. On U rows every gap is in $S$ and an observed cell enters with probability $p_i$, so the label odds are the true odds times $1/p_i$; the known offset $-\log p_i$ removes that (approximately where `draw_row_mask`'s repairs bind), and there $g_j$ conditions on values and the diluted pattern only. Checkpoint: B2's validation loss, value term only.

**Estimands.** U-read: $E[X_j\mid x_V,M_j=0]$ averaged over patterns richer than $V$ (B2's). P-read: $E[X_j\mid x_{O\setminus S},M_{\bar S},M_j=0]$, equal to the scored $E[X_j\mid x_O,M]$ iff $X_j\perp M_j\mid x_O,M_{-j}$ (Yang eq. 7, via the wiki page; paper UNVERIFIED). The two heads estimate the law of $(M_j,(1-M_j)X_j)$, all the data identify; anything beyond is an assumption and lives in the dial.

**Inference.** Default U-read: one pass, B2's shape, trained on a share $\rho$ of rows. P-read: split each test row's gaps at random into $K$ groups; pass $k$ shows group $k$ as $[MASK]$ and the rest as $[NULL]$; $K$ extra passes, each gap read once. $1/K\in[0.15,0.75]$ puts the $[MASK]$:$[NULL]$ mix among gaps in training support; residual 1 remains. Column $j$ takes the P-read iff $G_j=1$: on the fold's validation mask (drawn by the P rule, rate 0.2), the paired per-cell loss difference U − P exceeds 1% of U's loss with $z>2$.

**Residual mismatch.**
1. Density: test rows hide no observed cell, training hides at least 15%. This is B2's own residual (E75 priced it as mixed; UNVERIFIED). Test: re-read with observed cells hidden at 0.15 over 4 passes; the difference must stay inside seed noise.
2. Irreducible: the value head is supervised at $M_j=0$ and asked at $M_j=1$. The gap is zero under the condition above; under self-masking with logit slope $b_j$ it is $K'_c(b_j)-K'_c(0)\approx b_j s_0^2(c)$ (identification audit). No observed-data loss sees it. Test: signed bias on induced gaps, not `impute_score` alone.

**Selection dial (opt-in, never default).** Assumption: $M_j\perp X_{-j}\mid X_j$ (Li et al. 2023, via the wiki). Then $\mathrm{logit}\,\pi^*_j(c)\approx a_j+b_j\mu_j(c)+b_j^2s_j^2/2$, so $\hat b_j$ is the slope of a logistic regression of $M_{ij}$ on $\hat\mu_j(c_i)$ over validation rows, and the fill is $\hat\mu_j+\delta_j$, $\delta_j=\hat b_j s_j^2$, with $s_j^2$ the validation-mask residual variance. $b_j=0$ is B2.

**MCAR.** Under MCAR $\pi^*_j$ is constant, $b_j=0$, and $M_{\bar S}$ is independent of $X$, so both reads share one target. Exact identity with B2 holds in two cases only: flags off, and $\rho=1,\gamma=0$ (the head is a probe with private init and RNG; fills must equal B2's to 0.0, as a unit test that also asserts the head's validation BCE moved). For $\rho<1$ exactness is **not available**: the trunk has seen $[NULL]$ rows. I do not claim it; arm A2 measures it.

**Flags (code defaults all off).** `GAP_VIEW_MIX` $=1-\rho$, default 0, arm value 0.5; `PROPENSITY_HEAD` off | probe ($\gamma=0,\lambda=1$) | joint ($\gamma=1,\lambda=0.1$); head Linear(128,64)–GELU–Linear(64,1); `PVIEW_PASSES` $K=4$; gate margin 1%, $z>2$; `SELECTION_DIAL` off.

**Anti-leak per fold.** Scaler, vocabulary and PLE bins: training fold (B2). Head: training rows. $G_j$, $\hat b_j$, $s_j^2$: validation fold. Test rows give inputs only; their partition comes from a seeded generator. Perturbation test (as in 58f430c): flipping $(M_{ij},X_{ij})$ for $j\in S$ on a P row changes no model input. Block gaps: $G_j$ is fitted on $M_j=0$ cells, so it certifies nothing for a gap inside a jointly missing block; where the pattern "$j$ observed, rest of block missing" has under 20 training rows, fall back to the U-read.

## Simulation I ran
`<scratchpad>\design\sim.py`. An HGB analogue with a $[NULL]$ flag, **not B2**: Gaussian, $d=8$, $n=4000$, 60% missing, Bernoulli probit masks with calibrated intercept (not the repo's fixed-count sampler), 3 seeds; RMSE on induced gaps relative to a pure U-view model.

| mechanism | mixed model, U-read | P-read, $K=4$ | gate fired (columns) | dial, ungated | dial + over-id gate |
|---|---|---|---|---|---|
| MCAR | −0.7 to +0.4% | −0.0 to +1.1% | 0/24 | +0.1 to +0.4% | 0.0% |
| MAR, observed drivers | −1.0 to +1.3% | −0.9 to +2.0% | 0/18 | +43 to +48% | +24 to +29% |
| self-masking, slope 0.5 | −0.3 to +0.8% | −0.2 to −0.5% | 0/24 | −12 to −15% | −9 to −12% |
| self-masking, slope 2.0 | +0.8 to +1.1% | +0.8, −2.7, −1.8% | 2/24 | −33 to −42% | −29 to −42% |
| cross-column | −1.1 to +0.4% | −1.0, −0.5, −1.5% | 12/24 | +8 to +41% | 0.0% |

The mixed model's U-read sits within ±1% of pure U, the toy's noise band. The validation gate never fired under MCAR or MAR. The split's prize is 1–2%, at the keep rule's bar. The dial is the only large effect (signed bias from −0.51…−0.60 to −0.14…−0.31 at slope 0.5), and my over-identification gate (full-context BCE skill minus single-index skill under 0.005 nats) passed 17–33% of MAR columns: unsafe, so the dial stays manual.

## Smoke test
**Variants (12, exploration tables only).** MCAR controls: `kc2_60nan`, `spambase_60nan`, `mimic-sofa-donor_trand_20nan`. Self-masking: `kc2_probit_60nan`, `spambase_probit_60nan`, and both at slope 2.0 (new draws, `mnar_family.py probit --slope 2`). MAR: `spambase_marf_60nan`, `credit-g_marf_60nan`. Positive control: `spambase_xcol_60nan` (new generator: even columns MCAR 40%, each odd column's gap driven by its left neighbour's value, slope 2). MIMIC: `mimic-sofa_natural`, `mimic-sofa-donor_tmatch_20nan`. natural scores hidden observed cells, the $M_j=0$ population where the P-read's estimand is the scored one, so it is a target for the split ($E\,\mathrm{Var}(X_j\mid x_V)\ge E\,\mathrm{Var}(X_j\mid x_V,M)$) and a guard for the dial, which it can only punish. tmatch is at most MAR: a guard, and its P-read minus U-read is the block-support check.

**Arms, cheapest first** (`config=b2`, `stage=explore`, `experiment=c1-<arm>`):
- **A0, zero GPU.** The analogue above on the 12 CSVs; the ledger shift ceiling and deployable shift on the `nq-smoke-b2` ledgers (oracle audit's recipe; ledger survival UNVERIFIED); cross-fitted logistic AUC of $M_j$ per column. If xcol shows no P-read gain here, the control is void (heavy tails may swamp it) and is rebuilt; that is not evidence against the split.
- **A1, no new code.** B2 with `DECODE_GAP_TOKEN='"null"'` and `score_column_wise`: the shape-matched $[NULL]$ read under B2's recipe (`types.py` L443 refuses only propensity weighting under `MASK_RULE row`). On the MCAR twins this is the forced-on tax.
- **A2.** Mixture $\rho=0.5$ with the probe head; each run logs U-read, P-read, column-wise and gated.
- **A3.** B2 + probe head (offset form), riding on the B2 reference runs.
- **A4.** B2 + joint head, and mixture + joint head; only if A3 shows held-out skill.
- **A5, zero GPU.** The dial on A3's ledgers.

**Seeds, fixed now.** Seed 11 for every arm; B2 and A1 on 11 and 12; an arm that passes on seed 11 runs seed 12 and must pass there on its own; no third seed.

**Diagnostics.** Per-column head AUC and validation BCE against base-rate entropy (training BCE far below it means row memorisation); $\hat b_j$ against the generator's slope; gate firing rate; A3 fills equal to B2's; forced-on P-read minus U-read on MCAR twins; remask consistency; signed bias on induced gaps; MAE, `dist_score`; passes and seconds.

**Go** (gated read, on seed 12 alone after seed 11 passed): the keep rule over the 12 (median `impute_score` gain ≥1%, none more than 3% worse, MAE and `dist_score` not worse); **and** a median gain ≥2% over the six targeted variants (four probit, xcol, natural) with the same sign in both seeds on at least five; **and** no control more than 1% worse over its 10 fold pairs (fold-paired interval). Noise floor: one seed on 8 variants resolves about 2%, and null arms move 5–7 of 18 variants beyond ±1% (headroom audit), so a 1% median alone is not a result. A kc2 swing above 3% counts only if both seeds agree.

**Abandon.**
- The token split: if A0 shows the gain on xcol and on no other variant; or A1's gain on xcol and at slope 2.0 does not exceed its MCAR tax on both seeds; or A2's U-read is more than 2% worse than B2 in median on seed 11 (the one-seed resolution).
- The head: if it has no held-out skill off MCAR, or beats the base rate on MCAR twins.
- The dial stays a sensitivity curve unless A5 cuts signed bias by at least 30% on all four probit variants with a cross-fitted gain above the MCAR optimism baseline. It is off on marf and MIMIC regardless.

If split and head both fall, what remains is B2 with a sensitivity dial, not an architecture.

**UNVERIFIED.** B2's own behaviour (the toy is HGB); E75; the variant files' existence on the cluster; Yang and Li against the papers.
