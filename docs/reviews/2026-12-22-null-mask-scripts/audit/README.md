# Scripts da auditoria

Copiados em 2026-12-25 das pastas temporárias das sessões, com os caminhos pessoais trocados por `<repo>` e `<scratchpad>`; os scripts que
trazem esses marcadores precisam deles preenchidos para rodar. Nenhum foi reescrito.

| Pasta | Sustenta no relatório |
|---|---|
| `ident/`, `verify_math/` | seção 3 (identificação, contas refeitas) |
| `ipw_lens/`, `lens/`, `lens_tokens/` | 3.1 a 3.5 |
| `oracle/` | tetos do 3.7 |
| `tilt_gate/`, `design/` | 4.4 e 4.7 |
| `lit/` | novidade (4.11) |
| `sm_check/` | 6-A; `sm.out.txt` e `sm2.out.txt` refeitos em 2026-12-25 |
| `step_a_ruler/`, `step_a_recompute/`, `step_b/` | conferências independentes das etapas A e B (5.9) |
| `review_2026-12-24/` | revisão de 2026-12-24 (seção 0): `goal/` (controle B2 + constante, painel, poder da etapa C), `threats/` e `threats_verify/` (perturbações) |

`goal/*.py` recebem a raiz dos pilotos: `python posthoc.py results/explore-pilots-2026-12-22`. As saídas `goal/*.out.txt` foram refeitas a
partir destas cópias em 2026-12-25; em `power.py` só o texto de um `print` mudou (um `%` sem escape o derrubava na penúltima linha).
Os arquivos de dados das simulações (JSON, CSV, NPY, PKL) ficam em `results/explore-pilots-2026-12-22/audit-data/`, fora do git, só na
máquina Windows.
