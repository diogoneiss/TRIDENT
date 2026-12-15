# 1. Falhas Metodológicas Graves (Risco em Banca e Revisão de Periódico)

Os cinco pontos abaixo afetam diretamente a validade interna ou externa dos resultados de imputação. Em submissões a periódicos como *Applied Soft Computing* ou em defesa de dissertação, são vulnerabilidades de alta probabilidade de contestação.

---

## 1.1. Vazamento de dados no pré-processamento (`C1`) nunca corrigido

### Evidência no código
- **`src/training/data.py` (linhas 94–100):** `prepare_dataset()` ajusta `StandardScaler().fit_transform(frame[numerical_columns])` na **tabela inteira** (treino + validação + teste) *antes* de `build_folds()` ser chamado em `src/training/runner.py` (linhas 115 e 138).
- **`src/training/pretraining.py` (linhas 58–66):** `TabularEmbedder(df=feature_frame, ...)` constrói o vocabulário categórico (`LabelEncoder`) usando `feature_frame` completo (incluindo o fold de teste), enquanto baselines como `KnnImputer`, `MissForestImputer` e `TabPFNImputer` constroem seus vocabulários apenas no `train_frame`.
- **`datasets/build_mimic.py` (linhas 99–100, 169–170, 204–205):** o clipping de percentis `(0.5, 99.5)` das tabelas `mimic-cardio`, `mimic-sofa` e `mimic-wide` é calculado sobre a **coorte inteira** antes de qualquer divisão em folds.

### Por que foi uma decisão ruim
O problema já está catalogado como severidade **High** em `docs/BACKLOG.md` (item `C1`, linhas 20 e 147–156) desde setembro de 2026, mas foi mantido intacto durante todos os **235 experimentos** sob o argumento de ser "protegido" para preservar a reprodutibilidade bit-a-bit da fixture de classificação (`vehicle_00nan`).

Imputação é uma tarefa nova introduzida no fork (`--task imputation`, ADR 0004). Não havia nenhuma necessidade técnica de propagar `C1` para a tarefa de imputação — bastaria isolar o escalonamento por fold atrás do ramo da tarefa (ou de uma flag padrão para imputação). Manter vazamento de média/desvio-padrão e vocabulário do conjunto de teste em um benchmark novo enfraquece a credibilidade do artigo inteiro.

---

## 1.2. Uso prolongado de oráculos (`K` e `KC`) como padrão e contra baselines implantáveis

### Evidência no código e nos protocolos
- **`src/training/types.py` (linhas 200–207):** mesmo após a emenda de 2026-12-09 da ADR 0024, `_TASK_DEFAULTS["imputation"]` **ainda define**:
  - `"DECODE_CHECKPOINT": "induced"` (**K** — seleciona a época do checkpoint entre 450–600 épocas avaliando o erro contra o gabarito oculto das lacunas de validação em `complete_sibling`, cf. `src/training/decoding.py`, linhas 125 e 133–139).
  - `"DECODE_CALIBRATION": "auto"` (**KC** — ajusta encolhimento $\alpha$ e limiar de confiança por coluna sobre o gabarito oculto das lacunas de validação a partir de 30% de falta, cf. `src/training/calibration.py`, linhas 46–61).
- **Histórico de uso assimétrico contra baselines implantáveis:**
  - Contra **MaCoDE** (E48): `scripts/experiments/macode_report.py` (linhas 17 e 88) compara `K − macode`.
  - Contra **ReMasker** (E157–E159): `scripts/experiments/remasker_report.py` (linhas 15 e 101) compara `K − remasker` (enquanto o ReMasker roda 600 épocas sem nenhum checkpoint oracular).
  - Contra **TabPFN v2** no `mimic-wide-donor` (E176, E177, E180): `docs/tickets/mimic/14-wide-table.md` (linha 52) e `17-wide-table-matched-steps.md` (linha 51) usam leitura **K** nas variantes `tmatch` e `mcar`.
  - Na **tabela principal da tese** (`docs/reports/2026-10-21-thesis-table-with-tabpfn.md`, linha 65): todas as comparações principais estão em **K**.
  - Em **E151** (intervalos conformais, emenda 8 da ADR 0030): a calibração usa as lacunas induzidas verdadeiras dos outros folds de teste (também oracular).
  - Entre **2026-11-17 e 2026-12-09** (E181–E213 — 33 experimentos!), **nenhum estudo fora da linha híbrida sequer registrou `H`** (admitido em `docs/plans/2026-12-09-h-replication.md`, seção *Why*).

### Por que foi uma decisão ruim
A diferença entre o oráculo (`K`/`KC`) e o modelo implantável (`H`) **não é cosmética**:
- Na confirmação contra TabPFN v2 (E57), `H − tabpfn` é **5 vitórias / 5 empates / 5 derrotas** (`docs/reports/2026-10-22-results-consolidated.md`, linha 146).
- Na confirmação contra `missForest` (E232), `H` perde duas vitórias em relação a `K` (cai de 12/1/2 para **10/3/2**).
- A 80% de falta no desenvolvimento (E43, `docs/TASKS.md`, linha 26), `H` supera média/moda em **0 de 3 variantes** (enquanto `K` "vencia" em 2 de 3 apenas escolhendo uma época muito inicial pelo gabarito).

Somente em 2026-12-09, após intervenção direta do pesquisador (*"Pq nao H, se ele é o 'entregável' válido do projeto?"*, registrado na emenda da `docs/adr/0024-the-deployable-readout-for-claims-that-must-transfer.md`), os novos estudos passaram a usar `H` — gerando uma conta gigantesca de retrabalho (E214–E235), e **ainda sem alterar o padrão no código** (`src/training/types.py`).

---

## 1.3. Overfitting por `(dataset, taxa)` via JSONs promovidos — e contaminação do conjunto de confirmação (`E44`)

### Evidência no código
- **`datasets/hiperparams/`** contém arquivos JSON sob medida para combinações específicas de nome de dataset e taxa de ausência (ADRs 0018, 0036 e 0037):
  - `letter_20nan` e `letter_40nan` (e cópias `marf`/`probit`): `LAYERS=4, DIM_FEED=256, ENCODER_FINAL_NORM="layer", BATCH=1024, LR_DECODE=0.004, EPOCHS_DECODE=600`.
  - `letter_60nan`: mantém `LAYERS=4, DIM_FEED=256`, mas volta para `BATCH=256, LR_DECODE=0.001, EPOCHS_DECODE=450`.
  - `letter_80nan`: volta para os padrões (`LAYERS=2, DIM_FEED=32, ENCODER_FINAL_NORM="none"`).
  - `electricity` (também grande, 45.312 linhas): fica nos padrões (`LAYERS=2, DIM_FEED=32`) porque o encoder maior não ajudou lá.
  - `kr-vs-kp_20nan` e `spambase_20nan`: mantêm hiperparâmetros antigos de Optuna (`PROB_MASCARA`, `LR_DECODE`, `DROPOUT` específicos).
- **Contaminação de `E44`:** em `scripts/experiments/report_common.py` (linhas 308–312):
  ```python
  ADR36 = ("pendigits_20nan", "letter_20nan", "pendigits_40nan", "letter_40nan", "pendigits_60nan")
  ADR36_EXPERIMENT = "adr36-thesis-g8-2026-11-01"
  ADR37 = ("pendigits_40nan", "pendigits_60nan", "letter_40nan")
  ADR37_EXPERIMENT = "adr37-thesis-pre-2026-11-03"
  ```
  As variantes `pendigits_40nan`, `pendigits_60nan` e `letter_40nan` pertenciam ao **conjunto de confirmação (`E44`, 15 variantes)** — descrito nos relatórios como *"reservadas para uma confirmação lida uma única vez"*. Depois de ler E44, o projeto ajustou batch, épocas, taxa de aprendizado e tamanho do encoder especificamente sobre essas tabelas/taxas e **re-executou e substituiu células da confirmação**, enquanto TabPFN, MaCoDE e ReMasker permaneceram sem nenhum ajuste.

### Por que foi uma decisão ruim
Um imputador publicável precisa de **uma configuração ou regra geral** (por exemplo, parametrizada por $N$ e $D$, nunca pelo nome do dataset de benchmark nem pela taxa exata de MCAR). A própria generalização falhou assim que o modelo foi testado fora dessas tabelas conhecidas: nas 12 tabelas OpenML inéditas (E197–E200, E216, E221), o resultado foi **refutado** em E197 e **misto** em E200.

---

## 1.4. Inferência estatística otimista na imputação (sem correção de Nadeau–Bengio)

### Evidência no código e nos resultados
- **`scripts/experiments/report_common.py` (linhas 240–253):** `verdict()` concatena as diferenças de 3 seeds × 5 folds = 15 valores e aplica um **intervalo $t$ i.i.d. padrão** (`std / sqrt(15)`), tratando os 15 números como amostras independentes.
- **Violação conhecida pelo próprio projeto:**
  1. Em validação cruzada 5-fold repetida em 3 seeds sobre a **mesma tabela e o mesmo sorteio de lacunas**, os folds compartilham 80% do conjunto de treino e exatamente as mesmas linhas totais — a variância ingênua subestima fortemente o erro padrão real.
  2. Na classificação (E141, E152, E155, E156), o próprio Claude aplicou a correção de **Nadeau–Bengio**, que alargou os intervalos em **2× a 3×** e fez contrastes "significativos" cruzarem zero (ex.: E141: `[+0.005, +0.016]` ingênuo vs `[-0.006, +0.026]` corrigido).
  3. O estudo **E62** (`docs/reports/2026-10-22-results-consolidated.md`, linhas 157–159) mostrou que apenas resortear a máscara MCAR desloca o contraste tanto quanto (ou **2× mais que**, em `biodeg_80nan`) a largura inteira do intervalo de fold/seed.
  4. No nível correto de agregação (entre tabelas, Wilcoxon com ajuste de Holm em `docs/reports/2026-10-21-thesis-table-with-tabpfn.md`, linha 133), o TRIDENT obtém **`p = 1.0000`** contra `tabpfn`, `strong`, `tuned_strong` e `best_of_all`, e `p = 0.1367` contra `bar` e `tuned`.

### Por que foi uma decisão ruim
Manter um critério rigoroso (Nadeau–Bengio) na classificação e um critério otimista (i.i.d. em 15 pares correlacionados) na imputação infla artificialmente a contagem de vitórias ("better") por variante.

---

## 1.5. Patologia do `impute_score` a 80% de ausência (encolhimento para a média)

### Evidência experimental
- **E145 (`docs/EXPERIMENTATION_LOG.md`, linhas 3949–3953):** a 80% de ausência, selecionar por `impute_score` mantém uma **época muito inicial (época 10 a 56 de 450)** cujos preenchimentos são quase indistinguíveis da média/moda (ex.: `credit-g_80nan` com dispersão `0.07` e `impute_score` `1.007`).
- **E147 (`docs/EXPERIMENTATION_LOG.md`, linha 4011):** a 80% de ausência sob MCAR, a correlação de Spearman entre `impute_score` e o macro-F1 de um classificador downstream torna-se **negativa (`-0.18`)**.
- **E182 e E226 (`sw_score`, sliced Wasserstein):** na avaliação distribucional por linha, tanto em `KC` quanto em `H`, o TRIDENT fica **misto/atrás** dos baselines fortes (em particular atrás de métodos que preservam melhor a distribuição conjunta).

### Por que foi uma decisão ruim
Otimizar e selecionar quase exclusivamente por RMSE normalizado (`impute_score`) recompensa colapso à média condicional em altas taxas de ausência. Embora E145–E147 e E182–E185 tenham exposto o fenômeno, o projeto manteve `impute_score` como critério central sem redesenhar o objetivo de treinamento do modelo (a única tentativa de termo de perda distribucional, `sw_weight` em E184/E185/E223, foi refutada/mista em `H`).
