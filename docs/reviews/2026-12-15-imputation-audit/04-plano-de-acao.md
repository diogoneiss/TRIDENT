# 4. Plano de Ação: Como Corrigir a Rota para Desenvolver um Bom Imputador

O objetivo aqui é sair do ciclo de dezenas de micro-validações burocráticas sobre uma base defeituosa e redirecionar tempo de engenharia e GPU para **credibilidade metodológica** e **ganhos reais no imputador**.

---

## Fase 0 · Parar o sangramento imediatamente

1. **Encerrar a onda de re-execuções `H` de estudos secundários** (evitar abrir novos estudos na linha `E214–E235` sobre a arquitetura atual + leakage `C1`). O que já foi medido em `H` basta como linha de base histórica; não faz sentido gastar mais dias de GPU re-validando um modelo com vazamento `C1` e `DIM_FEED=32`.
2. **Congelar a linha de "Híbrido com TabPFN / missForest"** (`ADR 0031`, `crossfit`, `table_tabpfn`, `table_missforest`). Não há retorno científico adicional que justifique novos experimentos nessa direção.
3. **Não abrir novos estudos de desdobramento no `mimic-wide`** antes do diagnóstico abaixo.

---

## Fase 1 · Diagnóstico rápido de 10 minutos no `mimic-wide` (antes de citar E176/E177/E180/E225)

Antes de levar qualquer afirmação sobre `mimic-wide` para o artigo ou dissertação:
- Inspecionar os erros **por coluna** (RMSE **e** MAE) de TRIDENT (`H`), TabPFN v2 e `hgb` em `mimic-wide_natural`, `tmatch` e `mcar` (usando os ledgers/CSVs já salvos, custo zero de GPU).
- Responder à pergunta que E176 deixou em aberto: **por que o TabPFN v2 caiu abaixo do `hgb` em `natural`/`tmatch` e empatou em `mcar`?** (É bloco correlacionado `nibp`/`inr`+`ptt`, assimetria extrema em poucas colunas, ou comportamento do wrapper?)
- Avaliar se **TabPFN v2.5** (50k linhas, já disponível no pacote) deve ser incluído como referência atualizada em `mimic-wide` para evitar crítica imediata de revisor.

---

## Fase 2 · Construir uma Base Limpa de Avaliação ("Protocolo v2" para Imputação)

Antes de testar melhorias de arquitetura, estabelecer um protocolo que **sobreviva a qualquer revisão por pares** (sem alterar o ramo de classificação se a compatibilidade legada precisar ser preservada):

1. **Corrigir o vazamento `C1` para imputação:**
   - Ajustar `StandardScaler` (ou `QuantileTransformer`/normalizador), clipping de percentis e vocabulários categóricos **exclusivamente dentro de `train_frame` em cada fold**.
   - Refazer os baselines nesse mesmo espaço limpo por fold.
2. **Tornar o protocolo implantável o padrão real de código:**
   - `DECODE_CHECKPOINT = "loss"` (ou `"masked"`, 100% sobre células observadas mascaradas da validação) e `DECODE_CALIBRATION = "none"` como padrão de `task_defaults("imputation")`.
   - `K` e `KC` ficam estritamente como diagnósticos opt-in (nunca headline, nunca comparados contra baselines implantáveis).
3. **Eliminar JSONs por nome de dataset/taxa (`datasets/hiperparams/*.imputation.json`):**
   - Definir **uma única configuração padrão geral** (ou regra explícita e simples baseada apenas em $N$ e $D$, nunca no nome do dataset ou na taxa de NaN).
   - Manter um conjunto de confirmação **realmente congelado** (nunca re-tunar ou substituir células após leitura).
4. **Padronizar estatística e painel de métricas:**
   - Adotar **correção de Nadeau–Bengio** (ou múltiplos sorteios independentes de máscara além de múltiplas seeds, conforme evidenciado por E62) nas comparações por variante, e teste pareado entre tabelas (Wilcoxon/Friedman-Nemenyi) como leitura global.
   - Reportar sempre o quarteto completo: **RMSE**, **MAE**, **erro categórico / macro-F1** e **distância distribucional (`sw_score` / Wasserstein)** — para impedir que soluções que apenas encolhem à média vençam despercebidas.

---

## Fase 3 · Roadmap Enxuto de Melhorias Reais no Imputador (5 Experimentos de Alto Impacto)

Em vez de 50 micro-estudos, testar **5 hipóteses estruturais** bem isoladas no protocolo limpo (sobre um conjunto fixo de desenvolvimento com tabelas numéricas, categóricas e mistas, em 20%/40%/60%/80%):

| # | Mudança no Imputador | Problema que ataca | Custo / Complexidade |
|---|---|---|---|
| **M1** | **Treino *single-stage* (remover pré-treino de 300 épocas)** + **mascaramento variável por linha** ($p \sim \text{Uniform}(0.15, 0.75)$ sobre células observadas, substituindo `p_base * (1 - prop_nulls)`). | Elimina washout (T28), corta ~40% do tempo de GPU e corrige o colapso do gradiente em 80% de falta. | Baixo (simplifica o código). |
| **M2** | **Modernização do Transformer:** `LAYERS=4`, `DIM=128` (ou `192`), `HEADS=4–8` (`head_dim=16–32`), `DIM_FEED=4×DIM`, `GELU`/`SwiGLU`, `final_norm="layer"`, `DropPath`/dropout ajustado + **embeddings numéricos periódicos / PLE** (Gorishniy et al., 2022). | Remove o gargalo `DIM_FEED=32` e o MLP numérico primitivo (`electricity`, colunas não-lineares/clínicas) sem depender de JSON por tabela. | Baixo–médio. |
| **M3** | **Arquitetura MAE real (`T15`):** encoder aplica atenção *apenas* nas células observadas (usando `src_key_padding_mask`); decoder leve recebe tokens `[MASK]` + representações do encoder. | Evita que 60%–80% de tokens `[MASK]` poluam a autoatenção nas camadas profundas; melhora regime de alta ausência e reduz FLOPs do encoder. | Médio. |
| **M4** | **Objetivo / cabeça distribucional para numéricas e categóricas:** testar cabeça de distribuição discreta em bins/quantis (estilo HL-Gauss / MaCoDE) ou mistura gaussiana (MDN) vs MSE; investigar perda/regularização para categóricas (atacar `kr-vs-kp`, `credit-g`, `splice`). | Ataca na raiz o colapso à média a 80% (E145/E147), o `sw_score` (E182/E226), o déficit categórico (E61/E209) e abre caminho genuíno para **imputação múltipla *proper*** e incerteza calibrada. | Médio. |
| **M5** | **Refinamento iterativo / condicional em inferência** (2–4 passos preenchendo primeiro células de maior confiança, estilo MaskGIT / difusão discreta) sobre o modelo probabilístico de M4. | Permite capturar correlações entre lacunas da mesma linha (onde E179 falhou) sem depender de modelos externos como TabPFN. | Médio (apenas se M1–M4 entregarem ganho sólido). |

---

## Pontos para Discussão / Resposta do Claude

Ao levar esta auditoria para o Claude revisar, vale pedir respostas diretas e objetivas (sem abrir novos pré-registros antes de alinhar) sobre:

1. **Vazamento `C1`:** existe alguma razão técnica real para *não* corrigir o `StandardScaler`/vocabulário por fold no ramo `--task imputation` em uma nova base limpa?
2. **Padrão de código (`H` vs `K`/`KC`):** por que `src/training/types.py` ainda mantém `DECODE_CHECKPOINT="induced"` e `DECODE_CALIBRATION="auto"` como padrão após a emenda de 2026-12-09?
3. **Contaminação de `E44` e JSONs promovidos:** como o artigo (*Applied Soft Computing*) pretende defender que `pendigits` e `letter` usam JSONs específicos por taxa (inclusive re-executando células de `E44` via ADR 0036/0037) enquanto todos os baselines profundos (TabPFN, MaCoDE, ReMasker) foram rodados sem tuning?
4. **Anomalia de `E176` (`mimic-wide`):** quais colunas explicam o TabPFN v2 ter ficado pior que `hgb` em `natural` e `tmatch`, mas empatado em `mcar`?
5. **Prioridade de pesquisa:** diante de E197/E200/E216/E221 (generalização mista/refutada em 12 tabelas inéditas) e E150 (ganho nulo em mortalidade na MIMIC-IV), qual o argumento para continuar investindo GPU em re-execuções em `H` de estudos antigos (E228–E235) em vez de partir para M1–M4?
