# 3. O Elefante na Sala: Após 235 Experimentos, o Imputador em Si Quase Não Evoluiu

Quando se olha diretamente para `src/` (em vez dos relatórios e ADRs), fica evidente que quase todo o esforço dos últimos dois meses foi gasto em **avaliação, pós-processamento offline, replicações e variações de protocolo**, enquanto o modelo imputador em si continuou com limitações estruturais básicas.

No diff entre o estado de 2026-11-15 (E180) e 2026-12-15 (E235), **nenhum arquivo de arquitetura (`src/embedder.py`, `src/transformer.py`), pré-treino (`src/training/pretraining.py`), pré-processamento (`src/training/data.py`) ou mascaramento (`src/utils.py`) foi melhorado**. As únicas duas flags de treino adicionadas ao decoder em 55 experimentos foram `decode_sw_weight` (refutada/mista em `H`, E223) e `decode_huber_delta` (refutada em `nomao`, E214).

Abaixo estão os **6 gargalos concretos no código atual do imputador**.

---

## 3.1. Transformer padrão subdimensionado e com gargalo extremo no FFN

- **Código:** `src/training/types.py` (linhas 234–240) e `src/transformer.py` (linhas 13–121).
- **Configuração padrão atual:**
  - `DIM = 128`
  - `HEADS = 16` → **`head_dim = 8`** (dimensão por cabeça extremamente pequena para representar interações tabulares ricas).
  - `LAYERS = 2`
  - **`DIM_FEED = 32`** → o FFN interno projeta `128 → 32 → 128`, um **gargalo 4× menor** que `d_model` (o padrão consolidado em Transformers é expansão `2×` a `4×`, ou seja, `256` a `512`).
  - `ENCODER_FINAL_NORM = "none"` por padrão (apesar de o bloco ser pre-norm!).
  - Ativação `ReLU` simples no FFN e nos MLPs.
- **Consequência:** o próprio projeto viu que aumentar para `LAYERS=4, DIM_FEED=256, ENCODER_FINAL_NORM="layer"` gerou ganhos de 4% a 6,5% em `pendigits` e `letter` (E38, E113, E116, E119, E121, E231), mas em vez de buscar uma arquitetura moderna e bem regularizada para todas as tabelas, congelou o gargalo `DIM_FEED=32` como padrão global e criou JSONs manuais só para `pendigits` e `letter`.

---

## 3.2. Embedding numérico primitivo (`1 → 16 → 128` ReLU)

- **Código:** `src/embedder.py` (linhas 220–226).
- **Como funciona hoje:** cada coluna numérica entra em um MLP minúsculo `Linear(1, 16) → ReLU → Linear(16, 128)` (com `HIDDEN_DIM = 16`), sem embeddings periódicos (Fourier) nem *Piecewise Linear Encodings* (PLE, Gorishniy et al., NeurIPS 2022).
- **Consequência direta já observada nos experimentos:**
  - Derrota sistemática em `electricity` (E54): o modelo não consegue representar a coluna `date` (933 níveis numéricos) porque um MLP `1 → 16 → 128` com ReLU sobre um escalar padronizado é suave demais para atuar como tabela de busca/chaves ou capturar não-linearidades de alta frequência.
  - Dificuldade em colunas clínicas multimodais ou fortemente concentradas nos extremos (MIMIC-IV) e em tabelas tabulares com fronteiras abruptas (onde árvores e TabPFN brilham).

---

## 3.3. Pré-treino de 300 épocas desperdiçado em toda execução (washout provado em T28)

- **Código:** `src/training/pretraining.py` (linhas 126–172) e `src/training/types.py` (linha 241: `pretraining_epochs = 300`).
- **Evidência do próprio projeto (`T28`, E49–E53):**
  - O pré-treino não colapsa sob `embedding_normalized`, mas **a etapa de decode (450 épocas) apaga (washout) a representação pré-treinada** e constrói um encoder praticamente igual a partir de pesos aleatórios (`C0 − G` dentro de 1,2%–1,7%, equivalente em `kr-vs-kp`).
  - Tentativas de congelamento ou LR menor no encoder (E50) pioraram o desempenho.
- **Consequência:** mesmo após provar que o pré-treino é amplamente redundante para a imputação, o pipeline **continua queimando 300 épocas de pré-treino** em toda rodada — chegando ao extremo de **960 a 1.343 épocas de pré-treino** em E180 e E225! Nunca foi testada a simplificação óbvia: **remover o pré-treino e consolidar um treino *single-stage* de reconstrução mascarada**, como fazem os imputadores baseados em MAE (ReMasker, MaCoDE, etc.), reduzindo ~35–40% do custo de GPU e da complexidade do método.

---

## 3.4. Regra de mascaramento no treino quebrada em altas taxas de ausência

- **Código:** `src/utils.py` (linhas 60–92):
  ```python
  prop_nulls = null_values.sum(axis=1) / null_values.shape[1]
  p_dynamic = p_base * (1 - prop_nulls[:, None])
  ```
- **O defeito estrutural:**
  - Com `p_base = 0.5` e **80% de ausência** (`prop_nulls = 0.8`), `p_dynamic = 0.5 × 0.2 = 0.10` aplicado apenas sobre os 20% observados. Isso significa que, em média, **apenas ~2% das células da linha** são mascaradas por época (frequentemente caindo no fallback de 1 única célula por linha!).
  - Além disso, o modelo vê sempre a mesma densidade de máscara ao longo do treino (fixada em `p_base = 0.5`), em vez de **sortear a taxa de mascaramento por linha** (ex.: $p \sim \text{Uniform}(p_{\min}, p_{\max})$ sobre as células observadas) para treinar o decoder em múltiplos regimes de contexto disponível.
  - Note a ironia: em E157, o Claude detectou exatamente esse tipo de problema no código de referência do ReMasker — mas nunca corrigiu a fórmula análoga no próprio TRIDENT (`draw_dynamic_mask`).

---

## 3.5. Arquitetura `T15` (MAE verdadeiro — encoder só nos observados) nunca foi testada

- **Código atual (`src/models.py`, linhas 278–280; `src/transformer.py`, linhas 112–121):** todos os tokens `[MASK]` (que a 80% de ausência são **80% da sequência!**) entram no **mesmo encoder** e participam de todas as camadas de autoatenção desde a camada 1.
- **O problema:** a 60%–80% de ausência, a matriz de autoatenção de todas as camadas é dominada por tokens `[MASK]` sem conteúdo informacional (que se diferenciam apenas pelo embedding posicional/especial). Em uma arquitetura MAE real (He et al.; ReMasker; anotada como `T15` em `docs/TASKS.md`, linha 660, desde 30/09/2026!), o encoder aplica autoatenção **apenas sobre as células observadas** (usando `src_key_padding_mask` — que aliás já existe como código morto em `src/transformer.py`, item `H2` do backlog!), e apenas um decoder leve recebe os tokens `[MASK]` para reconstruí-los via cross-attention ou self-attention final.
- `T15` ficou intocada no backlog durante todos os 235 experimentos.

---

## 3.6. Perda puramente pontual (MSE + Cross-Entropy) e déficit categórico sem solução

- **Código:** `src/models.py` (linhas 316–334 e 374–392) otimiza apenas MSE nas numéricas e Cross-Entropy simples nas categóricas.
- **Consequências empíricas acumuladas:**
  - **Colapso à média** em alta ausência (E145, E147) e desempenho fraco na preservação da distribuição conjunta por linha (`sw_score`, E182/E226).
  - **Impossibilidade de imputação múltipla *proper*** (E175, E179): sem modelar variância/distribuição condicional na cabeça de saída (ex.: mistura gaussiana, distribuição discreta por quantis/bins como HL-Gauss / MaCoDE, ou refinamento iterativo/difusão), o modelo só produz médias pontuais.
  - **Déficit categórico não atacado (E61, E209, E200 `splice`, E211):** em tabelas categóricas e mistas (`kr-vs-kp`, `credit-g`, `splice`, `tic-tac-toe`), o TRIDENT perde consistentemente para o TabPFN e tende a super-prever a moda (`E209`). Nenhuma mudança arquitetural ou de perda foi testada para resolver isso (ex.: `label smoothing`, temperature scaling, balanceamento de perda por entropia/cardinalidade, ou interação explícita de features).
