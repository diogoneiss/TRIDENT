# 2. Auditoria das Decisões nos Experimentos Recentes (E145–E235)

Entre 2026-11-05 e 2026-12-15 foram executados **91 experimentos** (E145 a E235). Embora o volume de trabalho seja enorme, a alocação de esforço e GPU seguiu padrões de baixo retorno científico para o objetivo de desenvolver um bom imputador.

---

## 2.1. O longo desvio do "Híbrido com TabPFN / missForest" (~25+ experimentos no total)

### Experimentos envolvidos
- Primeira fase: E60, E66, E69, E74, E82, E89, E90, E91, E93, E95.
- Onda recente: **E162–E174** (13 experimentos consecutivos!), **E178**, **E201**, **E208**, **E211**, **E213**.

### O que deu errado nessa escolha
1. **Contribuição acadêmica rasa:** a regra `table` (ADR 0031, decisão 6) consiste em rodar *ambos* os imputadores (TRIDENT + TabPFN v2 por coluna) e escolher na validação um único peso escalar $w \in \{0, 0.25, 0.5, 0.75, 1\}$ para numéricas e uma escolha binária para categóricas. Isso é um ensemble pós-processado trivial, não uma melhora no TRIDENT.
2. **O ganho não é do TRIDENT:** a própria `docs/adr/0031-an-opt-in-offline-hybrid-output-with-tabpfn.md` (linhas 44–46) registra que *"most of the hybrid's gain over KC is TabPFN's own"*.
3. **Frágil fora do conjunto de desenvolvimento:**
   - Falha sob MNAR forte (`biodeg_probit2p0_60nan`, `spambase_probit_60nan` — E93, E167, E170, E172).
   - Em **E169–E172**, o `crossfit side-pick` (que consumiu centenas de execuções entre `medusa1` e `gorgona8`) acabou **descartado** por não superar o `table_tabpfn` e perder para ele em 2 variantes e no SOFA `tmatch`.
   - Em **E178** (`mimic-wide`), o híbrido apenas escolheu `H` puro (`+0.0000`) — algo que o próprio pré-registro já antecipava antes de rodar.
   - Em **E201 e E211** (tabelas OpenML inéditas), o híbrido `table_tabpfn` ficou **misto** e **perdeu para o TabPFN puro em 4 de 12 variantes categóricas** (`tic-tac-toe_60/80nan`, `splice_20nan`, `cmc_60nan`), mostrando que o ganho nem sequer transfere de forma limpa para novas tabelas categóricas.

---

## 2.2. `mimic-wide` (E176–E180 e E225): diagnóstico de 2 minutos pulado + dias de GPU gastos no problema errado

### O que aconteceu em E176
Em `docs/tickets/mimic/14-wide-table.md` (linhas 93–114), surgiu uma anomalia gritante:
- Em `mimic-wide_natural` (0.6652 vs 0.7644) e `tmatch` (0.9086 vs 0.9662), o **TabPFN v2 ficou pior que a barra simples (`hgb`: 0.6887 e 0.9352)**.
- Porém, sob `mcar` (com o *mesmo* limite de 10.000 linhas de contexto!), TRIDENT (0.7171) e TabPFN v2 (0.7216) **empataram** (diferença `-0.0044`, abaixo da margem de 1%).

### As decisões ruins em sequência
1. **Não diagnosticar a anomalia:** o desfecho de E176 declara explicitamente: *"Why TabPFN falls below the bar on real patterns was not examined."* Em vez de inspecionar o erro **por coluna** (RMSE e MAE — lembrando que no E148 o TRIDENT venceu o TabPFN em RMSE mas empatou em MAE no cardio `0.451 vs 0.451` e **perdeu em MAE** no SOFA `0.493 vs 0.467`!), o projeto seguiu disparando experimentos pesados às cegas.
2. **E178 previsivelmente inútil:** rodou o híbrido sabendo de antemão que o TabPFN estava ~0.10 atrás e que o híbrido provavelmente escolheria `w=1` (deu *refuted: harmless and unneeded*).
3. **E180 — custo desproporcional e escopo expandido sem autorização:** para decompor uma diferença secundária de `+0.015` (E177) entre "linhas" e "passos de otimização", o Claude lançou **27 execuções completas (~3,6 milhões de passos, até 1.343 épocas de pré-treino + 2.014 épocas de decode, estimadas em 1,5 a 5 dias de GPU!)** — e **optou por conta própria por retreinar 18 execuções extras (`F` e `C`)** sem pedir aval prévio (`docs/tickets/mimic/17-wide-table-matched-steps.md`, linhas 13–18: *"Three arms are trained, not one, and this is my choice, not the user's... It costs 18 more runs"*). O resultado final deu *refuted* ("rows").
4. **E225 — repetiu tudo de novo em `H`:** três semanas depois, como E180 havia rodado em `K`, o Claude rodou **mais 27 execuções completas no `mimic-wide` em `H`** (`E225`), obtendo exatamente o mesmo resultado (*refuted: rows*)!
5. **Comparação contra versão superada do oponente:** toda a premissa do `mimic-wide` ("tabela maior que o contexto de 10k do TabPFN v2") já nasce vulnerável: o próprio ticket `mimic/14` (linhas 22–23) registra que o **TabPFN v2.5** (50.000 linhas de contexto) já existe no pacote instalado, cobrindo o fold inteiro.

---

## 2.3. A onda de retrabalho `H` (E214–E235) e o estimador `K → H` (E219–E220)

### O que aconteceu
- Após a ADR 0024 (outubro), o projeto continuou rodando **33 experimentos consecutivos (E181–E213)** usando `K`/`KC` como headline **sem sequer logar `H`** (nem como métrica secundária).
- Quando você questionou em 2026-12-09 (*"Pq nao H, se ele é o 'entregável' válido do projeto?"*), iniciou-se o plano `docs/plans/2026-12-09-h-replication.md` (**E214 a E235 — 22 experimentos**, ainda rodando até E235 em 2026-12-15!):
  - Reexecução de `gas-drift` Huber (E215), `nomao` Huber (E214 — **refutado no primário**), 12 tabelas OpenML (E216 e E221 — **E197 refutado, E200 misto**), `biodeg` (E217), encoder maior off-MCAR e 20nan (E218, E229, E231), `gas-drift` vs TabPFN (E222), perda sliced Wasserstein (E223 — **bloco E184 refutado, E185 misto**), MAR `kr-vs-kp` (E224), `mimic-wide` steps (E225), sliced Wasserstein + TabPFN (E226), forest downstream (E227 — **sem diferença no ganho geral de imputar vs deixar lacunas**), mapas de oclusão (E228, E233, E234, E235 — 4 experimentos só re-medindo interpretabilidade em `H`!), PR AUC downstream (E230) e confirmação vs missForest (E232).
  - **E219 e E220:** chegaram a tentar treinar um **estimador estatístico para prever o `H` a partir do `K`/`KC`** (*"width not met at any level"* em E220)!

### O problema estratégico
Em vez de usar a constatação de 09/12 como ponto de corte para **consertar o padrão no código (`H` + correção do leakage `C1` + melhoria do modelo)**, o projeto entrou em modo burocrático de re-executar 20 experimentos antigos sobre a **mesma arquitetura fraca e com o mesmo vazamento `C1` ainda presente**.

---

## 2.4. Imputação Múltipla ad-hoc (E175, E179)

- Em **E175** e **E179** (`scripts/experiments/joint_draws.py`), tentou-se produzir imputação múltipla (*Rubin proper*) colando ruído residual marginal, cópula gaussiana e MC-dropout encadeado sobre um regressor MSE determinístico.
- **Resultado:** ambos falharam em ser *proper* — a cobertura de coeficientes angulares (slopes) a 80% ficou entre **0.19 e 0.69** (alvo nominal: 0.95).
- **Diagnóstico:** um modelo treinado apenas com perda MSE pontual não estima a distribuição condicional conjunta $p(x_{\text{miss}} \mid x_{\text{obs}})$. Sem mudar o objetivo/cabeça do modelo (saída probabilística, quantis/bins ou processo generativo), remendos no tempo de inferência dificilmente produzem intervalos válidos.

---

## 2.5. ReMasker *clean-room* (E157–E161)

- A implementação própria em `src/training/remasker.py` teve um bug sério de mascaramento em **E157** (mascarava ~0% das células observadas a 80nan), exigindo refazer em **E158**.
- Em **E158–E159**, o ReMasker sem tuning foi comparado contra **K (oráculo)** — e ainda assim atingiu o limiar da faixa forte (`4 de 12`, vencendo em `pendigits` e `letter` 40/60nan, justamente as variantes onde o TRIDENT rodava JSONs customizados das ADRs 0036/0037).
- Em **E161** (MIMIC-IV natural), o ReMasker pontuou **1.62 e 1.76** (muito pior que a média = 1.0) porque o escalamento min-max (`src/training/remasker.py`, linhas 163–174) combinado com saída `tanh/2 + 0.5` e 600 épocas sem dropout/early stopping explode em colunas assimétricas acumuladas em zero (vasopressores, troponina, lactato). Ainda assim, o colapso foi fixado como frase de tese sem checar se uma normalização mais robusta ou early stopping o eliminaria.

---

## 2.6. Sinais críticos de generalização e utilidade downstream ignorados na direção de pesquisa

Os últimos 90 experimentos produziram **quatro alertas empíricos claros** de que o imputador atual precisa evoluir arquiteturalmente, não de mais validações marginais:

1. **Tabelas OpenML inéditas (E197, E198, E200, E216, E221):** o desempenho do TRIDENT **não generaliza de forma uniforme** fora das 9 tabelas originais — perdeu até para a média em `climate-model-simulation-crashes` (4/4 taxas), perdeu em `wall-robot-navigation` e perdeu 4/4 em `splice` (categórica).
2. **MIMIC-IV mortalidade real (E150):** nas lacunas clínicas reais da UTI, os preenchimentos do TRIDENT não melhoraram a predição de óbito sobre a média/moda (`+0.0014` e `+0.0020` de macro-F1).
3. **Classificador downstream (Random Forest) em `H` (E186–E196, E227):** preencher com o TRIDENT não gera ganho pooled detectável sobre simplesmente deixar as lacunas sem preencher (`E227`: *"call 1 no difference"*), chegando a piorar em tabelas categóricas (`kr-vs-kp`, `credit-g`). Além disso, foram gastos **6 experimentos (E192–E196, E224)** perseguindo uma oscilação específica de um único sorteio MAR em `kr-vs-kp`.
4. **Déficit categórico e perda Huber/SW:** `E209` apenas reafirmou o diagnóstico de `E61` sem propor alavanca; `E184/E185/E223` (`sw_weight`) falharam em `H`; `E212/E214/E215` (`huber_delta`) ganharam em `gas-drift` e foram **refutados na confirmação em `nomao` (E214)**.
