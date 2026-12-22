# Auditoria adversarial: pré-treino com `[NULL]` + `[MASK]` e propensão de ausência (Caminho 1)

- **Data:** 2026-12-22 (GMT-3). Modo exploração: sem ticket, ADR ou pré-registro.
- **Objeto:** a proposta de dois estágios (valor + propensão no pré-treino; IPW na perda, cabeça de propensão como regularizador e/ou termo de seleção no decode) sobre o `B2`.
- **Fontes lidas:** `origin/feat/imputation-task@81d9fee` (o checkout local está 23 commits atrás), os ramos `origin/feat/decoder-null-query@58f430c` e `origin/feat/decode-mask-propensity`, o log E31–E238, ADR 0014 e 0039, os relatórios `e236-*`, `e237-*`, `e238-*`, e a wiki (`synthesis/null-token-embeddings-x-mnar-identification`, `synthesis/masked-embedding-reconstruction-x-null-token-embeddings`, fichas de Yang, Shannon, Marformer, Knockout, DuETT, not-MIWAE, GNR, Li et al.).
- **Método:** seis auditorias independentes (identificação, equivalência de estimadores, forma dos tokens, headroom e premissas, literatura, teto de oráculo), dois desenhos concorrentes e dois refutadores. Scripts e saídas das simulações em `%LOCALAPPDATA%\Temp\claude\s\956866396532\scratchpad\` (`ident/`, `ipw_lens/`, `tilt_gate/`, `design/`, `verify_math/`).
- **Alvo (decisão do usuário, 2026-12-22):** MNAR sem autocensura; self-masking fica como análise de sensibilidade. A seção 5 foi reescrita para isso.
- **Limite de toda a evidência nova:** as simulações são quadraturas, médias em bins ou um análogo com HGB. **Nenhum número novo aqui é do B2.** Onde o repositório já mediu, cito o experimento.

---

## 1. Veredito

**Não construa o Caminho 1 como está escrito.** Dos três elos entre os estágios, dois são inertes para o estimando da cabeça de valor e o terceiro só funciona comprando uma hipótese não testável que é danosa quando falsa. Dois estágios defendem contra uma falha que os registros não mostram.

1. **(a) IPW na perda** não muda o minimizador quando $\hat\pi$ é função do mesmo contexto que a cabeça de valor lê, e $1/(1-\pi)$ é o peso errado para as células avaliadas (o certo é a razão de chances $\pi/(1-\pi)$). Em expectativa é o mesmo objetivo ponderado do E65, com mais variância.
2. **(b) Cabeça de propensão como regularizador** não altera o estimando; é uma aposta de amostra finita. Como pretexto, valor + presença em `[MASK]` já está publicado (DuETT, MLHC 2023).
3. **(c) Termo de seleção** é o único elo que move o preenchimento em direção à população $M=1$. Exige uma restrição de exclusão (self-masking puro) que os dados não testam; se a verdade for MAR, o viés é de +1,07 DP no caso analítico.
4. **O que a separação `[NULL]`/`[MASK]` compra de fato** é condicionar no padrão de lacunas $M_{-j}$. Isso só corrige o B2 sob dependência entre colunas com alvo ignorável (a lacuna de uma coluna informa o valor de outra). Nenhum gerador do repositório produz esse mecanismo; ele passou a ser o alvo do plano (seção 5).
5. **A proposta mira onde o B2 já lidera e onde o benchmark não consegue premiá-la.** O maior déficit replicado do B2 é MCAR em tabelas pequenas contra o TabPFN v2 (`impute_score` +2,5%, 3/20/25; MAE +7,0%), onde $\pi$ é constante.

O que sobra vale um teste barato, em ordem de custo (seção 5). No alvo novo a previsão é que a leitura do padrão apareça e que o imposto do regime `[NULL]` decida se ela vira ganho.

---

## 2. Auditoria das premissas

| # | Premissa | Veredito | Evidência |
|---|---|---|---|
| P1 | Protocolo congelado e sem vazamento, com seeds inéditas 7001–7003 | exagerada | Pré-processamento por dobra, leitura H e configuração única: certo (ADR 0039). Mas o B2 foi **escolhido** na ablação do Bloco 2 do E236 nessas seeds ("selection data, not evidence"), o E237 é replicação em tabelas vistas, as seeds estão gastas, e as tabelas MIMIC têm corte de percentis sobre a coorte inteira antes das dobras. |
| P2 | B2 vence os 9 clássicos em todos os blocos | exagerada | Medianas de `impute_score` favoráveis nos quatro blocos. Por tabela no Bloco 1 fica atrás de pelo menos um clássico em `climate-model`, `splice`, `wdbc` e `diabetes`. Em `dist_score` HGB (+10,8%, 17/8/23), LightGBM (+4,1%, 16/11/21) e MaCoDE (+9,4%, 18/9/21) estão à frente em mais variantes do Bloco 1. |
| P3 | Vence ReMasker 51/4/1 e MaCoDE 68/9/1 | exagerada | A aritmética confere. Os rivais não foram ajustados; ReMasker falta em 4 das 12 tabelas do Bloco 1 e na MIMIC; MaCoDE tem `dist_score` melhor em 21 de 48 variantes do Bloco 1. |
| P4 | Vence not-MIWAE em MNAR (2/1/1, SW −17,5%) | exagerada | Números conferem, mas 2/1/1 é o mínimo da regra; o B2 perde em `vehicle` (+5,4%). É também a única evidência direta do repositório sobre um termo de seleção, e ela é mista. |
| P5 | Placar contra o TabPFN v2 | exagerada | Perdas confirmadas. SW mediano favorável nos quatro blocos (descritivo). "Tabelas grandes": Bloco 2 −0,6%, 4/10/2, pior em `pendigits_20nan` (+4,3%). MIMIC contra o TabPFN com 20% de NaN no contexto: −0,7% (1/2/0), MAE +6,1%. A vantagem de 419–1.532× é só do passe de inferência: no tempo total (ajuste + imputação) o TabPFN v2 leva 0,08× a 0,59× do B2 (`e236-timing.md`). |
| P6 | O pré-treino de 2 estágios **falhou** contra o B2 | exagerada | 0/11/5 é o Bloco 2, onde o B2 foi escolhido. Fora dele: Bloco 1 1/46/1 (B2 nominalmente atrás, +0,3%), Bloco 4 0/6/0, e na exploração o `b2-pretrain` ficou à frente (−0,56%, MAE p 0,004). A ADR 0039 diz "no difference detected". Pré-treino e épocas de decode (450 contra 750) mudaram juntos. |
| P7 | E65 refutado (0/6/6 MAR, 0/7/5 MCAR) | confirmada | Log L2351. Rodou na receita de outubro; `MASK_RULE=row` recusa `DECODE_MASK_WEIGHTING=propensity` (`types.py` L443). |
| P8 | `null_query` perdeu 8/8 **por causa do mismatch de tokens** | números confirmados, causa refutada | 8/8, +2,1%, uma seed, nenhum intervalo por variante exclui zero. Mas no `58f430c` as lacunas ficam `[NULL]` no treino **e** em toda leitura induzida: ele foi avaliado na forma em que treinou. É evidência de um custo de ~2% do regime `[NULL]` com uma camada extra, não de mismatch. |
| P9 | "O estágio 2 apaga o estágio 1" (E50/E52) | exagerada | E53: o decode mantém CKA 0,40/0,60 com o início pré-treinado e "both starts end at about the same score". O encoder congelado pré-treinado bate o aleatório (−53%, −16%), mas o decode completo do zero chega ao mesmo lugar (C0 − G ≤ +1,7%). Os dados mostram **redundância**: o decode aprende sozinho o que o pré-treino dava. Congelar ou reduzir LR ataca uma falha que não ocorreu. |
| P10 | E67/E81/E235 mostram que ler o padrão de lacunas não compensa | exagerada | A leitura induzida mostra **toda** lacuna como `[MASK]`, qualquer que seja o token de treino (`decoding.py` L736, `as_mask=True`). O braço `null` foi avaliado sem nenhum `[NULL]` na entrada: mede em boa parte o descasamento da vista. Avaliado na forma treinada (Mx do E45/E46, coluna a coluna), o déficit no dial do `biodeg` cai de +0,021 (MCAR) para −0,006 no slope 2,0. Resta, porém, um custo com a forma casada: população `masked` do E32 (mask melhor em 10 de 21, pior em nenhuma) e ~+0,02 sob MCAR no Mx. |

**Dois pontos da wiki que esta auditoria contradiz** (não editei a wiki): a frase "reading it does not pay" (E235; Insight 8 da síntese de masked-embedding) não é sustentada pelo que foi medido; e a síntese diz que o TRIDENT lê o padrão, o que vale para o pré-treino do v1 e não para o B2, que funde lacuna e célula escondida num único token.

---

## 3. Onde a proposta quebra

Notação: $M_{ij}=1$ ausente; $O$ o conjunto observado da linha; $S$ o conjunto escondido; $c$ o contexto visível.

### 3.1 O que cada cabeça estima

- **B2** (lacunas e escondidas compartilham `[MASK]_j`): $f^*_j(c)=E[X_j\mid x_V,\ V\text{ visível},\ j\text{ escondida e observada}]$, uma mistura sobre padrões estritamente mais ricos que o visível. O padrão da própria linha de teste tem peso zero. O B2 não é cego ao padrão, é **diluído**: um `[MASK]_k` é lacuna real com pureza $\kappa_k=\pi_k/(\pi_k+(1-\pi_k)\bar p)$, 0,77 a 60% de ausência e 0,36 a 20% ($\bar p\approx 0{,}46$ sob $U(0{,}15,\,0{,}75)$).
- **Caminho 1, estágio 1** ($S$ independente de $M$): $E[X_j\mid x_{O\setminus S},\,M_{\bar S},\,M_j=0]$.
- **O que é avaliado:** $\tau_j=E[X_j\mid x_O,\,M,\,M_j=1]$.

Os dois primeiros igualam $\tau_j$ sob MCAR e sob MAR com drivers sempre observados (a família `marf`). Nenhum iguala sob self-masking ou MAR com driver ausente. Só a versão com `[NULL]` iguala sob dependência entre colunas com alvo ignorável. **Nenhum token, estágio ou amostragem remove o descasamento de fundo: a supervisão está em $M_j=0$ e a pergunta em $M_j=1$.**

### 3.2 IPW na perda

- **Invariância do minimizador.** Para qualquer $w(c)>0$ mensurável na entrada da cabeça, $\arg\min_f E[w(c)(X_j-f(c))^2\mid M_j=0]=E[X_j\mid c,M_j=0]$. Como o Caminho 1 define $\pi_{ij}$ exatamente no contexto visível, o peso não move o ótimo; só realoca capacidade e reduz a amostra efetiva.
- **A exceção, que os dois desenhos descartaram pelo motivo errado.** Se o decode usar a vista do B2 (tudo `[MASK]`) e $\hat\pi$ vier de um modelo que lê o padrão ou a linha inteira, o peso não é mensurável na entrada do aluno e **move** o ótimo: num brinquedo de co-ausência o viés cai de −0,374 para −0,094 e o RMSE de 0,804 para 0,705 (leitura com padrão: 0,696). É o mesmo regime em que o `[NULL]` ajuda, e só ele.
- **Peso errado.** $1/(1-\pi)=1+\pi/(1-\pi)$ repondera para todas as células; a população avaliada (ausentes) pede só as chances. No brinquedo com driver escondido: viés −0,384 sem peso, −0,133 com $1/(1-\pi)$, −0,003 com as chances.
- **Relação com o E65.** O E65 escondia a célula com probabilidade $\propto \hat\pi/\overline{\hat\pi}$ e usava perda sem peso: em expectativa, o mesmo peso por alvo. Diferem na lei dos contextos, na forma do peso (limitado contra ilimitado) e na variância: ponderar tem 5 a 14 vezes a variância de gradiente de amostrar, no brinquedo. O E65 usou a forma de menor variância e perdeu. Ele não refuta inclinações mais fortes, mas é evidência direta contra (a), e a causa da sua perda sob MCAR (5 de 12) nunca foi isolada.
- **Variância a 60–80%.** ESS/n de Kish dos pesos por chances nas tabelas MAR do repositório: 0,40–0,48 a 60nan e 0,28–0,36 a 80nan. No gerador MNAR do repositório, slope nominal 2: 0,17 a 60% e 0,01 a 80%. O clip só recupera amostra efetiva removendo a correção.
- **MCAR.** $\hat\pi$ ajustado não é constante: reproduzi o espalhamento de 0,11–0,27 anotado em `mask_propensity.py`. A 80nan perde-se até 28–38% das células efetivas.
- **$\hat\pi$ como entrada ou viés de atenção:** é função determinística do estado do encoder, logo $I(X_j;\hat\pi_j(c)\mid c)=0$. Não acrescenta nada. O único bit novo seria "lacuna real", que a ADR 0014 removeu.

### 3.3 Cabeça de propensão

- Com $S\perp(X,M)$ a BCE converge para $\pi^*_j(c)=E[\pi_j(X)\mid c]$. Ela fixa o peso da mistura $p(x\mid c)=(1-\pi^*)p_{obs}+\pi^*p_{mis}$ e **não diz nada sobre $p_{mis}$**.
- Sob self-masking as outras colunas mal predizem a máscara (correlação $\hat\pi$–$M$ de +0,06 no análogo); sob `marf` predizem bem (+0,40 a +0,50), justamente onde não há nada a corrigir.
- **Anti-vazamento.** A regra atual (`draw_row_mask`) esconde só observadas. Se "toda lacuna entra em $S$" e as observadas entram com probabilidade $p_i$, a cabeça aprende o amostrador: chances verdadeiras vezes $1/p_i$. Ou se amostra $S$ por célula sem ler `null_values`, ou se usa o offset conhecido $-\log p_i$.
- Sob MCAR o alvo é a constante da coluna; como $M_{ij}$ é um rótulo fixo da linha visto por 750 épocas, o encoder pode memorizar linhas e injetar ruído no tronco. Diagnóstico: BCE de treino abaixo da entropia da taxa-base com BCE de validação acima.

### 3.4 Self-masking: o que é identificável

- Com $\operatorname{logit}\pi_j=a+b\,x_j$: $p(x_j\mid c,M_j=1)\propto p(x_j\mid c,M_j=0)\,e^{b x_j}$, e a diferença entre o alvo e o que a cabeça aprende é $K'_c(b)-K'_c(0)\approx b\,s_0^2(c)$. Cresce com a variância residual: desprezível em colunas bem preditas.
- **Não identificação:** para qualquer lei candidata $q(x_j\mid c)$ dos ausentes existe um mecanismo que reproduz a mesma lei observada. Capacidade, tokens e estágios não ajudam; só uma hipótese.
- **A hipótese que compra identificação** (Li et al. 2023, pela wiki): $M_j\perp X_{-j}\mid X_j$. Então $\operatorname{logit}\pi^*_j(c)\approx a'_j+b_j\,\mu_0(c)$: o slope é o de uma regressão logística do indicador de lacuna na **própria predição do modelo**. Não precisa de cabeça de propensão nem de segundo token. Verificado por quadratura: slopes 0,500 / 0,852 / 2,006 para 0,5 / 0,85 / 2,0 verdadeiros; o preenchimento $\mu_0+\hat b\,s_0^2$ mantém 90–100% do ganho de oráculo num mundo gaussiano.
- **Preço:** se a verdade é MAR num correlato, a mesma regressão devolve $b=c/\rho$ e um deslocamento de +1,07 DP (RMSE 1,333 contra 0,800). No análogo: `kc2` marf +7,9% de RMSE e +64% de MAE. Nenhum portão testado separa MAR de self-masking.
- **Verossimilhança de seleção identificada só pela forma** (gaussiana × logística, estilo not-MIWAE) lê assimetria como seleção: em dados MCAR assimétricos o perfil sobe até a borda da grade, com média implícita dos ausentes 2,2 DP abaixo da observada. É por aqui que o Caminho 1 degradaria MCAR, e os exames da MIMIC são assimétricos.

### 3.5 Forma dos tokens na inferência

Um trilema: (i) $S$ independente de $M$, (ii) inferência em um passe dentro da distribuição de treino, (iii) `[NULL]` visível como contexto. No máximo dois valem numa única vista. Toda lacuna precisa estar em $S$ para ser lida, então um passe mostra zero `[NULL]`; uma linha de treino tem essa forma com probabilidade $E[p^g]$: $3{,}0\times10^{-3}$ com 12 lacunas, $2\times10^{-6}$ com 34.

| Protocolo de inferência | Descasamento | Passes | Já medido |
|---|---|---|---|
| Todas as lacunas como `[MASK]` | nenhum `[NULL]` na linha; fora do suporte, salvo se o treino for o do B2 | 1 | E67, E81, E235 (braço null fora de forma) |
| Todas como `[NULL]`, lendo o valor ali | a cabeça de valor nunca foi treinada em `[NULL]` | 1 | E01 (1,5–2,0 em `kr-vs-kp`) |
| Uma coluna por vez, resto `[NULL]` | só densidade (nenhuma observada escondida) | um por coluna com lacuna | E31; Mx do E45/E46 |
| $K$ partições das lacunas | densidade; a 20nan a fração de `[MASK]` (0,05) é cauda do treino | $K$ | nunca |

Uma **mistura de vistas no treino** (parte das linhas como B2, parte com lacunas em `[NULL]`) satisfaz cada par numa fração das linhas. É a única saída de um passe, e nunca foi rodada.

**Bloco clínico.** Com um painel inteiro ausente, o padrão "$j$ observado, resto do bloco ausente" quase não ocorre: a leitura com `[NULL]` extrapola (positividade falha). O token único do B2 tem suporte (um bloco de 5 é escondido inteiro com probabilidade ~5%).

### 3.6 O benchmark consegue premiar isso?

- **`mimic-*_natural`** não tem irmã completa: só a população `masked` é avaliada, isto é, células observadas escondidas ($M=0$). Uma correção MNAR correta seria lida como regressão. Já a leitura com padrão tem ali o estimando avaliado, então `natural` é alvo legítimo para a separação de tokens e só guarda de "sem dano" para a seleção. O prior empírico é adverso (o `null_query` perdeu em `mimic-sofa_natural`).
- **`tmatch`** transplanta padrões para linhas completas: no máximo MAR.
- **`marf`** tem 30% de colunas completas como drivers, nunca ausentes: o teto de qualquer método ciente do mecanismo é 0,0%. O Bloco 3 não rodou controle pareado; o E64, que rodou, não achou efeito do mecanismo em 11 de 12.
- **`probit_60nan`** é a única família em que uma correção MNAR é pontuável. O gerador não é probit: sorteia uma contagem fixa sem reposição com pesos $\Phi(0{,}5z)$ e `OFFSET = 0`. O slope efetivo é 0,25 / 0,38 / 0,46 a 20 / 60 / 80%.

### 3.7 Há o que ganhar?

| Cenário (slope 0,5, 60%) | Teto de RMSE sobre um imputador treinado em observadas |
|---|---|
| Colunas gaussianas, $R^2$ 0 / 0,3 / 0,6 / 0,9 | 14,7% / 10,9% / 6,6% / 1,8% (quase tudo é uma constante por coluna) |
| `kc2_probit_60nan`, constante ajustada com a verdade | 1,9% |
| `spambase_probit_60nan`, idem | 1,1% |
| Estimador implantável, `kc2` / `spambase` | ~0% / 0,7% |
| MAR (`marf`), MCAR | 0,0% |
| MNAR entre colunas | até 1,4% pelo mecanismo; +0,9% a +8,5% pela visibilidade do padrão |

Consistente com E72/E73: o único isolamento limpo de um termo de mecanismo comprou ~2% em `vehicle` e nada em `biodeg` ou `spambase`. A literatura independente (Zhou 2024; Shades-of-Null) não mostra imputadores MNAR batendo os que assumem MAR fora de mecanismos sintéticos casados, e os modelos de seleção pagam sob MCAR.

---

## 4. O desenho mais forte nesta linha

**Recomendação: estágio único sobre o B2, modelando a lei observada $p(x_{obs},m)$ com duas cabeças e duas leituras, mais um dial de seleção opcional.** Minha previsão é que ele não passa da barra no conjunto de exploração; o desenho existe para que o teste, se rodado, seja atribuível.

### 4.1 Papéis

| Token | Significa | Treino | Inferência |
|---|---|---|---|
| valor visível | $M=0$, $X=x$ | contexto | contexto |
| `[NULL]_k` | evidência $M_k=1$ | lacuna real fora de $S$, só na vista P | lacunas não consultadas no passe (leitura P) |
| `[MASK]_j` | consulta: $M_j$ e $X_j$ ocultos | toda célula em $S$ | lacunas consultadas no passe |

### 4.2 Amostragem de $S$ (por linha e época)

- $v_i\sim\mathrm{Bern}(\rho)$.
- **Vista U** ($v_i=1$): o B2 sem alteração (`draw_row_mask`, lacunas como `[MASK]`).
- **Vista P** ($v_i=0$): $p_i\sim U(0{,}15,\,0{,}75)$; $S_{ij}\sim\mathrm{Bern}(p_i)$ i.i.d. sobre **todas** as $d$ células, sem ler `null_values`; se $S_i=\emptyset$, uma coluna uniforme. Sem o reparo "manter uma visível", que lê $M$.
- Sorteios da vista P num gerador privado `(seed, fold, epoch)`, para que o fluxo global seja o do B2 quando $\rho=1$.

### 4.3 Perda

$$L=\frac{1}{|H|}\sum_{j\in S_i,\ M_{ij}=0}\ell_j\big(x_{ij},\hat\mu_j(c_i)\big)\;+\;\frac{\lambda}{|S|}\sum_i\sum_{j\in S_i}\mathrm{BCE}\Big(M_{ij},\ \sigma\big(g_j(\mathrm{sg}_\gamma h_{ij})-v_i\log p_i\big)\Big)$$

com $\mathrm{sg}_\gamma h=\gamma h+(1-\gamma)\,\mathrm{stopgrad}(h)$ e $\ell_j$ o MSE/CE do B2. O offset $-\log p_i$ corrige as chances nas linhas U, onde toda lacuna está em $S$. Checkpoint **e scheduler** leem só o termo de valor da validação.

### 4.4 Inferência

- **Leitura U (padrão):** um passe, forma do B2.
- **Leitura P:** as lacunas da linha são repartidas ao acaso em $K=4$ grupos; o passe $k$ mostra o grupo $k$ como `[MASK]` e o resto como `[NULL]`. Cada lacuna é lida uma vez.
- **Portão por coluna:** a coluna $j$ usa a leitura P só se, na máscara de validação da dobra, a diferença pareada de perda U − P exceder 1% com $z>2$. Onde o padrão "$j$ observado, resto do bloco ausente" tiver menos de 20 linhas de treino, cai na leitura U.

### 4.5 MCAR

Identidade exata com o B2 em dois casos só: flags desligadas; e $\rho=1,\ \gamma=0$ (a cabeça é uma sonda). Teste unitário em CPU: os preenchimentos igualam os do B2 em 0,0 e a BCE de validação da cabeça se moveu. Para $\rho<1$ **não há exatidão**: o tronco viu linhas com `[NULL]`, e o braço correspondente mede o custo.

### 4.6 O que fica de fora, e por quê

- **Dois estágios:** os registros mostram redundância, não apagamento (P9).
- **IPW com $\hat\pi$ do mesmo contexto:** inerte (3.2). Único braço admissível, e só no controle entre colunas: B2 com pesos por **chances** de uma propensão *cross-fitted* que lê o padrão, média 1 por coluna, temperada ($w^\gamma$, $\gamma\in\{0{,}5,\,1\}$), clip no peso normalizado, ESS registrado.
- **$\hat\pi$ como entrada ou viés de atenção:** sem informação nova.
- **Verossimilhança de seleção identificada pela forma:** alucina seleção em colunas assimétricas.

### 4.7 Dial de seleção (opt-in, nunca padrão)

Sob $M_j\perp X_{-j}\mid X_j$: $\hat b_j$ é o slope da regressão logística de $M_{ij}$ em $\hat\mu_j(c_i)$ nas linhas de validação, e o preenchimento é $\hat\mu_j+\hat b_j s_j^2$, só para células numéricas. $b_j=0$ é o B2. É uma **curva de sensibilidade** (pattern-mixture $\delta$), não um ganho de acurácia: danosa sob MAR, sem forma para categóricas, e na MIMIC natural só pode piorar o escore. Calibração esperada em colunas gaussianas: slope ~0,41 / 0,60 / 0,85 a 20 / 60 / 80% (nominal 0,5), ~2,2 (nominal 2,0), 0 nos gêmeos MCAR. Se houver portão, que seja não ponderado ou com teste sanduíche: o LR ponderado dispara em 2–5% das colunas MCAR contra 0,1% nominal.

### 4.8 Flags e hiperparâmetros (todos desligados por padrão)

`GAP_VIEW_MIX` $=1-\rho$ (0; braço 0,5) · `PROPENSITY_HEAD` off | probe ($\gamma=0$, $\lambda=1$) | joint ($\gamma=1$, $\lambda=0{,}1$) · cabeça `Linear(128,64)–GELU–Linear(64,1)` · `PVIEW_PASSES` 4 · `SELECTION_DIAL` off.

### 4.9 Anti-vazamento por dobra

Scaler, vocabulário e bins do PLE: treino da dobra (B2). Cabeça: linhas de treino. Portão, $\hat b_j$, $s_j^2$: validação. Linhas de teste só entram como entrada; a partição vem de gerador com seed. Teste de perturbação (como no `58f430c`): trocar $(M_{ij},X_{ij})$ para $j\in S$ numa linha P não altera nenhuma entrada.

### 4.10 Custo de implementação

Seis arquivos sob o portão estrito do mypy: `src/utils.py` (`draw_row_mask` não devolve as taxas), `src/embedder.py` (`EpochMasker.apply` usa `masked_positions` e mantém `null_flags`: lacuna em $S$ precisa de campo próprio em `EncodedTable`), `src/models.py` (BCE em `TridentDecoder.forward` **e** em `_batched_loss`), `src/training/decoding.py` (`shown` é uma função para a tabela inteira; a mistura pede por linha), `types.py`, `config.py` (`complete_configuration`, senão o `cell.py` recusa as chaves). Hoje não existe BCE, peso por célula nem cabeça de propensão em nenhum dos quatro ramos.

### 4.11 Novidade para um periódico Q1

| Componente | Trabalho mais próximo | Leitura de um revisor |
|---|---|---|
| Valor + presença em `[MASK]` | DuETT (MLHC 2023); VIME como ancestral | já publicado |
| IPW na perda de reconstrução | Shannon et al. (chances, clip, têmpera; ~3% de ganho, concentrado em modelos mal especificados); MISS (ICDE 2025); Schnabel 2016 | já publicado |
| Cabeça de ausência como regularizador | MIRACLE, GNR, DARN | incremental |
| `[NULL]` e `[MASK]` distintos | Knockout (TMLR 2025), MaskTab, AID-MAE | incremental, com evidência negativa no próprio repositório |
| Termo de seleção com hipótese nomeada num Transformer mascarado discriminativo | não encontrado (confiança média) | o único item defensável |

A contribuição que um revisor consegue checar é "imputador consistente sob a hipótese A, com teste de que recupera a inclinação quando A vale e de como degrada quando não vale", não "arquitetura de dois tokens". As referências acima vêm das fichas da wiki e de busca; não reli os artigos.

---

## 5. Plano e critério de Go/No-Go (alvo trocado em 2026-12-22: MNAR sem autocensura)

Decisão do usuário, 2026-12-22: o alvo deixa de ser self-masking e passa a ser **MNAR sem autocensura** (a lacuna de uma coluna depende do valor de *outra* coluna, que também pode faltar). Self-masking, o dial e o TRIDENT-SM ficam como análise de sensibilidade, sem portão (5.7). Esta seção substitui o smoke test anterior, cujo `xcol` era só um controle positivo.

Por que este alvo: sob positividade, é uma classe MNAR cuja lei completa é identificada sem coluna-sombra e sem forma paramétrica para o mecanismo (Nabi et al. 2020; Malinsky et al. 2022, pela wiki; outras classes identificadas, como grafos de padrões e o modelo de Li et al., pedem mais), então um ganho é aprendido dos dados e não assumido; é onde `[NULL]` como contexto muda o estimando (3.1); e é o braço que a wiki já tinha agendado e nunca rodado (t84, 2026-11-20).

Só tabelas de exploração; seeds **11 e 12** (regra de extensão única em 5.5); `config=b2`, `stage=explore`. Cada braço tem o seu nome de experimento, `nsc-b2` e `nsc-null`: o `cell.py` usa o nome como diretório e os leitores ficam só com a rodada mais nova por variante e seed, então um nome só faria um braço esconder o outro.

### 5.1 Mecanismo e gerador

Família `nsc` em `datasets/mnar_family.py`, reusando `hide()`. **Escrita em 2026-12-22**, com testes em `tests/unit/test_mnar_family.py`; nada foi commitado:

- As colunas numéricas são pareadas por posição, (0,1), (2,3), …; uma opção `--pairs a:b` fixa os pares à mão. A coluna $j$ perde `round(n·pct)` células, sorteadas sem reposição com pesos $\Phi(\text{slope}\cdot z_{k(j)})$, $k(j)$ o parceiro e $z$ padronizado na tabela completa.
- Nenhuma coluna dirige a própria lacuna, e cada coluna tem seu fluxo (`SeedSequence([seed, j])`), logo os indicadores são independentes dado $X$: sem autocensura e sem coluders, o modelo *block-parallel* de dois blocos.
- Colunas categóricas e a coluna ímpar que sobrar ficam fora do mecanismo, com a mesma contagem em posições uniformes.
- **Gêmeo MCAR:** a mesma família com slope 0 (pesos constantes), mesmas colunas, contagens e seed. Nomes: `<base>_nsc<slope>_s<seed>_<pp>nan`, gêmeo `<base>_nsc0p0_s<seed>_<pp>nan`.
- **Checagens de aceitação impressas pelo gerador:** AUC do driver para a lacuna; deslocamento do driver entre lacunas e observadas; razão de chances dos dois indicadores de cada par dado $X$, que deve ficar perto de 1 (wiki, `missingness-mechanisms`, checagem do braço t84); $R^2$ de cada alvo a partir do resto, porque o teto escala com a variância residual; e a fração observada no decil mais alto do driver, como medida de positividade.

Como o sorteio é de contagem fixa, isto não é um probit exato (mesma ressalva do `generate_mnar.py`).

O que o código faz além do texto acima:

- **Registro dos pares.** Ao lado de cada variante o gerador grava `<variante>.nsc.json` (driver de cada coluna pareada e colunas uniformes). O `nsc_read.py` não roda sem ele; como o diretório de dados é ignorado pelo git, o registro tem de ser copiado junto com a variante.
- **Tipos das colunas** vêm de `datasets/categorical_columns/<base>.txt`, como no treino: `day` da `electricity` é categórica e fica uniforme; `kc2` não tem arquivo, então todas as suas colunas são numéricas.
- **Razão de chances:** Mantel–Haenszel dentro de caixas dos quantis dos dois valores do par (de 2 a 10 por variável), não uma regressão nem condicionada à linha inteira. Só informa em tabela grande: na `electricity` fica entre 0,98 e 1,05; em `kc2` (caixas 4×4) vai de 0,73 a 1,28 **também no gêmeo MCAR**, por ruído e por dependência que sobra dentro da caixa. Lê-se contra o gêmeo.
- **$R^2$:** `HistGradientBoostingRegressor` (100 iterações), 3 dobras embaralhadas, no máximo 20.000 linhas.
- **Leitura da tabela completa com `float_precision="round_trip"`**, só nesta família: o leitor padrão do pandas pode errar o último dígito de um float longo (as tabelas da MIMIC guardam float32), a variante sairia escrita diferente da tabela completa e o carregador do treino a recusaria. Visto num substituto (`mimic-cardio-toy`), não na `mimic-sofa-donor`.
- **Fim de linha LF em todo sistema.** No Windows o `write()` antigo gravava CR CR LF e depois recusava o próprio arquivo; no Linux os bytes são os de antes.
- `z` é o valor bruto padronizado. Em `kc2` isso dá AUC mediano de 0,69, contra 0,85 no análogo do 5.2, que usou `--log`: a guarda de dano roda com um mecanismo mais fraco do que o validado ali.

Na `electricity` real (45.312 linhas, seed 11, 60%, slope 2,0) o gerador reproduz o que o 5.2 validou: AUC mediano 0,87 (0,59 a 0,94; o mais baixo é `vicdemand`, cujo driver `vicprice` tem massa num valor só), fração observada no decil mais alto 0,055 (mínimo 0,032), razão de chances de 0,99 a 1,05. No gêmeo: AUC 0,50, fração 0,40.

```
uv run --python 3.11 python datasets/mnar_family.py nsc --bases electricity --pct 0.6 --slope 2 --seed 11
uv run --python 3.11 python datasets/mnar_family.py nsc --bases electricity --pct 0.6 --slope 0 --seed 11
```

### 5.2 O controle foi validado antes de fixar limiares

Análogo com HGB, um modelo por coluna-alvo, treino só em linhas com o alvo observado ([xcol_analogue.py](2026-12-22-null-mask-scripts/xcol_analogue.py)). **Não é o B2.** Comandos, da raiz do repositório, com `uv run --python 3.11 python docs/reviews/2026-12-22-null-mask-scripts/xcol_analogue.py`:

- `datasets/processed_datasets/electricity/electricity_00nan.csv --drop day --rows 15000 --splits 2` (mais `--pcts 0.6 --slope 0.5`, `--slope 1.0`, `--pcts 0.4 0.6 --fan 3`, e `--pcts 0.6 --detail`);
- `datasets/processed_datasets/spambase/spambase_00nan.csv --log --maxcols 16 --splits 1`;
- `datasets/processed_datasets/kc2/kc2_00nan.csv --log --splits 5 --pcts 0.4`.

- **Token único** (como o B2): NaN nas lacunas reais e em células observadas escondidas a mais (taxa por linha $U(0{,}15,\,0{,}75)$); nada distingue as duas.
- **Dois tokens:** as mesmas entradas mais o indicador de lacuna real de cada outra coluna.

Mudança de RMSE (dois tokens − token único) nas lacunas induzidas de linhas fora do treino, mediana por coluna, **líquida do gêmeo MCAR**; viés com sinal em DP da tabela completa.

| Tabela | slope | taxa | AUC driver→lacuna | viés: token único → dois tokens | Δ RMSE líquido | imposto no gêmeo MCAR |
|---|---|---|---|---|---|---|
| `electricity` (15.000 linhas, 7 numéricas) | 2,0 | 20% | 0,75 | −0,036 → −0,006 | −1,4% | +0,6% |
| | 2,0 | 40% | 0,80 | −0,079 → −0,018 | −3,0% | +0,1% |
| | 2,0 | 60% | 0,87 | −0,135 → −0,045 | **−7,3%** | +0,5% |
| | 1,0 | 60% | 0,77 | −0,112 → −0,041 | −3,3% | +0,5% |
| | 0,5 | 60% | 0,66 | −0,072 → −0,031 | −0,5% | +0,5% |
| | 2,0, três drivers por coluna | 60% | 0,91 | −0,183 → −0,001 | −4,1% | +0,5% |
| `spambase` (log, 16 colunas) | 2,0 | 20 / 40 / 60% | 0,61 | sem viés a corrigir | +0,9% / −1,2% / −0,6% | +1,3% / +1,1% / −0,5% |
| `kc2` (log, 522 linhas, 5 sorteios) | 2,0 | 40% | 0,85 | −0,020 → −0,048 | **+12,1%** (pior em 18 de 21 colunas) | +2,3% |

Na `electricity` a 60%, slope 2,0, por coluna e pelo estado do parceiro (`--detail`):

| Células-alvo | viés do token único | viés com dois tokens | Δ RMSE (dois tokens / token único) |
|---|---|---|---|
| parceiro observado | −0,08 a +0,03 | −0,03 a +0,03 | −4,7% a +0,4% |
| parceiro também ausente | −0,09 a −0,36 | +0,04 a −0,25 | −0,2% a −18,7% |

Por coluna: `date` −6,8%, `period` −9,3%, `nswprice` −2,0%, `nswdemand` −14,2%, `vicprice` −0,2%, `vicdemand` −7,5%, `transfer` (sem par) −1,0%. No gêmeo MCAR, de −0,2% a +3,2%.

O que isso muda no plano:

- **`electricity` é a tabela portadora.** O efeito tem dose-resposta no slope e na taxa, não vem de um par só (cinco das seis colunas pareadas ganham 2% ou mais) e é a correção de um viés com sinal do token único. O ganho cresce com a taxa, então 60% é o ponto de teste e 40% a réplica.
- **O ganho mora nas células em que o parceiro também falta.** Com o parceiro visível os dois braços sabem que ele foi observado e empatam. Com o parceiro ausente, o token único não distingue lacuna real de célula escondida e subestima o alvo. O viés que sobra com dois tokens também está aí (até −0,25 em `nswprice`): é o caso em que $M_j$ depende de um valor não visto, onde caberia a correção por razão de chances (5.6).
- **`spambase` não serve de portadora** (contrário do que a versão anterior dizia): os drivers têm massa em zero, o AUC fica em 0,61 e a lacuna do parceiro informa pouco. Sai do teste.
- **Em `kc2` os dois tokens pioram de forma consistente**, não por ruído: pior em 18 de 21 colunas em 5 sorteios, com o parceiro observado ou ausente, e +2,3% já no gêmeo MCAR. Com 522 linhas e colunas muito colineares, o token único quase não tem viés a corrigir (o resto da linha já prediz o alvo) e os indicadores custam. A portadora foi escolhida depois de ver as três tabelas; `kc2` fica como **guarda de dano**, com a previsão registrada de que o braço `null` piora lá.
- **Positividade fraca no ponto de decisão.** Na `electricity` a 60% e slope 2,0, só 6% das células ficam observadas no decil mais alto do driver (mínimo 3,5% por coluna). O slope 1,0 e a taxa de 40% são as réplicas com mais suporte.

### 5.3 Variantes (11)

| Papel | Variantes |
|---|---|
| Alvo, portadora | `electricity_nsc2p0_s<seed>_60nan`, `electricity_nsc2p0_s<seed>_40nan`, com os gêmeos `electricity_nsc0p0_s<seed>_60nan` e `_40nan` |
| Dose | `electricity_nsc1p0_s<seed>_60nan` |
| Alvo em linhas clínicas reais | `mimic-sofa-donor_nsc2p0_s<seed>_40nan` com o gêmeo `nsc0p0` |
| Guarda de dano (tabela pequena e colinear) | `kc2_nsc2p0_s<seed>_60nan` com o gêmeo |
| Guardas | `mimic-sofa_natural`, `mimic-sofa-donor_tmatch_20nan` |

- A variante em `mimic-sofa-donor` (linhas completas da MIMIC, já usadas pelo `tmatch`) é a que aproxima "um exame é pedido por causa de outro resultado". Os pares são escolhidos pela lista de colunas, no servidor, preferindo alvos que o resto da linha prediz mal (em `kc2` o ganho some quando prediz bem), e **só entra como alvo se o análogo HGB mostrar ganho líquido lá**; a tabela não está neste checkout. Continua sendo um mecanismo sintético sobre linhas reais: não existe tabela clínica pública com mecanismo MNAR verificado.
- `mimic-sofa_natural` e `mimic-sofa-donor_tmatch_20nan` também são variantes do Bloco 4 do E236 (outras seeds): permitido pelo README, a declarar.

### 5.4 Etapas

**Etapa 0, zero GPU, no servidor** (o `mlflow.db` local termina em 2026-10-16):

1. Gerar as variantes e conferir as checagens de aceitação.
2. Rodar o análogo HGB em `mimic-sofa-donor` e na `electricity` inteira (aqui rodou numa amostra de 15.000 linhas).
3. Piso de ruído medido: dos lotes `b1-ple` (B2, seeds 11–14), diferenças B2 contra B2 entre pares de seeds e DP pareado por dobra. Todo número de poder desta auditoria **assume** DP de 1–2%.
4. Imposto do `[NULL]` com a forma casada, de graça: `impute/masked/*` dos braços `null` e `mask` do E67 e do E235 (mesmas células, cada braço na forma em que treinou). Não verifiquei se as chaves foram gravadas para os dois braços.

**Etapa 1, flags existentes, sem código de modelo.** Dois braços, seeds 11 e 12:

- `B2`;
- `B2` com `DECODE_GAP_TOKEN='"null"'` e `score_column_wise=true`. A validação em `types.py` no `origin` só recusa `MASK_RULE=row` com `DECODE_MASK_WEIGHTING=propensity`; a combinação não foi executada.

A leitura por coluna existe: as células da leitura coluna a coluna entram no ledger com `population = induced_column_wise` e o nome da coluna, e as métricas em `impute/induced/column_wise/*` (`decoding.py` L431–444 no `origin`). Os leitores foram escritos em 2026-12-22:

- `scripts/explore/report.py --read column_wise` (e `--against-read`) lê essas chaves e essas células no lugar do headline, com os baselines do `induced` (as mesmas células). Serve para as **guardas**: ele agrupa pelo nome da variante, então cada sorteio `_s11_`/`_s12_` de uma variante `nsc` vira uma linha de 5 dobras.
- `scripts/explore/nsc_read.py` calcula a métrica da regra (5.5), só nas colunas pareadas e a partir do ledger.

```
uv run --python 3.11 python -B scripts/explore/cell.py nsc-b2   electricity_nsc2p0_s11_60nan 11 config=b2
uv run --python 3.11 python -B scripts/explore/cell.py nsc-null electricity_nsc2p0_s11_60nan 11 config=b2 'DECODE_GAP_TOKEN="null"' score_column_wise=true
uv run --python 3.11 python -B scripts/explore/nsc_read.py nsc-null --against nsc-b2
uv run --python 3.11 python -B scripts/explore/nsc_read.py nsc-null --against nsc-null --against-read headline   # contraste 3
uv run --python 3.11 python -B scripts/explore/report.py nsc-null --against nsc-b2 --read column_wise            # guardas
```

O valor de `DECODE_GAP_TOKEN` tem de chegar ao `cell.py` como a string JSON `"null"`, com as aspas: um `null` sem aspas vira o nulo do JSON e a célula para com "Unknown decode gap token" (falha visível, nunca um braço `mask` silencioso). Conferido com um treino curto de verdade (6 épocas, `kc2` a 60%, sorteio 21, MLflow desligado, numa cópia da ponta do `origin` fora do repositório; **não é resultado**): os dois braços treinam, o braço `null` grava `induced_column_wise` no ledger, o `nsc_read.py` pareia os braços sem recusar (mesmas células e mesmas verdades), o RMSE recalculado do ledger bate com o logado (diferença relativa de 1e-16, nas duas populações) e o `report.py --read column_wise` devolve `dist_score`. Na `electricity` e no servidor nada rodou.

Contrastes, pareados por dobra, só nas colunas dentro do mecanismo:

1. **Primário (diferença de diferenças):** (`null` coluna a coluna − `B2` induzido) na variante `nsc`, menos o mesmo no gêmeo. Isola a leitura do padrão do imposto do regime `[NULL]`.
2. **Absoluto:** (`null` coluna a coluna − `B2` induzido) na variante `nsc`. É o que um usuário veria.
3. **Descritivo:** dentro do modelo `null`, coluna a coluna contra tudo-`[MASK]`. A segunda leitura está fora da forma de treino (P10), então não decide nada.

Diagnósticos em todo braço: viés com sinal nas lacunas induzidas; as mesmas métricas separadas em "parceiro observado" e "parceiro ausente"; MAE e `dist_score` (no `nsc_read.py`, W1: a média por coluna da distância de Wasserstein, o numerador do `dist_score`). A leitura coluna a coluna custa um passe por coluna com lacuna (8 na `electricity`), o que muda o argumento de tempo contra os rivais; os **segundos não são medidos** na Etapa 1, porque o treino não cronometra essa leitura e o `timing_cell.py` não aceita `score_column_wise`.

**Etapa 2, código novo, conforme o resultado** (5.5): a mistura de vistas com leitura em $K$ partições (4.2–4.4), para ter o ganho em poucos passes e sem imposto sob MCAR; e a correção por razão de chances nas células de parceiro ausente.

### 5.5 Regras, fixadas antes de rodar

Decide a `electricity` a 60%, slope 2,0.

- **Métrica:** RMSE por dobra das células das colunas dentro do mecanismo, lido do ledger (`induced` no B2, `induced_column_wise` no braço `null`; o ledger guarda todas as células, com `in_preview` só marcando a amostra), em unidades padronizadas da dobra. A mediana por coluna vai ao lado. A chave do MLflow junta todas as colunas, inclusive `day` e `transfer`, e não é a métrica da regra. Quem calcula é o `scripts/explore/nsc_read.py`.
- **Diferença relativa, fixada em 2026-12-22 antes de existir qualquer escore `nsc`:** por par (sorteio, seed, dobra), o logaritmo de RMSE do braço sobre RMSE da referência; a tabela mostra $\exp(\text{média}) - 1$ e o intervalo com os limites transformados do mesmo jeito. É a média geométrica das razões por dobra, não a razão das duas médias impressas ao lado. O contraste primário é a diferença desses logaritmos entre a variante e o gêmeo, pareada em sorteio, seed e dobra. Os 2% da regra são lidos nessa escala.
- **Viés:** o `nsc_read.py` imprime o viés com sinal sobre as células, em que colunas com vieses opostos se cancelam, e a média por coluna do viés absoluto. A condição "viés menor" do Go lê a segunda.
- **Intervalo:** pareado por dobra, Nadeau–Bengio.
- **Poder, e por que há um desfecho "inconclusivo".** Com 2 seeds (10 pares) a meia-largura é 1,34 DP pareado; com 4 seeds, 1,15: seeds a mais compram pouco. Com o DP assumido de 1–2%, isso dá 1,3–2,7% no contraste absoluto e 1,9–3,8% no primário (dois contrastes independentes). O análogo prevê −7% líquido, mas um efeito verdadeiro da metade disso pode cair dentro do intervalo só por poder.
- **Número de seeds:** 2 (11 e 12). Pode subir para 4 (11–14) só se o piso de ruído da Etapa 0 pedir, e essa escolha é feita **antes de ler qualquer escore `nsc`**. Depois disso, nenhuma extensão.

Desfechos:

- **Go (segue para a Etapa 2 e depois confirmação), todas:**
  - contraste absoluto com ganho de pelo menos 2% e intervalo que exclui zero;
  - mesmo sinal a 40% e no slope 1,0 (só o sinal: exigir ordem falharia por ruído);
  - viés absoluto com sinal menor que o do B2 nas células de parceiro ausente;
  - MAE e `dist_score` não piores na portadora; guardas (`natural`, `tmatch`) sem intervalo que exclua "até 1% pior".
- **Leitura real, mas com imposto:** o contraste primário exclui zero a favor e o absoluto não passa. A leitura do padrão existe e o regime `[NULL]` custa mais do que rende. Segue só a mistura de vistas da Etapa 2, na exploração, sem confirmação.
- **No-Go:** o intervalo do contraste primário exclui um ganho de 2% ou mais. Ou o token único do B2 já captura o padrão, ou o Transformer não o lê. A separação `[NULL]`/`[MASK]` fecha para imputação, com o melhor caso da teoria testado.
- **Inconclusivo:** qualquer outro resultado. Reporta-se o intervalo; a linha não abre nem fecha, e não se acrescentam seeds.
- **Padrão ou opt-in:** se um gêmeo MCAR ou `kc2` ficar mais de 1% pior, o que sobreviver é modo opt-in, nunca padrão. Pelo análogo, a previsão é opt-in.

`mimic-sofa-donor_nsc` é lida e não decide; passa a decidir junto com a `electricity` só se o análogo validar lá na Etapa 0.

**Não chame isso de regra de manutenção:** a regra do README (mediana ≥ 1%, nenhuma variante mais de 3% pior) é definida na lista de 18 variantes, e aqui metade das variantes é controle com efeito previsto em zero.

**Previsão:** o contraste primário deve sair a favor na `electricity`, porque o viés do token único é estrutural e grande no slope 2,0. O absoluto é incerto: o imposto do `[NULL]` com forma casada foi de ~2 pontos sob MCAR na receita antiga, contra +0,5% no análogo. O desfecho que considero mais provável é "leitura real, mas com imposto".

**Se passar:** a confirmação precisa de seeds novas e tabelas novas, registradas antes da leitura. As 7001–7003 estão gastas.

**Custo:** 11 variantes × 2 braços × 2 seeds = 44 células, menos as de referência do B2 já em disco. Não há medição de tempo do B2 em `electricity` (45.312 linhas) nessas taxas.

### 5.6 O que um Go compra para o artigo

- O braço da Etapa 1 é o desenho de dois tokens que a seção 4.11 chama de incremental (Knockout, MaskTab, AID-MAE). Um Go **não** é "arquitetura nova publicável".
- A contribuição defensável seria dupla: um degrau **identificado** de MNAR numa avaliação em escada (MCAR, MAR, MNAR sem autocensura, self-masking, driver latente, esconder o meio), dizendo em cada degrau o que os dados identificam; e, no estimador, a correção por razão de chances para células de parceiro ausente com leitura em poucos passes. A segunda parte ainda não tem desenho nem teste.
- Com No-Go, o degrau continua valendo como avaliação: mostra que o B2 já lê o padrão diluído, e a escada entra no artigo sem método novo.

### 5.7 Sensibilidade, sem portão

- **Self-masking** (`probit`, slopes 0,5 e 2,0), o **dial de seleção** (4.7) e o **TRIDENT-SM** (6-A) ficam como curvas de sensibilidade: quanto o preenchimento muda se a ausência depender do próprio valor. Sem alegação de acurácia e sem regra de Go.
- O primeiro olhar continua sendo de zero GPU: nos ledgers do B2 (`nq-smoke-b2`, seed 11), inclinar os resíduos observados por $e^{\hat a_j r}$, com $\hat a_j$ o slope da regressão logística do indicador de lacuna em $\hat\mu_j$, e registrar o viés com sinal. Usar `actual_original_units` / `imputed_original_units` e repadronizar uma vez. Slope 2,0: `uv run --python 3.11 python datasets/generate_mnar.py --bases kc2 spambase --pct 0.6 --slope 2.0` (passar `--bases` sempre: o padrão reescreve `biodeg` e `vehicle`).
- **Driver latente** (MAR numa gravidade $U$, depois apagar $U$) e **esconder o meio** são os degraus mais próximos da clínica e não são identificados: entram só como robustez do B2 contra os rivais, sem método.

---

## 6. Onde investir, se esta linha fechar

Os déficits replicados do B2 são nitidez (MAE) contra o TabPFN v2 sob MCAR em tabelas pequenas, células categóricas (`credit-g`, `kr-vs-kp`) e fidelidade distribucional. Um controle de verdade embaralhada bate todo imputador em sliced Wasserstein a 60–80nan e na MIMIC: o headroom distribucional está em **amostrar** de uma condicional, não em ponderar por propensão. Um dial de seleção também precisaria de uma cabeça distribucional que funcione para devolver uma mediana inclinada em vez de uma média. A frente de atenção entre linhas (F1) ataca o déficit certo.

---

## 6-A. Adendo (2026-12-22): a contraproposta TRIDENT-SM

Outra sessão propôs trocar o Caminho 1 por um modelo de seleção: cabeça gaussiana heteroscedástica, $p_\psi(M_{ij}=1\mid x)=\sigma(a_jx+b_j)$, lacunas reais contribuindo $-\log\int\sigma(a_jx+b_j)\,\mathcal N(x;\tilde\mu,\tilde\sigma^2)\,dx$ por Gauss–Hermite, e preenchimento por Bayes. A auditoria dela do Caminho 1 coincide com a das seções 2–3. O TRIDENT-SM é o elo (c) em forma de verossimilhança completa, isto é, o item que a seção 4.11 chama de único defensável. A matemática está correta. Três alegações não se sustentam como escritas.

Simulação (`scratchpad\sm_check\sm.py`, `sm2.py`): modelo linear-gaussiano com um covariável de contexto, $n=4000$, 60% ausente, 6–8 réplicas; mudança de RMSE nas lacunas contra OLS em observadas. **Não é o B2.** $\lambda_a$ na escala de média por célula.

| Cenário | $\lambda_a=0$ | $\lambda_a=0{,}1$ | $\lambda_a=0{,}5$ |
|---|---|---|---|
| MCAR, resíduo gaussiano ou lognormal, $R^2$ 0,36, $w=0$ | 0,0% ($\hat a\approx 0$) | 0,0% | 0,0% |
| MCAR, lognormal, $R^2$ 0,04, $w=0$ | **+92%** ($\hat a=-3{,}0$) | 0,0% | — |
| Self-masking 0,65, gaussiano, $R^2$ 0,36 | −10,5% | −5,0% | −1,4% |
| Self-masking 0,65, gaussiano, $R^2$ 0,04 | −13,9% | −0,9% | — |
| Self-masking 2,0, gaussiano | −39,3% | −13,6% | −3,3% |
| Self-masking 0,65 / 2,0, lognormal | −2,6% / −5,6% | −0,9% / −1,9% | −0,3% / −0,5% |
| MAR (slope 1,5 no contexto), $w=0$ | **+98%** | **+28%** | +2,7% |
| MCAR lognormal, $w$ livre | **+144%** | 0,0% ($\hat a=0$) | — |
| MAR gaussiano, $w$ livre | +11,7% | 0,0% ($\hat a=0$) | — |
| Self-masking, $w$ livre | −3,5% a −38%, instável | 0,0% ($\hat a=0$) | — |

1. **"Degradação nula sob MCAR por construção" é falso.** $a_j\to0$ sob MCAR vem do contexto (a probabilidade de ausência não acompanha $\tilde\mu(c)$) ou da penalidade. Em coluna assimétrica que o contexto mal prediz, sem penalidade o modelo lê a assimetria como seleção. Isto também corrige a seção 3.4: a alucinação sob MCAR ali descrita vale para ajuste sem contexto informativo ou com $w$ livre; com $w=0$ e $R^2$ de 0,36 ela não apareceu.
2. **A penalidade que protege é a que apaga o ganho.** $\lambda_a=0{,}1$ fica com metade do ganho a $R^2$ 0,36 e com quase nada a $R^2$ 0,04.
3. **MAR quebra o desenho.** Com $w=0$, +98% (+28% com $\lambda_a=0{,}1$). Com $w$ livre, $a_j$ passa a ser identificado só pela forma do resíduo: explode em coluna assimétrica sem penalidade e colapsa em $a_j=0$ (o `B2-Gauss`) com ela. Não achei $(\lambda_a, w)$ que dê ganho sob self-masking, segurança sob MAR e segurança em coluna assimétrica ao mesmo tempo.

Sobre o portão proposto:
- Exigir ≥ 3% em `kc2`/`spambase_probit_60nan` (slope efetivo 0,38) está acima do teto medido ali (1,9% e 1,1% com constante ajustada na verdade; −2,6% no brinquedo lognormal sem penalidade). Sem as variantes de slope 2,0 o No-Go está decidido antes da rodada.
- `mimic-sofa_natural` lido com $E[X\mid c,M=0]$ é cego à sobrecorreção: o modelo ajusta a lei observada, então essa leitura fica boa mesmo com $a_j$ espúrio. O dano aparece em `tmatch` (induzido, no máximo MAR, exames assimétricos) e em `marf`.
- O braço `B2-Gauss` é necessário e bem colocado: a cabeça distribucional é pré-requisito e o HL-Gauss falhou duas vezes.

**Posição (superada em 2026-12-22 pela troca de alvo; o TRIDENT-SM passa a ser sensibilidade, seção 5.7):** se a linha continuar, o TRIDENT-SM substitui a Etapa 2 da seção 5 (mistura de vistas) como candidato, porque o teto é maior e é o item com novidade. Ele entra como modo opt-in com hipótese nomeada e curva de sensibilidade, nunca como padrão. A ordem de custo fica: (0) Etapa 0, mais uma emulação offline do SM nos ledgers do B2 (ajustar $(a_j,b_j)$ pela verossimilhança marginal com o $\hat\mu$ do B2 e o $\hat\sigma$ residual por coluna; conferir sinal em `probit`, zero em MCAR, e o que faz em `marf`); (1) `B2-Gauss` contra `B2`; (2) SM só se os dois passarem, com slope 2,0, pares `marf`/`marfctl`, viés com sinal e duas seeds.

## 7. Não verificado

- O controle `nsc` no B2: os números da seção 5.2 são de um análogo com HGB, em uma amostra de 15.000 linhas de `electricity`, dois sorteios de treino e teste.
- O análogo em `mimic-sofa-donor` (a tabela não está neste checkout) e a escolha dos pares clínicos.
- Por que o braço de dois tokens piora em `kc2` no análogo: a explicação da seção 5.2 (pouco viés a corrigir, indicadores custam) é leitura minha dos números, sem teste.
- A separação "parceiro observado / parceiro ausente" foi medida só no análogo, na `electricity` a 60%.
- O caminho inteiro (gerador, treino dos dois braços, leitores) só rodou em `kc2`, com 6 épocas, no Windows. Não vistos: a `electricity`, o servidor, o `cell.py` propriamente dito (usei uma cópia com outra raiz de saída e MLflow desligado) e a `mimic-sofa-donor` (a correção do `round_trip` foi vista num substituto).
- A guarda `kc2` usa `z` bruto e sai com mecanismo mais fraco (AUC 0,69) que o do análogo com `--log` (0,85); o dano previsto ali pode não aparecer por isso.

- Transferência de qualquer número de brinquedo ou do análogo HGB para o B2: viés, teto, comportamento do portão e custo sob MCAR.
- Sobrevivência dos ledgers `nq-smoke-b2` e `b1-ple` nos servidores; existência dos arquivos `marf`, `marfctl`, `trand` e slope 2,0 no cluster.
- Se E67/E235 gravaram `impute/masked/*` para os dois braços.
- O que causa o imposto do `[NULL]` com forma casada sob MCAR, e o que causou a perda do E65 nos controles.
- Afirmações sobre artigos (Yang, Shannon, Li, DuETT, MISS, Marformer, MaskTab, AID-MAE): vêm das fichas da wiki e de busca; não foram relidas nos originais. Byrd & Lipton 2019 e Shimodaira 2000 são de memória.
- A resposta dos resultados da identificação quando as colunas-sombra também sofrem self-masking a 60% sob sorteio de contagem fixa.
