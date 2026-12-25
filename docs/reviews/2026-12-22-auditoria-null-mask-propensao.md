# Auditoria adversarial: pré-treino com `[NULL]` + `[MASK]` e propensão de ausência (Caminho 1)

- **Data:** 2026-12-22 (GMT-3). Modo exploração: sem ticket, ADR ou pré-registro.
- **Objeto:** a proposta de dois estágios (valor + propensão no pré-treino; IPW na perda, cabeça de propensão como regularizador e/ou termo de seleção no decode) sobre o `B2`.
- **Fontes lidas:** `origin/feat/imputation-task@81d9fee` (o checkout local estava 23 commits atrás; ver a nota no começo da seção 2 para o que veio depois), os ramos `origin/feat/decoder-null-query@58f430c` e `origin/feat/decode-mask-propensity`, o log E31–E238, ADR 0014 e 0039, os relatórios `e236-*`, `e237-*`, `e238-*`, e a wiki (`synthesis/null-token-embeddings-x-mnar-identification`, `synthesis/masked-embedding-reconstruction-x-null-token-embeddings`, fichas de Yang, Shannon, Marformer, Knockout, DuETT, not-MIWAE, GNR, Li et al.).
- **Método:** seis auditorias independentes (identificação, equivalência de estimadores, forma dos tokens, headroom e premissas, literatura, teto de oráculo), dois desenhos concorrentes e dois refutadores. Scripts e saídas das simulações em [`2026-12-22-null-mask-scripts/audit/`](2026-12-22-null-mask-scripts/audit/) (`ident/`, `ipw_lens/`, `tilt_gate/`, `design/`, `verify_math/`, `oracle/`, `sm_check/`).
- **Alvo (decisão do usuário, 2026-12-22):** MNAR sem autocensura; self-masking fica como análise de sensibilidade. A seção 5 foi reescrita para isso.
- **Limite de toda a evidência nova:** as simulações nas seções 1 a 4 e 6-A são quadraturas, médias em bins ou um análogo com HGB, **nunca o B2**. O B2 real só aparece nos pilotos locais de 5.8 e 5.9. Onde o repositório já mediu, cito o experimento.

---

## 0. Estado em 2026-12-25 (vale sobre as seções 1, 4, 5.3 a 5.6 e 6 onde divergirem)

**Em uma frase:** o B2 real lê o padrão de lacunas quando recebe dois tokens, mas árvores encadeadas com indicadores de lacuna ficam à frente dos dois neste mecanismo; o estimador novo (etapa C) está suspenso e a linha segue como avaliação.

- **Alvo:** MNAR sem autocensura, a família `nsc` (5.1). Self-masking é só sensibilidade.
- **O que rodou no B2 real:** pilotos locais, 5.000 linhas da `electricity`, 60%, slope 2,0, pares dependentes, dois sorteios, 10 pares de dobra. **Nada rodou no servidor** e os pilotos não contam para o portão do 5.5.

| Colunas do mecanismo, 10 pares | RMSE | RMSE no gêmeo MCAR | MAE |
|---|---|---|---|
| Dois tokens (braço `null`) contra B2 | −4,8% [−7,6%, −1,9%] | +2,6% [+0,7%, +4,5%] | −7,7% [−10,5%, −4,7%] |
| Régua (HGB encadeado com indicadores) contra dois tokens | −7,2% [−10,1%, −4,2%] | −3,2% [−7,2%, +1,0%] | −8,8% [−10,9%, −6,7%] |
| Régua contra B2 | −11,7% [−16,4%, −6,6%] | −0,7% [−4,4%, +3,2%] | −15,8% [−18,7%, −12,7%] |
| Controle: B2 + constante por coluna e estado do parceiro, contra B2 | −4,0% [−6,5%, −1,5%] | +0,4% [−0,1%, +0,9%] | −5,0% [−7,1%, −2,8%] |

- **O controle é novo e pesa.** Doze médias por dobra, sem retreino e sem ler a verdade de nenhuma lacuna, igualam os dois tokens em RMSE (+0,8% [−1,3%, +3,0%]). Os dois tokens continuam à frente em MAE nas células de parceiro ausente (o controle fica +3,8% [+0,7%, +7,1%]) e nos pares por posição. O controle foi ajustado nas células observadas escondidas das próprias linhas de teste (transdutivo) e criado depois de ver os resultados.
- **O viés deixou de ser a evidência firme.** 5.9 o chama assim; um deslocamento dos preenchimentos do B2 pela média ponderada dos resíduos, com pesos de oráculo, leva o viés de 0,61 a 0,27, o nível da régua, sem ganho de RMSE além do controle simples e com MAE 11% a 13% pior que os dois tokens. O MAE é mais difícil de enganar.
- **O B2 fica atrás das árvores do painel no piloto:** `impute_score` +2,6% [−0,3%, +5,5%] contra HGB e +2,8% [−0,1%, +5,7%] contra LightGBM, melhor em 1 e em 0 de 10 dobras. No gêmeo é −2,0% contra os dois.
- **Etapa C (código de treino): suspensa.** Como escrita, devolve "inconclusivo" em 82% a 93% das vezes para um candidato do tamanho esperado (2 a 3 pontos além dos dois tokens). O que a reabriria está no fim do 5.5.
- **Próximo passo:** a Etapa 1a no servidor (5.4): B2, painel, régua e controle. Os dois tokens só na 1b, se o B2 ficar atrás. Antes dela faltam quatro itens de código pequenos e uma mescla (lista em 5.4).
- **Não autorizado:** código de treino, rodada em tabela de confirmação, mudança de padrão.

**Nomes.** *Régua*: `pilot-chain5`, HGB encadeado com indicadores de lacuna, média de 5 fluxos de sorteios; implementação nossa de uma rota que a busca do 5.8 aponta como publicada, em artigos ainda não lidos no original. *Árvores de um passe*: `pilot-b0t`. *Braço `null`* ou *dois tokens* nos pilotos: o B2 treinado com `DECODE_GAP_TOKEN="null"` e lido coluna a coluna; nas tabelas do **análogo** (5.2, 5.8 e etapa B) "dois tokens" é um HGB. *Parceiro* e *driver* são a mesma coluna. *Gêmeo*: a mesma família com slope 0. *Sorteio*: a máscara, salvo em "sorteios da régua", que são preenchimentos. Placares a/b/c são melhor/sem diferença/pior. `elec5k` e `elec5kp` são a mesma subamostra, com pares por posição e com pares dependentes.

**Revisão de 2026-12-24.** Cinco revisores e cinco verificadores independentes; scripts e saídas em `audit/review_2026-12-24/`. Os três contrastes da tabela na variante com mecanismo mantêm o veredito em 23 de 23 perturbações (MAE, corte e winsorização de caudas, cada coluna e cada par de fora); o tamanho da vantagem da régua sobre os dois tokens varia de −6,0% a −10,7%.

---

## 1. Veredito

**Não construa o Caminho 1 como está escrito.** Dos três elos entre os estágios, dois são inertes para o estimando da cabeça de valor e o terceiro só funciona comprando uma hipótese não testável que é danosa quando falsa. Dois estágios defendem contra uma falha que os registros não mostram.

1. **(a) IPW na perda** não muda o minimizador quando $\hat\pi$ é função do mesmo contexto que a cabeça de valor lê, e $1/(1-\pi)$ é o peso errado para as células avaliadas (o certo é a razão de chances $\pi/(1-\pi)$). Em expectativa é o mesmo objetivo ponderado do E65, com mais variância.
2. **(b) Cabeça de propensão como regularizador** não altera o estimando; é uma aposta de amostra finita. Como pretexto, valor + presença em `[MASK]` já está publicado (DuETT, MLHC 2023).
3. **(c) Termo de seleção** é o único elo que move o preenchimento em direção à população $M=1$. Exige uma restrição de exclusão (self-masking puro) que os dados não testam; se a verdade for MAR, o viés é de +1,07 DP no caso analítico.
4. **O que a separação `[NULL]`/`[MASK]` compra de fato** é condicionar no padrão de lacunas $M_{-j}$. Isso só corrige o B2 sob dependência entre colunas com alvo ignorável (a lacuna de uma coluna informa o valor de outra). Nenhum gerador do repositório produzia esse mecanismo; ele passou a ser o alvo do plano (seção 5) e o gerador existe em `explore/nsc-mnar`.
5. **A proposta mira onde o B2 já lidera e onde o benchmark não consegue premiá-la.** O maior déficit replicado do B2 é MCAR em tabelas pequenas contra o TabPFN v2 (`impute_score` +2,5%, 3/20/25; MAE +7,0%), onde $\pi$ é constante. **Atualizado em 2026-12-25:** contra o TabPFN v3.5 a distância é maior (E270: +8,4% no Bloco 1, 0/4/44; +4,6% em tabelas novas, 0/8/24), e apareceu uma fraqueza sob censura determinística (E261), ver seção 2.

O que sobra vale um teste barato, em ordem de custo (seção 5). No alvo novo a previsão é que a leitura do padrão apareça e que o imposto do regime `[NULL]` decida se ela vira ganho.

---

## 2. Auditoria das premissas

> **Lido até `81d9fee` (E238).** O que veio depois no `origin/feat/imputation-task`, lido no índice do log em 2026-12-25 (`6fd3ccd`):
>
> | Toca em | Entrada | O que mudou |
> |---|---|---|
> | P2 | E241, E243, E266 | Contra as linhas de base simples ajustadas na validação, o Bloco 1 fica misto (21/18/9). Sem chamada em `dist_score` e `sw_score` contra o melhor clássico. Nas tabelas novas o B2 fica à frente de MaCoDE, HyperImpute e GAIN sob MCAR; ReMasker misto. |
> | P4 | E256, E261, E264 | O not-MIWAE não é mais "a única evidência direta": o B2 vence em 7 de 7 variantes `probit` (mediana −7,6%). Sob **censura determinística** o quadro muda: E261 põe o B2 atrás de `bar` (0/2/6) e do TabPFN v2 (0/1/7); o E264, mais amplo, não separou nenhum dos dois. |
> | P5 | E262, E263, E270 | Sob MAR o B2 fica atrás do TabPFN v2 a 20nan (+3,3%). O **TabPFN v3.5** passa a ser a referência de cima do artigo e fica à frente do B2 no geral. E272 repete os estudos com ele e ainda está aberto. |
> | P6, P9 | E239 | Sem pré-treino: 1/15/0 no Bloco 2, com 41% menos tempo de treino. Reforça a redundância. |
> | 3.6 | E249, E263 | O controle pareado de MAR rodou duas vezes: nenhum custo do mecanismo detectado (poder baixo). |
> | 3.6 | família Censor | `probit` não é mais a única família em que uma correção MNAR é pontuável. |
> | 4.7, 5.7, 6-A | `docs/exploration/2026-12-23-mechanism-tilt.md` | O dial de seleção rodou no B2 real e foi **descartado**: −0,29% sob censura e +33,8% de mediana nas variantes MCAR e `probit`; com trava, −0,42% e 0,00%. Nunca corrige `probit`. |
> | 6 | `docs/exploration/2026-12-20-row-attention.md` (ramo `feat/row-attention`), `2026-12-22-huber-on-b2.md` | Atenção entre linhas encerrada com dois testes negativos. A perda Huber baixa o MAE 9,8% e piora o `impute_score` 1,7%: troca, não ganho. |
> | 5.5 | E269 | `dist_score` é cego à linha (uma verdade embaralhada tira 0,000) e `sw_score` põe o embaralhado à frente do B2 em 6 de 12 tabelas sob MAR. Nenhum dos dois decide mais nada em 5.5. |
> | 5.9 | E246 | Fator de Nadeau–Bengio: as chamadas ficam em 1/4, com 2/7 impresso ao lado. 93 de 8.096 vereditos mudam. |
>
> **Nenhuma entrada do `origin` cobre MNAR entre colunas.** O degrau `nsc` continua sendo o único identificado sem rodada ali.

| # | Premissa | Veredito | Evidência |
|---|---|---|---|
| P1 | Protocolo congelado e sem vazamento, com seeds inéditas 7001–7003 | exagerada | Pré-processamento por dobra, leitura H e configuração única: certo (ADR 0039). Mas o B2 foi **escolhido** na ablação do Bloco 2 do E236 nessas seeds ("selection data, not evidence"), o E237 é replicação em tabelas vistas, as seeds estão gastas, e as tabelas MIMIC têm corte de percentis sobre a coorte inteira antes das dobras. |
| P2 | B2 vence os 9 clássicos em todos os blocos | exagerada | Medianas de `impute_score` favoráveis nos quatro blocos. Por tabela no Bloco 1 fica atrás de pelo menos um clássico em `climate-model`, `splice`, `wdbc` e `diabetes`. Em `dist_score` HGB (+10,8%, 17/8/23), LightGBM (+4,1%, 16/11/21) e MaCoDE (+9,4%, 18/9/21) estão à frente em mais variantes do Bloco 1. |
| P3 | Vence ReMasker 51/4/1 e MaCoDE 68/9/1 | exagerada | A aritmética confere. Os rivais não foram ajustados; ReMasker falta em 4 das 12 tabelas do Bloco 1 e na MIMIC; MaCoDE tem `dist_score` melhor em 21 de 48 variantes do Bloco 1. |
| P4 | Vence not-MIWAE em MNAR (2/1/1, SW −17,5%) | exagerada | Números conferem, mas 2/1/1 é o mínimo da regra; o B2 perde em `vehicle` (+5,4%). Era, na data da leitura, a única evidência direta do repositório sobre um termo de seleção, e ela é mista (ver E256 na nota acima). |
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
- **Verossimilhança de seleção identificada só pela forma** (gaussiana × logística, estilo not-MIWAE) lê assimetria como seleção: em dados MCAR assimétricos o perfil sobe até a borda da grade, com média implícita dos ausentes 2,2 DP abaixo da observada. É por aqui que o Caminho 1 degradaria MCAR, e os exames da MIMIC são assimétricos. *(Corrigido em 6-A, item 1: vale sem contexto informativo ou com $w$ livre.)*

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

> **Superada por 5.8 e 5.9.** A mistura de vistas nunca foi implementada e não é mais o próximo passo. A seção fica como registro do raciocínio.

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

> **Corrigido em 5.8:** há outros pesos admissíveis, os que dependem do valor do próprio alvo (A e D). O "único braço admissível" abaixo vale só para pesos função do contexto.

- **Dois estágios:** os registros mostram redundância, não apagamento (P9).
- **IPW com $\hat\pi$ do mesmo contexto:** inerte (3.2). Único braço admissível, e só no controle entre colunas: B2 com pesos por **chances** de uma propensão *cross-fitted* que lê o padrão, média 1 por coluna, temperada ($w^\gamma$, $\gamma\in\{0{,}5,\,1\}$), clip no peso normalizado, ESS registrado.
- **$\hat\pi$ como entrada ou viés de atenção:** sem informação nova.
- **Verossimilhança de seleção identificada pela forma:** alucina seleção em colunas assimétricas.

### 4.7 Dial de seleção (opt-in, nunca padrão)

> **Rodou no B2 real e foi descartado** (nota no começo da seção 2). A expectativa de "0 nos gêmeos MCAR" não se confirmou: sem trava, +33,8% de mediana nas variantes MCAR e `probit`.

Sob $M_j\perp X_{-j}\mid X_j$: $\hat b_j$ é o slope da regressão logística de $M_{ij}$ em $\hat\mu_j(c_i)$ nas linhas de validação, e o preenchimento é $\hat\mu_j+\hat b_j s_j^2$, só para células numéricas. $b_j=0$ é o B2. É uma **curva de sensibilidade** (pattern-mixture $\delta$), não um ganho de acurácia: danosa sob MAR, sem forma para categóricas, e na MIMIC natural só pode piorar o escore. Calibração esperada em colunas gaussianas: slope ~0,41 / 0,60 / 0,85 a 20 / 60 / 80% (nominal 0,5), ~2,2 (nominal 2,0), 0 nos gêmeos MCAR. Se houver portão, que seja não ponderado ou com teste sanduíche: o LR ponderado dispara em 2–5% das colunas MCAR contra 0,1% nominal.

### 4.8 Flags e hiperparâmetros (todos desligados por padrão)

`GAP_VIEW_MIX` $=1-\rho$ (0; braço 0,5) · `PROPENSITY_HEAD` off | probe ($\gamma=0$, $\lambda=1$) | joint ($\gamma=1$, $\lambda=0{,}1$) · cabeça `Linear(128,64)–GELU–Linear(64,1)` · `PVIEW_PASSES` 4 · `SELECTION_DIAL` off.

### 4.9 Anti-vazamento por dobra

Scaler, vocabulário e bins do PLE: treino da dobra (B2). Cabeça: linhas de treino. Portão, $\hat b_j$, $s_j^2$: validação. Linhas de teste só entram como entrada; a partição vem de gerador com seed. Teste de perturbação (como no `58f430c`): trocar $(M_{ij},X_{ij})$ para $j\in S$ numa linha P não altera nenhuma entrada.

### 4.10 Custo de implementação

Seis arquivos sob o portão estrito do mypy: `src/utils.py` (`draw_row_mask` não devolve as taxas), `src/embedder.py` (`EpochMasker.apply` usa `masked_positions` e mantém `null_flags`: lacuna em $S$ precisa de campo próprio em `EncodedTable`), `src/models.py` (BCE em `TridentDecoder.forward` **e** em `_batched_loss`), `src/training/decoding.py` (`shown` é uma função para a tabela inteira; a mistura pede por linha), `types.py`, `config.py` (`complete_configuration`, senão o `cell.py` recusa as chaves). Hoje não existe BCE, peso por célula nem cabeça de propensão em nenhum dos quatro ramos.

### 4.11 Novidade para um periódico Q1

> **Atualizada em 5.8 ("Novidade, revista depois da busca") e 5.6.** O termo de seleção não é mais o item em que a linha aposta.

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

Família `nsc` em `datasets/mnar_family.py`, reusando `hide()`. **Escrita em 2026-12-22**, com testes em `tests/unit/test_mnar_family.py`, no commit `15ed88e` de `explore/nsc-mnar`:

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

### 5.3 Variantes

> **Consolidada em 2026-12-25** (o texto anterior está em `9218dec`).

Dois grupos de pares na `electricity`, porque medem coisas diferentes (5.8, decisão 2):

- **Por posição:** quase independentes dado o resto da linha (correlação parcial 0,02, 0,16 e 0,05). Medem a leitura do padrão. São os do portão, como fixado antes de qualquer piloto.
- **Dependentes, lista fixada em 2026-12-25 na tabela inteira:** `nswdemand:vicdemand`, `date:transfer`, `nswprice:vicprice`, os mesmos dos pilotos. Correlação parcial nas 45.312 linhas: +0,62, +0,51 e +0,27; só nas 27.888 linhas fora do regime inicial, em que `transfer`, `vicprice` e `vicdemand` ficam parados num valor (38,5% da tabela): +0,81, +0,30 e +0,30 (`groundwork/elec_dep_full.txt`). `vicdemand:transfer` (−0,54) e `period:nswdemand` (+0,50) são mais fortes que dois dos escolhidos, mas repetiriam colunas já pareadas. A escolha veio depois de ver os pilotos.

| Papel | Variantes |
|---|---|
| Alvo, portadora | `electricity_nsc2p0_s<seed>_60nan`, `electricity_nsc2p0_s<seed>_40nan`, com os gêmeos `electricity_nsc0p0_s<seed>_60nan` e `_40nan` |
| Dose | `electricity_nsc1p0_s<seed>_60nan` |
| Segundo grupo, pares dependentes | `electricity` a 60%, slope 2,0, e o gêmeo, com o marcador de nome que falta no gerador (5.4) |
| Alvo em linhas clínicas reais, **fora até decisão do usuário** | `mimic-sofa-donor_nsc2p0_s<seed>_40nan` com o gêmeo `nsc0p0` |
| Guarda de dano (tabela pequena e colinear) | `kc2_nsc2p0_s<seed>_60nan` com o gêmeo |
| Guardas (só na Etapa 1b) | `mimic-sofa_natural`, `mimic-sofa-donor_tmatch_20nan` |

- A variante em `mimic-sofa-donor` (linhas completas da MIMIC, já usadas pelo `tmatch`) é a que aproxima "um exame é pedido por causa de outro resultado". Os pares são escolhidos pela lista de colunas, no servidor, preferindo alvos que o resto da linha prediz mal (em `kc2` o ganho some quando prediz bem), e **só entra como alvo se o análogo HGB mostrar ganho líquido lá**; a tabela não está neste checkout. Continua sendo um mecanismo sintético sobre linhas reais: não existe tabela clínica pública com mecanismo MNAR verificado.
- `mimic-sofa_natural` e `mimic-sofa-donor_tmatch_20nan` também são variantes do Bloco 4 do E236 (outras seeds), e a tabela doadora foi lida em mais três entradas confirmatórias desde então (E247, E252, E260). **O README da exploração lista `mimic-sofa`, não a tabela doadora:** o uso dela como guarda tem precedente (`nq-smoke`); como alvo novo, não. Por isso o alvo clínico fica fora até o usuário decidir.

### 5.4 Etapas

> **Consolidada em 2026-12-25** (o texto anterior está em `9218dec`).

**Antes de qualquer célula.** Os quatro primeiros são código e pedem autorização; nenhum toca o treino:

1. Gerador: um marcador no nome para variantes com `--pairs` (hoje as duas escolhas de pares dão o mesmo nome e a segunda é recusada), com a mudança correspondente na expressão do `nsc_read.py`, no mesmo commit; sem ela o leitor pula as variantes marcadas sem avisar. Sem código dá para usar outro número de sorteio no grupo dependente, ao custo de rodar mais gêmeos.
2. Gerador: gravar o `.nsc.json` antes de imprimir. No Windows com a saída redirecionada ele grava o CSV, quebra no caractere "−" e deixa a tabela sem o registro dos pares. Até lá, `PYTHONUTF8=1`.
3. Régua: `pilot/ruler_averaged.py` tem os caminhos e os nomes dos pilotos fixos e falharia em colunas de texto. Falta receber raiz de dados, raiz das rodadas, referência e nome de saída.
4. Leitor: a comparação do B2 com o painel, a régua e o controle nas colunas do mecanismo. Os cálculos existem em `audit/review_2026-12-24/goal/panel.py` e `posthoc.py`, presos aos pilotos. Desde esta semana o `origin` grava por dobra os preenchimentos dos clássicos (`classics_fills/`) e as distâncias em `raw_fold_metrics.csv`, então o painel sai sem reajuste.
5. Mesclar `origin/feat/imputation-task` em `explore/nsc-mnar`. O `cell.py` mudou (não espelha mais as rodadas, e linhas para o cluster levam `disable_mlflow=true`).
6. O usuário diz onde roda: placas da medusa1 ou o cluster SLURM. O relatório só dizia "no servidor".

**Rodar de uma worktree** (preferência do usuário) funciona, com três cuidados:

- **Store do MLflow.** `run_batch.sh` e `card_daemon.sh` apagam `MLFLOW_TRACKING_URI`, e numa worktree o endereço padrão (`sqlite:///mlflow.db`, relativo) criaria um store novo e vazio. Cada linha da lista leva `disable_mlflow=true`: os leitores desta linha usam só os arquivos em `/scratch/diogoneiss/explore/<experimento>/`. O preço é não haver rodadas `stage=explore` no MLflow; quem as quiser lá roda do checkout principal.
- **Tabelas.** `datasets/processed_datasets/` é ignorado pelo git e chega à worktree só com `mimic-cardio-toy`. Ligar cada tabela-base do checkout principal: `ln -s <principal>/datasets/processed_datasets/electricity datasets/processed_datasets/electricity`, e o mesmo para `kc2`. Gerador, treino e `nsc_read.py` passam a ver a mesma pasta. A `mimic-sofa-donor` vem de `TRIDENT_DATASETS_ROOT`; uma tabela-base não pode existir nas duas raízes.
- **Sincronização.** O `sync_remote.py` espelha `.git` com remoção: num servidor que o Windows sincroniza, os metadados da worktree sumiriam no próximo envio de código. A medusa1 recebe por `git pull` e não tem esse problema.

Gerar as variantes uma vez e copiar o CSV junto com o `.nsc.json`, byte a byte, para onde mais elas rodarem.

**Etapa 0, zero GPU, no servidor:**

1. Gerar as variantes e conferir as checagens de aceitação.
2. Rodar o análogo HGB na `electricity` inteira (aqui rodou em 15.000 linhas).
3. **Ruído, para fixar 2 ou 4 seeds.** O passo anterior (B2 contra B2 entre seeds) não dá para fazer: a seed do treino também sorteia as dobras, então a dobra 1 da seed 11 e a da seed 12 têm linhas diferentes, e repetir a mesma seed na mesma placa dá diferença zero. No lugar dele: o DP pareado por dobra do log-RMSE entre braços já rodados na `electricity` inteira na medusa1 (`b2-pretrain` contra `b1-ple`, seeds 11 e 12), se os arquivos ainda existirem.

**Etapa 1, flags existentes, sem código de modelo,** em duas partes, seeds 11 e 12:

- **1a: `B2`** nas variantes `electricity` e `kc2` do 5.3. Sobre as mesmas células, em CPU: o painel (já sai de cada rodada), a régua e o controle B2 + constante.
- **1b: `B2` com `DECODE_GAP_TOKEN='"null"'` e `score_column_wise=true`** nas mesmas variantes, mais as duas guardas nos dois braços. Só se a 1a der "B2 atrás" (5.5), ou se o usuário mandar.

A leitura por coluna existe: as células da leitura coluna a coluna entram no ledger com `population = induced_column_wise` e o nome da coluna, e as métricas em `impute/induced/column_wise/*` (`decoding.py` L431–444 no `origin`). Os leitores foram escritos em 2026-12-22:

- `scripts/explore/report.py --read column_wise` (e `--against-read`) lê essas chaves e essas células no lugar do headline, com os baselines do `induced` (as mesmas células). Serve para as **guardas**: ele agrupa pelo nome da variante, então cada sorteio `_s11_`/`_s12_` de uma variante `nsc` vira uma linha de 5 dobras.
- `scripts/explore/nsc_read.py` calcula a métrica da regra (5.5), só nas colunas pareadas e a partir do ledger.

```
uv run --python 3.11 python -B scripts/explore/cell.py nsc-b2   electricity_nsc2p0_s11_60nan 11 config=b2 disable_mlflow=true
uv run --python 3.11 python -B scripts/explore/cell.py nsc-null electricity_nsc2p0_s11_60nan 11 config=b2 'DECODE_GAP_TOKEN="null"' score_column_wise=true disable_mlflow=true
uv run --python 3.11 python -B scripts/explore/nsc_read.py nsc-null --against nsc-b2
uv run --python 3.11 python -B scripts/explore/nsc_read.py nsc-null --against nsc-null --against-read headline   # contraste 3
uv run --python 3.11 python -B scripts/explore/report.py nsc-null --against nsc-b2 --read column_wise            # guardas
```

O valor de `DECODE_GAP_TOKEN` tem de chegar ao `cell.py` como a string JSON `"null"`, com as aspas: um `null` sem aspas vira o nulo do JSON e a célula para com "Unknown decode gap token" (falha visível, nunca um braço `mask` silencioso). Na lista do `run_batch.sh` a linha leva as aspas simples, como acima, porque o `xargs` tira um nível; na fila do `card_daemon.sh`, que não usa `xargs`, vai `DECODE_GAP_TOKEN="null"` sem as simples. Conferido com um treino curto de verdade (6 épocas, `kc2` a 60%, sorteio 21, MLflow desligado, numa cópia da ponta do `origin` fora do repositório; **não é resultado**): os dois braços treinam, o braço `null` grava `induced_column_wise` no ledger, o `nsc_read.py` pareia os braços sem recusar (mesmas células e mesmas verdades), o RMSE recalculado do ledger bate com o logado (diferença relativa de 1e-16, nas duas populações) e o `report.py --read column_wise` devolve `dist_score`. Depois disso rodaram os pilotos na subamostra da `electricity` (5.8, 5.9); no servidor, nada.

Contrastes da 1b, pareados por dobra, só nas colunas dentro do mecanismo:

1. **Primário (diferença de diferenças):** (`null` coluna a coluna − `B2` induzido) na variante `nsc`, menos o mesmo no gêmeo. Isola a leitura do padrão do imposto do regime `[NULL]`.
2. **Absoluto:** (`null` coluna a coluna − `B2` induzido) na variante `nsc`. É o que um usuário veria.
3. **Descritivo:** dentro do modelo `null`, coluna a coluna contra tudo-`[MASK]`. A segunda leitura está fora da forma de treino (P10), então não decide nada.

Diagnósticos em todo braço: viés com sinal nas lacunas induzidas; as mesmas métricas separadas em "parceiro observado" e "parceiro ausente"; MAE e `dist_score` (no `nsc_read.py`, W1: a média por coluna da distância de Wasserstein, o numerador do `dist_score`). A leitura coluna a coluna custa um passe por coluna com lacuna (8 na `electricity`), o que muda o argumento de tempo contra os rivais; os **segundos não são medidos** na Etapa 1, porque o treino não cronometra essa leitura e o `timing_cell.py` não aceita `score_column_wise`.

**Etapa 2:** não há. A mistura de vistas e a correção por razão de chances que estavam aqui foram substituídas pelos candidatos do 5.8, e a etapa C que os testaria está suspensa (5.5).

### 5.5 Regras do servidor (reescritas em 2026-12-25)

**Quando foram escritas:** depois dos pilotos e da revisão de 2026-12-24, antes de existir qualquer escore `nsc` no servidor. O texto anterior está em `9218dec`; a versão anterior aos pilotos, em `15ed88e`.

- **Não mudou:** a variante que decide a leitura do padrão (`electricity`, 60%, slope 2,0, pares por posição), a métrica, os contrastes, o limiar de 2%, as 2 seeds de partida e a regra de que pilotos não contam.
- **Mudou:** a pergunta que vem primeiro (B2 contra as árvores), o braço `null` condicionado a ela, a cláusula do controle B2 + constante, o que cada desfecho autoriza, as tolerâncias que não tinham número, o papel do MAE e o gatilho do número de seeds (antes, ruído B2 contra B2). A `mimic-sofa-donor` como alvo saiu até decisão do usuário. `dist_score` deixa de decidir, por causa do E269 e não dos pilotos.

**Métrica e intervalo**

- **RMSE** por dobra das células das colunas dentro do mecanismo, lido do ledger (`induced` no B2, `induced_column_wise` no braço `null`), em unidades padronizadas da dobra.
- **Diferença relativa:** por par (sorteio, seed, dobra), o logaritmo da razão dos RMSEs; a tabela mostra $\exp(\text{média}) - 1$. O contraste primário subtrai o mesmo logaritmo no gêmeo.
- **Intervalo:** Nadeau–Bengio com fator 1/4, que decide; 2/7 (a razão real entre teste e treino) vai ao lado, sem decidir. É a convenção do `origin` (E246).
- **Ao lado, sempre impressos:** MAE; a mediana por coluna; o RMSE em **unidade comum**, com cada coluna na escala da tabela completa. O scaler da dobra só vê os valores que a máscara deixou, e no piloto o DP de `vicprice` sob o mecanismo cai a 0,49 do completo: a variante e o gêmeo pesam as colunas de modo diferente. Nos pilotos a unidade comum muda o tamanho e não o sinal (dois tokens contra B2: −7,3% em vez de −4,8%).
- **`dist_score`, W1 e `sw_score`:** ao lado, sem decidir.

**Seeds:** 11 e 12. Sobe para 11 a 14 só se o DP pareado do passo 3 da Etapa 0 passar de **2%**, e isso é decidido antes de ler qualquer escore `nsc`. Se aqueles arquivos não existirem mais, ficam 2. Com 10 pares a meia-largura é 1,34 DP pareado; com 20, 1,15.

**Leitura única.** Cada parte é lida uma vez, com todas as células, os gêmeos e a régua prontos. Célula com `FAILED` volta para a fila antes da leitura. Nada de ler 5 pares e depois 10, e nenhuma seed a mais depois da leitura.

**Etapa 1a: o B2 fica atrás das árvores?**

- **Comparadores fixados agora:** o HGB do painel e a régua. LightGBM, missForest e o controle B2 + constante vão ao lado.
- **Onde:** `electricity` a 60%, slope 2,0, nos dois grupos de pares.
- **"B2 atrás":** em pelo menos uma das quatro leituras (dois comparadores, dois grupos) o intervalo do B2 contra o comparador exclui zero contra o B2. O gatilho é largo de propósito, porque só abre a 1b; no texto, cada leitura é dita por si.
- **"B2 à frente":** alguma leitura exclui zero a favor e nenhuma contra. **"Sem diferença detectada":** o resto.

**Etapa 1b: os dois tokens ajudam o B2?** Desfechos, nesta ordem, nos pares por posição:

| Desfecho | Condição | O que autoriza |
|---|---|---|
| **Go** | Contraste absoluto (braço `null` contra B2) com ganho de pelo menos 2% e intervalo que exclui zero; ganho, em estimativa pontual do contraste absoluto, também a 40% e no slope 1,0; viés absoluto menor que o do B2 nas células de parceiro ausente; MAE sem intervalo que exclua zero contra; guardas e controle de pé (abaixo) | Os dois tokens como modo opt-in, com confirmação própria (ticket, seeds novas) |
| **Leitura real, mas com imposto** | O contraste primário exclui zero a favor e o Go falha | Uma frase diagnóstica. Nenhum código |
| **No-Go** | O intervalo do contraste primário exclui um ganho de 2% ou mais | A separação `[NULL]`/`[MASK]` fecha para imputação |
| **Inconclusivo** | O resto | Reporta-se o intervalo. Se o MAE excluir zero a favor nos dois contrastes, chama-se "inconclusivo em RMSE, com sinal em MAE": vale uma frase sobre MAE e não vira Go |

- **Guardas** (`mimic-sofa_natural`, `mimic-sofa-donor_tmatch_20nan`): `impute_score`, log-razão por dobra. A guarda cai se o intervalo inteiro ficar acima de +1%.
- **Controle:** se o braço `null` não ficar à frente do B2 + constante em RMSE nem em MAE (intervalo que exclua zero em pelo menos um dos dois), o Go vira "leitura real": o ganho é o de um deslocamento por coluna, que não pede segundo token.
- **Padrão ou opt-in:** se o gêmeo ou a `kc2` ficar mais de 1% pior em estimativa pontual, é opt-in. A previsão continua sendo opt-in.
- **Viés da ordem.** A 1b só roda se o B2 sair mal na 1a, e o mesmo B2 é a referência da 1b. Um B2 azarado abre a porta e facilita o contraste absoluto. O primário, líquido do gêmeo, sofre o mesmo; isso vai declarado junto do resultado.
- **Pares dependentes:** as mesmas leituras, como segundo grupo. Não decidem o Go.

**O que cada resultado compra para o artigo**

| Resultado da 1a | Frase que autoriza (exploração; precisa de confirmação) |
|---|---|
| B2 atrás | "Sob MNAR entre colunas o B2 perde para árvores que veem a lacuna", com a régua no painel. O artigo não pode falar de "MNAR" sem dizer qual |
| B2 à frente | O déficit do piloto não se repete na tabela inteira. O degrau `nsc` entra na escada com o B2 de pé, e a 1b não roda |
| Sem diferença detectada | Só o intervalo. Não autoriza "o déficit era de tabela pequena". A 1b não roda sem ordem do usuário |

**Etapa C, suspensa.** Reabre só com as três: na tabela inteira e nos pares dependentes, a régua à frente dos dois tokens com intervalo que exclui zero em RMSE **e** em MAE; uma regra nova escrita antes do código, com poder calculado (a de 5.9 tem 5% a 15% de chance de Go para um candidato do tamanho esperado); e autorização do usuário. Viés sozinho não serve de critério (seção 0).

**Previsão:** na 1a, o B2 encosta nas árvores com 45 mil linhas nos pares por posição e fica atrás da régua nos dependentes. Na 1b, se rodar, "leitura real, mas com imposto".

**Se passar:** a confirmação precisa de tabelas e seeds registradas antes da leitura; as 7001–7003 estão gastas e não há outro conjunto reservado.

**Custo (células de GPU, 2 seeds):** 1a, 9 variantes de B2 (7 na `electricity`, 2 na `kc2`), 18 células. 1b, mais 22 do braço `null` e 4 do B2 nas guardas. A `electricity` domina: pela escala dos pilotos, 2 a 4 horas por célula na RTX 3050 local, menos nas placas do servidor; o tempo real sai das rodadas `b1-ple` da medusa1. A régua é CPU.

### 5.6 O que um Go compra para o artigo

> **A tabela de desfechos do 5.5 manda.** O texto abaixo é de 2026-12-22.

- O braço da 1b é o desenho de dois tokens que a seção 4.11 chama de incremental (Knockout, MaskTab, AID-MAE). Um Go **não** é "arquitetura nova publicável".
- A contribuição defensável seria dupla: um degrau **identificado** de MNAR numa avaliação em escada (MCAR, MAR, MNAR sem autocensura, self-masking, driver latente, esconder o meio), dizendo em cada degrau o que os dados identificam; e, no estimador, algo que ataque o viés que sobra depois dos dois tokens nas células de parceiro ausente. **Atualizado em 5.8:** a segunda parte agora tem derivação, três candidatos e evidência local (análogo e dois pilotos), mas nenhum código de modelo; a identidade e imputadores válidos para este mecanismo já estão publicados, e o baseline encadeado com indicadores é a régua.
- Com No-Go, o degrau continua valendo como avaliação: mostra que o B2 já lê o padrão diluído, e a escada entra no artigo sem método novo, mas com a régua no painel. A ideia de escada tem precedentes que a wiki registra e o texto deve citar: PARCS, Nabi e Bhattacharya, e R-miss-tastic.

### 5.7 Sensibilidade, sem portão

- **Self-masking** (`probit`, slopes 0,5 e 2,0), o **dial de seleção** (4.7) e o **TRIDENT-SM** (6-A) ficam como curvas de sensibilidade: quanto o preenchimento muda se a ausência depender do próprio valor. Sem alegação de acurácia e sem regra de Go.
- **O olhar de zero GPU já foi feito no `origin` e descartado** como ganho de acurácia (`docs/exploration/2026-12-23-mechanism-tilt.md`, com slope 0,5 e censura). Só o slope 2,0 com viés assinado não rodou; se ainda interessar como curva: nos ledgers do B2 (`nq-smoke-b2`, seed 11), inclinar os resíduos observados por $e^{\hat a_j r}$, com $\hat a_j$ o slope da regressão logística do indicador de lacuna em $\hat\mu_j$, e registrar o viés com sinal. Usar `actual_original_units` / `imputed_original_units` e repadronizar uma vez. Slope 2,0: `uv run --python 3.11 python datasets/generate_mnar.py --bases kc2 spambase --pct 0.6 --slope 2.0` (passar `--bases` sempre: o padrão reescreve `biodeg` e `vehicle`).
- **Driver latente** (MAR numa gravidade $U$, depois apagar $U$) e **esconder o meio** são os degraus mais próximos da clínica e não são identificados: entram só como robustez do B2 contra os rivais, sem método.

### 5.8 Desenho da correção para parceiro ausente (2026-12-22): derivação, o que rodou localmente e o que muda

Trabalho de desenho feito enquanto a Etapa 0 espera o servidor. Cada número vem de um de três lugares, sempre nomeado: **brinquedo** (quadratura, enumeração ou simulação com resposta conhecida), **análogo** (HGB, não é o B2) ou **piloto** (o B2 real, local, fora do portão). Nenhum código de modelo foi escrito. Uma revisão adversarial desta seção derrubou duas conclusões da primeira versão; o que mudou está marcado.

Scripts, em [2026-12-22-null-mask-scripts](2026-12-22-null-mask-scripts/): `nsc_toy.py` (par, self-masking e MCAR por quadratura), `nsc_odds_analogue.py` (o análogo), as saídas citadas em `outputs/`, o lançador e a leitura dos pilotos em `pilot/` e, em `groundwork/`, as conferências independentes (quadratura e simulação de 4 milhões de linhas, brinquedo discreto, o peso do token único com um e dois pares, correlações parciais da `electricity`).

#### O que o treino por células escondidas estima

Par $(j,k)$: $P(M_j=1\mid X)=\pi_j(x_k)$, $P(M_k=1\mid X)=\pi_k(x_j)$, indicadores independentes dado $X$; $z$ é o resto visível da linha, **com o seu padrão real de lacunas**. Para qualquer evento $C$ feito de valores visíveis e do padrão dos outros indicadores,

$$\frac{p(x_j\mid C, M_j=1)}{p(x_j\mid C, M_j=0)} = \frac{\text{odds}(M_j=1\mid x_j, C)}{\text{odds}(M_j=1\mid C)}.$$

O treino aprende a lei com $M_j=0$ e a leitura pede a lei com $M_j=1$: coincidem se, e só se, a razão de chances de $M_j$ não depende de $x_j$ dado $C$.

- **Parceiro observado:** a razão de chances é $\pi_j(x_k)$, não depende de $x_j$. O treino é **exato**. A lei certa não é a condicional de dados completos: as duas carregam o fator $1-\pi_k(x_j)$, porque "o parceiro foi observado nesta linha" informa sobre $x_j$.
- **Parceiro também ausente:** falta o fator $r(x_j,z)=\dfrac{E[\pi_j(X_k)\mid x_j,z]}{E[1-\pi_j(X_k)\mid x_j,z]}$, a razão de chances de $M_j$ dado **o próprio valor**. Sem o parceiro à vista, o mecanismo vira um self-masking induzido pela dependência do par. A diferença para o self-masking de verdade é que o fator é identificado: é o termo de seleção do Caminho 1 e do TRIDENT-SM, sem a hipótese não testável.
- **Quando o fator importa:** $r$ só varia com $x_j$ se a lei do parceiro depende do alvo **dado o resto da linha**. São precisas as duas coisas: o resto não explicar o alvo por inteiro, e o par continuar dependente depois de condicionar no resto. Com o par condicionalmente independente o viés é zero por mais fraco que seja o contexto.

Pesos que tornam o treino exato para um par (quadratura, enumeração num brinquedo discreto e simulação, em três derivações independentes):

| Peso | Linhas de treino | Valor | Precisa do indicador de lacuna real? |
|---|---|---|---|
| **A** | alvo observado, parceiro lacuna real | $r(x_j,z)$ | sim |
| **D** | alvo observado, parceiro não visível (lacuna real ou escondido pelo amostrador) | $r\cdot\dfrac{\pi_k(x_j)}{\pi_k(x_j)+h\,(1-\pi_k(x_j))}$, $h$ a taxa com que o amostrador escondeu aquela linha | não, com um par só |
| B | ambos observados, os dois escondidos | $\text{odds}_j(x_k)\cdot\text{odds}_k(x_j)$ | sim |

- **Correção da primeira versão:** o peso D estava escrito como $\pi_k\cdot r$, que só é exato se o parceiro for escondido em toda instância. Com o amostrador por linha ele inclina demais (brinquedo: +0,78 contra +0,71 pedido). O fator $\pi_k/(\pi_k+h(1-\pi_k))$ é a probabilidade de o parceiro não visível ser uma lacuna real.
- **Com dois ou mais pares o peso D deixa de ser exato.** O token único não distingue as lacunas reais dos outros pares das células escondidas, e sobra um fator que nenhum peso do par $(j,k)$ contém: resíduo de 0,02 a 0,07 DP no brinquedo de dois pares, inclusive com o parceiro visível. Dois tokens com o peso A são exatos em todo padrão.
- **O que se estima:** $\pi_j$ por regressão de $M_j$ em $x_k$ nas linhas em que $x_k$ foi observado (identificado apesar da seleção, porque $M_j \perp (X_j, M_k)\mid X_k$); $r$ pela média das chances sob a lei do parceiro dado o alvo visível, que é o caso "parceiro observado" com os papéis trocados, ou por regressão das chances nas linhas em que os dois foram observados.
- **Chances no valor previsto do parceiro erram** por Jensen no brinquedo (+0,60 contra +0,71). **Chances no valor realizado têm variância infinita** em slope forte; promediadas, tamanho efetivo de 48% (correlação 0,6, slope 2,0).
- **O peso B não converge** em slope 2,0: produto de duas chances em linhas que quase não existem onde as lacunas duplas moram.
- **Positividade fraca não aparece no diagnóstico.** Em slope forte a estimativa não paramétrica de $r$ fica enviesada na direção de "sem correção" com tamanho efetivo de aparência saudável.
- **Par muito colinear:** com correlação 0,9 e slope 2,0 o peso não tem variância finita (tamanho efetivo praticamente zero; o número depende do corte). A slope 1,0 é 16% e a slope 0,5 é 64%.

Quando as hipóteses falham (brinquedo): sob MCAR todo peso é constante dentro do grupo; sob MAR num sempre-observado o peso A é constante dado o contexto; sob self-masking nada é identificado e a correção anda 4% do caminho com correlação 0,3, 16% com 0,6 e metade com 0,9, sem passar do ponto; com uma causa comum oculta dos dois indicadores o próprio caso "parceiro observado" quebra e os pesos **sobrecorrigem** (visto só em slope 0,7; em 2,0 a integral não convergiu). Com vários drivers por coluna o peso vira um produto de chances e cadeias de drivers ausentes pedem tratamento conjunto: fora dos pares, só as identidades foram conferidas.

O E65 não testou nada disto: ele inclinava a **probabilidade de esconder** por uma propensão que nunca lê o valor da própria célula, com a loss sem peso. Os pesos acima multiplicam a loss e dependem do valor do alvo.

#### O que rodou no análogo

Células com o parceiro também ausente, 60%, slope 2,0. "Viés" é a mediana por coluna do valor absoluto do viés, em DP. RMSE relativo aos dois tokens na variante com mecanismo; entre parênteses, líquido do gêmeo MCAR. `electricity`: amostra de 15.000 linhas, uma máscara (semente 4242), duas partições treino/teste. Sintética: 12.000 linhas gaussianas, correlação 0,6 no par e 0,2 fora, duas partições.

| Braço | `electricity`, pares dependentes: viés | RMSE | `electricity`, pares por posição: viés | RMSE | Sintética: viés | RMSE |
|---|---|---|---|---|---|---|
| Token único (análogo do B2) | 0,41 | +10,7% | 0,27 | +13,2% | 0,89 | +35,8% |
| Dois tokens | 0,27 | 0 | 0,07 | 0 | 0,41 | 0 |
| Dois tokens + peso A, propensão oráculo | 0,08 | **−5,0%** (−5,2%) | 0,05 | +0,4% (+0,9%) | 0,23 | −7,8% (−7,7%) |
| Dois tokens + peso A, propensão estimada | 0,09 | −4,9% (−4,7%) | 0,05 | +0,7% (+0,9%) | 0,23 | −7,8% (−7,8%) |
| Idem, chances no valor previsto | 0,09 | −5,0% (−5,0%) | 0,04 | +0,6% (+0,6%) | 0,09 | −10,3% (−10,5%) |
| Idem, sem conhecer os pares | 0,08 | −3,8% | 0,05 | +0,6% (+1,7%) | 0,23 | −7,6% (−7,9%) |
| Token único + peso D (sem indicador) | 0,15 | −4,1% (−2,8%) | 0,08 | +1,3% (+3,2%) | 0,30 | −3,4% (−3,8%) |
| Token único + cabeça de padrão com peso | 0,07 | −1,6% | 0,04 | +4,8% (+5,4%) | 0,21 | −7,2% (−7,0%) |
| Encadeado com indicadores (rota publicada, sem peso) | 0,11 | **−7,1%** | 0,04 | +2,0% | 0,16 | **−12,1%** |

- **Pares dependentes** na `electricity`: `nswdemand`–`vicdemand`, `date`–`transfer`, `nswprice`–`vicprice` (correlação parcial 0,61, 0,51 e 0,27), contra 0,02, 0,16 e 0,05 nos pares por posição. `transfer`, `vicprice` e `vicdemand` têm 38,5% das linhas num valor só. Com outra semente de máscara (7) nos pares dependentes: peso A oráculo −5,3%, estimado −3,5%, peso D −4,7%, encadeado −6,8%.
- **Gêmeo MCAR:** os pesos ficam inertes (tamanho efetivo de 0,98 a 1,00, salvo o braço que não conhece os pares, 0,90; RMSE entre −1,4% e +0,7% dos dois tokens nessas células). O encadeado fica de +1,7% a +3,0% atrás dos dois tokens no gêmeo da `electricity` em todas as células, e 3,6% à frente na sintética.
- **Em todas as células** das colunas (o que a regra do 5.5 lê), pares dependentes: peso A oráculo −4,3%, peso D −3,5%, encadeado −7,5% contra os dois tokens; dois tokens −7,8% contra o token único.
- **A cabeça de padrão sem peso chega perto dos dois tokens** nos pares dependentes (0,0%) e na sintética (+0,9%); nos pares por posição fica 4,9% atrás.
- **Os sorteios do parceiro entregam só parte da inclinação.** Na sintética, o peso com as chances no valor verdadeiro do parceiro (indisponível na prática) deixa viés de 0,10; os pesos promediados, 0,23. Os braços "oráculo" e "estimado" partilham esses sorteios, então o que os limita é a preditiva do parceiro, não a propensão. Por isso as chances no valor previsto, que o brinquedo condena, saem melhor na sintética.
- **O RMSE sozinho não distingue os mecanismos.** Sob self-masking na sintética (hipótese falsa) os mesmos braços baixam o RMSE de 8% a 11%, tanto quanto sob o mecanismo de pares; só o viés separa (corte de 13% contra 44%).
- **O ganho do encadeado nas células de parceiro ausente vem de condicionar no parceiro preenchido**, não de treinar no mesmo padrão em que lê. O encadeado é o único braço sem células escondidas a mais no treino; o controle (dois tokens treinados sem esconder nada a mais) fica em −0,9% contra os dois tokens nas duas tabelas e não mexe no viés (0,25 contra 0,27; 0,40 contra 0,41), contra −7,1% e −12,1% do encadeado. Fora dessas células o controle explica boa parte da vantagem dele (parceiro observado: −3,4% contra −1,8% na `electricity`), e no gêmeo o controle ganha dos dois tokens por 1,5% a 2,2%: no HGB, esconder células a mais custa.
- Diferenças de 1 a 2 pontos entre braços estão dentro da variação entre sementes de máscara medida pela revisão (cerca de 1 ponto a 12.000 linhas).

#### Pilotos, B2 real

RTX 3050, 750 épocas, `electricity` subamostrada a 5.000 linhas, 60%, slope 2,0, sorteio e seed 21, MLflow desligado; 5 pares de dobra cada; fora do portão.

**Piloto 1, pares por posição** (o desenho do 5.3):

| Contraste (colunas do mecanismo, `nsc_read.py`) | Δ RMSE, NB 95% | Viés: B2 → braço |
|---|---|---|
| `null` coluna a coluna contra B2, variante `nsc` | −5,5% [−11,0%, +0,4%] | −0,18 → −0,07 |
| o mesmo no gêmeo MCAR (o imposto do regime `[NULL]`) | +2,1% [−0,6%, +4,9%] | −0,01 → −0,01 |
| **líquido do gêmeo (contraste primário)** | **−7,5% [−12,5%, −2,1%]** | |
| só células com parceiro também ausente (64%) | −7,9% [−15,8%, +0,8%] | −0,30 → −0,12 |
| só células com parceiro observado (36%) | −0,4% [−6,7%, +6,3%] | +0,04 → +0,01 |
| dentro do modelo `null`: coluna a coluna contra tudo-`[MASK]` | −34,9% [−52,0%, −11,6%] | −0,87 → −0,07 |

- **O Transformer lê o padrão, com a assinatura da teoria:** ganho e queda de viés nas células de parceiro ausente, nada com o parceiro observado. O líquido de −7,5% coincide com o que o análogo previa a 60% e slope 2,0 (−7,3%, seção 5.2).
- **O regime `[NULL]` cobra cerca de 2 pontos sob MCAR**, o mesmo tamanho medido na receita antiga. O intervalo ainda inclui zero.
- **O desfecho do piloto seria "leitura real, mas com imposto"**: o primário exclui zero a favor e o absoluto não exclui. É um sorteio só, com 5 pares de dobra, numa subamostra: não entra no portão e não substitui a Etapa 1.
- **O headline do modelo `null` não serve nesta família** (RMSE 1,60 contra 1,09): mostrar todas as lacunas como `[MASK]` a um modelo treinado com `[NULL]` está fora da forma de treino. Toda leitura do braço `null` tem de ser a coluna a coluna.
- Em todas as colunas (inclusive `day` e `transfer`, `report.py`), `impute_score` na variante `nsc` e no gêmeo: B2 0,822 e 0,833; braço `null` coluna a coluna 0,789 e 0,850; HGB do painel 0,817 e 0,851. **Na variante `nsc` o B2 fica atrás do HGB** e o braço `null` passa à frente dos dois; no gêmeo o B2 lidera.
- Custo local: 24 a 29 minutos por célula na RTX 3050, com a CPU dividida.

**Piloto 2, pares dependentes:**

| Contraste (colunas do mecanismo, `nsc_read.py`) | Δ RMSE, NB 95% | Viés: B2 → braço |
|---|---|---|
| `null` coluna a coluna contra B2, variante `nsc` | −5,3% [−10,2%, −0,2%] | −0,45 → −0,34 |
| o mesmo no gêmeo MCAR (o imposto do regime `[NULL]`) | +2,7% [−0,7%, +6,2%] | −0,01 → −0,02 |
| **líquido do gêmeo (contraste primário)** | **−7,8% [−13,1%, −2,2%]** | |
| só células com parceiro também ausente (70%) | −6,5% [−11,6%, −1,0%] | −0,62 → −0,45 |
| só células com parceiro observado (30%) | +1,9% [−4,0%, +8,1%] | −0,05 → −0,08 |

- **Com os pares dependentes a leitura do padrão tem o mesmo tamanho** (−7,8% líquidos contra −7,5% no piloto 1), e aqui o ganho absoluto exclui zero. Os dois pilotos não são réplicas independentes: partilham linhas, seed e dobras, e o gêmeo é a mesma rodada lida em dois conjuntos de colunas.
- **Sobra muito viés depois dos dois tokens:** −0,45 DP nas células de parceiro ausente, contra −0,12 no piloto 1. Os dois tokens tiram cerca de 27% do viés do token único aqui, contra cerca de 62% no piloto 1. O tamanho bate com o que a derivação prevê para pares dependentes e com o análogo (0,27 contra 0,07), mas nada aqui mostra que esse resíduo é o fator identificado e não outra coisa (capacidade, cauda das colunas com massa num valor).
- **O imposto do `[NULL]`** lido nas colunas deste grupo é +2,7%, com intervalo que inclui zero. É a mesma rodada do gêmeo do piloto 1 (slope 0 não depende dos pares), não uma segunda medida.
- Em todas as colunas (`impute_score`): B2 0,810, braço `null` 0,777, HGB do painel 0,786. De novo o B2 fica atrás do HGB na variante `nsc` e o braço `null` passa à frente.
- Um sorteio, 5 pares de dobra, subamostra: fora do portão, como o piloto 1.

#### Decisões

1. **A margem de parada falhou como foi escrita e a conclusão que tirei dela estava errada.** Escrita antes de rodar, ela pedia que o peso A com propensão oráculo cortasse o viés pela metade e baixasse o RMSE em 2% líquidos na `electricity`. Com os pares por posição isso não aconteceu (viés 0,07 → 0,05, RMSE +0,9%). A primeira versão desta seção concluiu "descartada"; a revisão mostrou que nesses pares não havia o que corrigir. **Com pares dependentes, escolhidos depois de ver esse resultado, a mesma margem passa** nas duas sementes de máscara (viés 0,27 → 0,08; RMSE −5,2%). É evidência exploratória, não o teste pré-fixado.
2. **A escolha dos pares decide o que o experimento mede.** Pares por posição medem só a leitura do padrão (o ganho dos dois tokens). Pares com correlação parcial alta medem também o viés que sobra depois dos dois tokens, que é onde um estimador novo teria o que mostrar.
3. **O encadeado com indicadores é a régua.** É a rota publicada para este mecanismo e, no análogo, ganha dos pesos sempre que há algo a corrigir (−7% e −12% contra −5% e −8%), sem propensão e sem peso. Entra como baseline obrigatório nas variantes `nsc`, e qualquer correção de um passe tem de ser comparada com ele.
4. **O peso D vale como alternativa sem `[NULL]`, com ressalvas.** No análogo, nos pares dependentes, ganha dos dois tokens (−4,1%) usando só o token único; nos pares por posição recupera a maior parte do ganho deles sem os alcançar. Não é exato com mais de um par e só foi rodado com os pares dados.

#### Novidade, revista depois da busca

- **A identidade não é nova.** Malinsky et al. (2022, corolário 2) e Sadinle e Reiter (2017, eq. 3) já dão a lei das lacunas como a lei de um padrão mais observado inclinada pela razão de chances; Beesley et al. (2021) têm a versão por célula.
- **Imputadores válidos para este mecanismo já existem** (os quatro lidos por resumo, nenhum tem ficha na wiki; até serem lidos no original, a régua deve ser chamada de "encadeado com indicadores, implementação nossa"): equações encadeadas com indicadores de lacuna como preditores (Beesley et al. 2021; Ren et al. 2023, FCS-NSC), um encadeado com florestas (Phung et al. 2025) e um modelo latente profundo com identificação sob no-self-censoring condicional (Xie et al. 2026). Chegam à mesma lei **sem peso**, condicionando no valor imputado do parceiro dentro de um laço de Gibbs.
- **Peso por razão de chances de propensão na loss de imputação** existe para MAR (Shannon et al. 2026), onde o peso é função das entradas e some com um modelo flexível. Aqui o peso depende do próprio alvo e muda o ótimo.
- **O que não foi achado:** um reconstrutor mascarado amortizado, de um passe, cujo peso é a razão de chances promediada sob a preditiva do próprio modelo para o parceiro (peso A), ou a versão sem indicador (peso D). É uma alegação estreita: a mesma lei que o encadeado atinge, em um passe, ao preço de estimar propensões. Dizer "primeiro imputador válido sob MNAR sem autocensura", ou "primeiro profundo", seria falso.
- Limites da busca: 22 consultas, vários artigos lidos só por resumo ou trecho, sem Google Scholar nem grafo de citações. "Não achado" não é prova de ausência.

#### Três candidatos para o estimador, nenhum implementado

> **Nenhum vai a código agora** (etapa C suspensa, 5.5). Falta na tabela um quarto, que o análogo já rodou: a cabeça de padrão com peso sobre um modelo de token único (`A+head w`). Tem o menor viés de todos nos pares dependentes (0,07) e só 1,6% de RMSE sobre os dois tokens: viés corrigido, RMSE quase parado, o mesmo que o controle da seção 0 mostra no B2.

| Candidato | O que muda no B2 | Passes na leitura | Estado |
|---|---|---|---|
| Dois tokens + peso A | `[NULL]` como contexto, peso na loss nas linhas de parceiro ausente, propensões estimadas | um por coluna com lacuna | análogo: −5% nos pares dependentes |
| Token único + peso D | só o peso na loss; arquitetura intacta | um | análogo: −4%; aproximado com vários pares |
| **Encadeado amortizado em dois estágios** | estágio 1 preenche as lacunas com sorteios; estágio 2 treina com os valores preenchidos mais um marcador "era lacuna", escondendo células observadas | dois ou mais | só o análogo em HGB (o braço encadeado); nada no Transformer |

O terceiro é a rota publicada com o Transformer no lugar das regressões. Não usa propensão nem peso, é o melhor braço do análogo, e dá a `[NULL]` e ao preenchimento papéis diferentes em dois estágios, que era o pedido original desta auditoria. O custo é a leitura em mais de um passe e a novidade menor.

O que qualquer um deles pede no código de treino (lido no `explore/nsc-mnar`, não escrito): loss com peso por célula (hoje ela soma e divide pela contagem conjunta das colunas); a taxa de mascaramento da linha, que o amostrador sorteia e não devolve; uma decisão sobre a validação, porque o checkpoint do B2 é escolhido pela loss sem peso numa máscara de células observadas, que é justamente a lei que a correção abandona; e propensões sem conhecer os pares.

#### O que muda no plano

- **5.3, variantes:** gerar as variantes `nsc` da `electricity` também com `--pairs` escolhidos por correlação parcial na tabela completa, antes de qualquer rodada. Hoje o gerador dá o mesmo nome às duas escolhas de pares e recusa a segunda; falta um marcador no nome.
- **5.4, Etapa 1:** acrescentar o baseline encadeado com indicadores nas variantes `nsc`.
- **5.5:** o portão continua sendo o dos pares por posição, como fixado. Os pares dependentes entram como segundo grupo, com a sua própria leitura, a fixar antes de rodar no servidor.
- **5.6:** a frase "correção por razão de chances com leitura em poucos passes" sai como estava. O que a evidência local sustenta é: dois tokens leem o padrão; onde o par é dependente sobra viés; três candidatos o atacam, e o mais forte no análogo é o encadeado.
- **Análogo na tabela inteira:** os scripts agora desligam o `early_stopping` do HGB, que liga sozinho acima de 10.000 amostras e mudaria os braços com o tamanho da tabela.

### 5.9 Quick check do estimador: plano e desfechos, escritos antes de rodar (2026-12-22)

> **Encerrado em 2026-12-24.** A diferença existe (10 pares, abaixo), mas a etapa C como escrita quase não decide; está suspensa. Regra atual em 5.5.

**O que este teste decide:** se vale escrever código de treino para um estimador além dos dois tokens, e qual dos três candidatos do 5.8. Não decide o portão do 5.5 (a leitura por dois tokens), que é da Etapa 1 no servidor. Tudo aqui é piloto: tabela `electricity` subamostrada, local, fora do portão.

**Leitura grátis que já existe** (`per_column_imputation.csv` dos quatro pilotos; colunas do mecanismo; mediana por coluna do RMSE relativo ao B2):

| Método | `nsc`, pares por posição | gêmeo | `nsc`, pares dependentes | gêmeo |
|---|---|---|---|---|
| Braço `null` coluna a coluna | −6,7% | +2,4% | −5,6% | +2,4% |
| HGB do painel (NaN nas lacunas, sem indicador) | −2,3% | +2,4% | −4,9% | +1,9% |
| LightGBM do painel | −2,5% | +2,8% | −5,4% | +1,8% |
| ICE do painel (encadeado, sem indicador) | +35,7% | +11,2% | +23,5% | +15,1% |
| missForest do painel | +27,0% | +10,6% | +8,8% | +10,0% |

Nas variantes `nsc` as árvores do painel ganham do B2, e com pares dependentes empatam com o braço `null`. Os encadeados do painel (sem indicadores) ficam muito atrás. A régua publicada, encadeado **com** indicadores, não está no painel.

**Etapa A, a régua nas células do piloto (CPU, sem código de modelo).** HGB encadeado com indicadores, ajustado por dobra nas quatro tabelas dos pilotos e pontuado exatamente nas células `induced` do ledger: colunas do mecanismo, mesma separação por parceiro, mesma unidade (o `actual` do ledger está na escala da dobra). A pertença às dobras é recuperada casando `actual_original_units` com a tabela completa, com conferência; não é rederivada.

Decide a variante de **pares dependentes** (é onde o 5.8 diz que um estimador teria o que mostrar); a de pares por posição é reportada ao lado. Contraste: RMSE da régua contra o braço `null` coluna a coluna, colunas do mecanismo, pelo `nsc_read.py` (escrito antes de a régua terminar de rodar).

- Régua não melhor que o braço `null` (intervalo pareado por dobra inclui zero ou é contra): **nenhum estimador novo é necessário**; a técnica é a leitura por dois tokens e o quick check termina aqui.
- Régua à frente com intervalo que exclui zero: essa diferença é o alvo e a barra de qualquer alegação de novidade. Segue.

**Etapa B, confirmar qual braço ganhou (análogo, minutos).** O encadeado que ganhou no 5.8 rodou 13 varreduras com sorteios e promediou 10. O candidato "dois estágios" preenche uma vez. Braços a acrescentar: 1 e 2 varreduras, e preenchimento pela média contra sorteio.

Braço que decide: "preenche uma vez, treina uma vez" com preenchimento pela previsão (`2S mean`), contra o encadeado de 13 varreduras, em RMSE relativo aos dois tokens nas células de parceiro ausente, nas duas tabelas (`electricity` com pares dependentes e a sintética).

- Uma varredura mantém pelo menos metade do ganho das 13 nas células de parceiro ausente: o candidato de dois estágios fica como descrito.
- Não mantém: o custo dele está errado (precisa de muitos passes) e o peso no token único sobe para primeiro candidato.

**Etapa C, o sobrevivente atrás de uma flag (código de treino; pede autorização).** Mesmas células do sorteio 21 mais um sorteio novo, 22, fixado agora, para 10 pares de dobra (com 5 a meia-largura foi de cerca de 5 pontos, o tamanho do efeito esperado). Braços nas mesmas células, variante e gêmeo: B2, `null` coluna a coluna, o candidato, a régua. Pares dependentes, com a lista fixada na tabela completa antes de gerar.

- **Go**, as três: fecha pelo menos metade da diferença entre a régua e o braço `null` nas colunas do mecanismo; no gêmeo fica dentro de 1% do B2; as células de parceiro observado não mudam (intervalo inclui zero).
- **No-Go:** o intervalo do candidato contra o braço `null` exclui qualquer ganho, ou o gêmeo fica mais de 1% pior que o B2 com intervalo que exclui zero.
- **Inconclusivo:** o resto. Sem sorteios a mais.

Um Go aqui compra a implementação cuidada e a ida ao servidor. Nenhum desfecho substitui a Etapa 1.

#### Resultado das etapas A e B (2026-12-22, noite)

Scripts: `pilot/ruler_on_pilot_cells.py` (etapa A) e os braços `chain 1`, `chain 2`, `chain pt`, `2S mean`, `2S draw` de `nsc_odds_analogue.py` (etapa B). Três verificadores independentes refizeram as dobras pelo divisor do treino, procuraram vazamento e recalcularam os contrastes sem o `nsc_read.py`: os números batem, não há vazamento, e o mapeamento de linhas é exato na variante que decide.

**Etapa A.** B2 real contra a régua nas mesmas células, pares dependentes, colunas do mecanismo, 5 pares de dobra:

| Contraste | Δ RMSE, NB 95% |
|---|---|
| Régua contra o braço `null` coluna a coluna (o que decide) | −5,3% [−9,7%, −0,7%] |
| O mesmo com outro fluxo de sorteios da régua | −3,5% [−8,8%, +2,0%] |
| O mesmo com a régua ajustada nas 3.500 linhas de treino do modelo real | −4,3% [−7,3%, −1,1%] |
| Líquido do gêmeo MCAR | −7,1% [−16,8%, +3,8%] |
| Só células de parceiro ausente | −4,8% [−10,2%, +0,8%]; líquido do gêmeo −10,7% [−20,7%, +0,4%] |
| Só células de parceiro observado | −8,0% [−13,3%, −2,4%]; no gêmeo −7,2% [−13,0%, −1,1%] |
| Sem `vicprice` e `nswprice` (as duas colunas de cauda pesada) | −9,4% [−13,6%, −5,0%]; líquido −10,8% [−14,8%, −6,7%] |
| Régua contra o HGB de um passe com indicadores | −2,8% [−6,3%, +0,8%] |
| Régua contra o B2 | −10,4% [−17,3%, −2,9%] |
| Pares por posição: régua contra o braço `null` | +0,8% [−5,4%, +7,5%] |

- **Pela letra da regra, a régua está à frente** (intervalo exclui zero). **O resultado não é robusto:** um segundo fluxo de sorteios da própria régua já inclui zero, e líquido do gêmeo também. A regra não previa a régua ser estocástica; devia ter pedido a média de vários fluxos.
- **Metade da vantagem não é do mecanismo.** O ganho nas células de parceiro observado é igual no gêmeo: é árvore contra Transformer numa tabela de 5.000 linhas, existe sem padrão nenhum para ler. Onde um estimador teria de mostrar serviço (parceiro ausente) o intervalo inclui zero.
- **Nas quatro colunas sem cauda pesada a régua ganha com folga** (−9,4%, −10,8% líquidos). `vicprice` e `nswprice` (curtose acima de 200 nas células pontuadas) carregam metade do erro quadrático e quase só ruído no contraste. O contraste também depende de `transfer`, uma das colunas com massa num valor.
- **Leitura:** existe uma diferença plausível a fechar entre o braço `null` e a rota publicada, de uns 3% a 5% no conjunto e talvez 10% nas células de parceiro ausente das colunas bem comportadas, mas 5 pares de dobra e uma realização da régua não a estabelecem. A etapa A fica **não resolvida**, não "Go".

**Etapa B.** Análogo, células de parceiro ausente, RMSE contra os dois tokens:

| Braço | `electricity`, pares dependentes | Sintética |
|---|---|---|
| Encadeado, 13 varreduras com sorteios, média de 10 | −7,1% | −12,1% |
| Encadeado, 13 varreduras, preenchimento pontual | +8,6% | +7,0% |
| Encadeado, 2 varreduras, uma leitura | −0,3% | −4,9% |
| Preenche uma vez com a previsão, treina uma vez (o braço que decide) | −0,1% | +7,6% |
| Preenche uma vez com um sorteio, treina uma vez | +2,1% | −4,6% |

- **Pela regra, o candidato "preenche uma vez, treina uma vez" não passa:** mantém zero do ganho numa tabela e piora na outra.
- **A inferência que eu ia tirar ("precisa de muitos passes") não se sustenta.** O braço falha porque preenche com a **previsão**, não porque preenche uma vez: treze varreduras com preenchimento pontual falham igual. Nas linhas de treino o valor previsto do parceiro foi feito com o alvo à vista e correlaciona 0,5 a 0,8 com ele; nas linhas lidas foi feito sem o alvo e correlaciona zero. O segundo estágio aprende uma inclinação inflada e erra o sinal.
- **Varreduras e média estavam confundidas:** só o encadeado de 13 promediava dez leituras. Um verificador rodou "preenche uma vez com 10 sorteios, treina uma vez na pilha, lê a média": na sintética (3.000 linhas) mantém cerca de 80% do ganho do encadeado (−9,1% contra −11,0%); na `electricity` a 3.000 linhas não decide.
- **O que fica:** o candidato de dois estágios só é viável com **sorteios**, vários, e leitura promediada. Num Transformer isso é sortear de novo o preenchimento a cada época (sem custo de treino) e ler em alguns passes. A versão com preenchimento pela previsão falha no análogo, nas duas tabelas e com um mecanismo que explica a falha. Nas células do piloto não há poder para dizer (`pilot/nsc_read_pilot-2s-*.txt`, 5 pares: nenhum braço HGB se separa das árvores de um passe).

**Consequência para a etapa C.** Nenhum dos dois candidatos (peso na loss; dois estágios com sorteios) foi eliminado, e a barra a bater não ficou estabelecida. Antes de escrever código de treino falta tornar a etapa A decisiva, sem código de modelo: um segundo sorteio das tabelas (22) com os dois braços reais, para 10 pares de dobra; e a régua como média de vários fluxos, ajustada nas mesmas 3.500 linhas do modelo real.

#### Etapa A com 10 pares: regra, escrita antes de rodar o sorteio 22 (2026-12-23)

- **O que roda:** as tabelas `elec5kp_nsc2p0_s22_60nan` e `elec5kp_nsc0p0_s22_60nan` (mesmas 5.000 linhas, mesmos pares dependentes, máscara do sorteio 22), com B2 e com o braço `null` coluna a coluna, seed de treino 22 (dobras novas). Os pares por posição não ganham segundo sorteio: não são a variante que decide.
- **Régua refeita nos dois sorteios:** o encadeado com indicadores como **média de 5 fluxos** de sorteios, ajustado nas **3.500 linhas de treino do modelo real** de cada dobra (as dobras e a validação saem do divisor do treino e são conferidas contra as verdades do ledger e contra a escala da dobra).
- **Contraste que decide:** régua contra o braço `null` coluna a coluna, colunas do mecanismo, variante com mecanismo, **10 pares** (2 sorteios × 5 dobras), intervalo de Nadeau–Bengio do `nsc_read.py`.
  - Intervalo exclui zero a favor da régua: a diferença está estabelecida nesta escala e vira a barra da etapa C.
  - Intervalo inclui zero, ou é contra: nesta escala a rota publicada não ganha dos dois tokens; **nenhum estimador novo se justifica por este teste** e o quick check termina.
- **Reportados ao lado, sem decidir:** o mesmo líquido do gêmeo, só nas células de parceiro ausente, e sem as duas colunas de cauda pesada; e a leitura dos dois tokens contra o B2 com 10 pares.
- **Sem terceiro sorteio**, qualquer que seja o desfecho. Continua sendo piloto local: não entra no portão do 5.5.

#### Resultado com 10 pares (2026-12-23, madrugada)

Rodaram as quatro células do sorteio 22 (B2 e braço `null`, mecanismo e gêmeo, cerca de 25 minutos cada na GPU local, MLflow desligado) e a régua de 5 fluxos nas 3.500 linhas de treino, nos dois sorteios. Leituras em `pilot/nsc_read_10pairs_*.txt`. Colunas do mecanismo, RMSE, intervalo de Nadeau–Bengio, 10 pares:

| Contraste | Com mecanismo | Gêmeo MCAR | Líquido do gêmeo |
|---|---|---|---|
| **Régua contra braço `null` (o que decide)** | **−7,2% [−10,1%, −4,2%]**, 10/10 dobras | −3,2% [−7,2%, +1,0%] | −4,1% [−10,0%, +2,2%] |
| Braço `null` contra B2 | −4,8% [−7,6%, −1,9%] | +2,6% [+0,7%, +4,5%] | −7,2% [−10,2%, −4,2%] |
| Régua contra B2 | −11,7% [−16,4%, −6,6%] | −0,7% [−4,4%, +3,2%] | −11,0% [−18,2%, −3,2%] |
| Régua contra árvores de um passe com indicadores (`pilot-b0t`) | −5,7% [−8,0%, −3,2%] | −3,5% [−5,2%, −1,7%] | −2,3% [−5,5%, +1,1%] |
| Árvores de um passe contra braço `null` | −1,6% [−3,8%, +0,6%] | +0,3% [−4,5%, +5,3%] | −1,9% [−7,3%, +3,8%] |

**Desfecho pela regra: o intervalo exclui zero a favor da régua; a diferença está estabelecida nesta escala.** Vale em cada sorteio sozinho (21: −8,0% [−11,6%, −4,3%]; 22, o único não visto quando a regra foi escrita: −6,3% [−10,5%, −1,9%]) e sem dar crédito à segunda repetição (fator 1/5 + 2/7, 4 gl: [−11,3%, −2,8%]). Só um intervalo t sobre as duas médias de sorteio (1 gl) inclui zero.

Reportados ao lado, como a regra pedia (calculados pelos verificadores; o `nsc_read.py` não tem essas duas leituras):
- **Líquido do gêmeo só nas células de parceiro ausente:** régua contra `null` −8,1% [−13,7%, −2,1%]; `null` contra B2 −7,0% [−10,2%, −3,7%]. Nas de parceiro observado: +3,6% [−3,0%, +10,5%] e −3,1% [−7,5%, +1,4%].
- **Sem `vicprice` e `nswprice`:** régua contra `null` −10,7% [−13,1%, −8,1%], líquido −7,4% [−10,3%, −4,5%].
- **Dois tokens contra o B2, 10 pares:** replicou no segundo sorteio (líquido −6,6% [−9,1%, −4,1%] no 22 sozinho). O custo sob MCAR agora exclui zero: **+2,6% [+0,7%, +4,5%]**, pior em 10/10 dobras, concentrado nas células de parceiro observado (+4,7% [+1,6%, +7,8%]).
- **Viés absoluto nas células de parceiro ausente** (unidade do ledger): B2 0,611; `null` 0,429; árvores de um passe 0,396; régua 0,269. No gêmeo todos ficam entre 0,05 e 0,07.

**Conferência independente** (quatro verificadores; scripts e saídas em `pilot/verify22/`):
- Todos os números acima saem dos ledgers sem o `nsc_read.py`. As 72.000 células pontuadas e suas verdades coincidem entre os braços e com a tabela completa.
- A régua foi recomputada nas 20 dobras e bate com o ledger a 3e-15. Teste de vazamento por intervenção, numa dobra e num fluxo (sorteio 22, dobra 3): trocar as verdades das lacunas por lixo, ou embaralhar as linhas de validação e de teste, não muda nenhuma previsão; alterar 50 linhas de treino muda. Nas outras dobras a ausência de vazamento se apoia na leitura do código e na recomputação exata.
- O fator de Nadeau–Bengio do `report.py` usa teste/treino 0,25; o treino real tem 3.500 linhas (500 vão para validação), e um verificador argumenta que o fator deveria ser 2/7. Move os limites em no máximo 0,4 ponto e não inverte nada aqui ([−10,2%, −4,0%] no contraste que decide). O valor é fixo no `report.py` do `origin` e vale para toda leitura de exploração; o `origin` resolveu no E246: 1/4 decide, 2/7 ao lado. Não mexi no leitor.

**O que os −7,2% contêm.** A regra decide num contraste que mistura quatro coisas, e só uma delas é o que um estimador novo no Transformer poderia fechar:

| Parcela | Com mecanismo | Também aparece no gêmeo? |
|---|---|---|
| Árvores contra Transformer, mesma informação (um passe contra `null`) | −1,6% [−3,8%, +0,6%] | não se separa de zero em nenhum dos dois |
| Média de modelos (bagging das árvores de um passe, 12 ajustes) | −0,6% | sim, −1,4% |
| Encadear (régua contra o bagging) | −5,1% [−6,9%, −3,3%] | sim, −2,1% [−3,6%, −0,6%] |
| Média de 5 fluxos contra 1 fluxo (dentro do encadeado) | −2,9% [−5,0%, −0,9%] | sim, e mais: −5,1% [−6,7%, −3,4%] |

- *(Corrigido em 2026-12-25: o viés não é evidência firme de um estimador melhor; ver a seção 0.)* **A parcela que só existe com o mecanismo aparece no viés:** régua menos árvores de um passe, células de parceiro ausente, −0,127 [−0,154, −0,101]. Um fluxo só tem o mesmo viés (0,276), então não é efeito de média.
- **Em RMSE a mesma parcela é marginal** (régua contra árvores de um passe, líquido do gêmeo): todas as células −2,3% [−5,5%, +1,1%]; parceiro ausente −4,6% [−8,8%, −0,3%], 10/10 dobras, mas o limite superior vai a −0,1% com o fator 2/7, os dois sorteios sozinhos incluem zero, e é uma entre dezenas de leituras laterais (−6,1% [−9,1%, −3,0%] sem as colunas de preço; MAE −5,0% [−8,4%, −1,4%]). Parceiro observado **+4,3% [−2,6%, +11,8%]** (MAE +6,9% [+1,2%, +12,9%]): o encadeado devolve ali o que ganha sob MCAR.
- **O RMSE agregado é frágil à agregação:** 36 das 36.000 células carregam 48% do erro quadrático do braço `null`, e `vicprice` sozinha 52%. A direção é robusta (aparar caudas leva o contraste a cerca de −10%); o tamanho não.
- **As células de parceiro ausente e de parceiro observado são dois efeitos diferentes** que por acaso dão o mesmo número (−7,2% e −7,3%): o primeiro é todo líquido do gêmeo, o segundo é todo genérico.

**O que o desfecho autoriza e o que não autoriza.**
- Autoriza: nesta subamostra de 5.000 linhas, com pares dependentes, 60% e slope 2,0, existe uma diferença entre a rota publicada e os dois tokens, e ela é a barra da etapa C.
- Não autoriza: (a) "a diferença é o mecanismo": ela é nas células de parceiro ausente (líquido −8,1% [−13,7%, −2,1%]) e não é nas de parceiro observado (+3,6% [−3,0%, +10,5%]); (b) "encadear é o que ganha" (parte é média de 50 ajustes por coluna, que o modelo real não tem); (c) qualquer coisa sobre a tabela inteira, pares por posição, outras taxas ou slopes; (d) qualquer coisa sobre o portão do 5.5; (e) a régua como teto: ela ainda deixa 0,27 de viés; (f) a régua em qualquer célula: onde a verdade é o valor repetido de `transfer` ou `vicprice` ela erra mais que os Transformers (RMSE 0,32 contra 0,20), em células que somam 0,3% do erro quadrático; (g) "dois tokens leem o padrão em todas as colunas": o ganho vem de `date`, `nswdemand` e `vicdemand`, e sem o par de demanda cai para −2,3% [−4,2%, −0,3%].
- Não é um teste limpo de uma vez só: é o segundo olhar da etapa A (o sorteio 21 já tinha sido lido com a régua de um fluxo: −5,3%, −3,5%, −4,3%), a régua foi redefinida antes de rodar o 22, e a anterioridade da regra só se apoia nos horários dos arquivos, porque o texto do 5.9 só foi commitado em `9218dec`, junto com o resultado. Pelo registro da sessão: regra às 00:01:22, primeiro treino às 00:01:58, de 2026-12-23 (GMT-3). As regras do 5.5, essas sim, estão em `15ed88e` (2026-12-22, 14:04), antes de qualquer piloto. Os dois sorteios também não são réplicas independentes da máscara: 77% das células pontuadas no 21 voltam a ser pontuadas no 22, contra 60% por acaso (o gêmeo).

**Os critérios da etapa C, como escritos, têm dois problemas** (vistos agora, antes de qualquer código):
1. **"No gêmeo, dentro de 1% do B2" já é violado pelo próprio braço `null`** (+2,6%, intervalo excluindo zero). Um candidato de dois tokens que seja inerte sob MCAR sai No-Go pela letra mesmo fechando a diferença inteira. Mantido como escrito, o critério só pode ser cumprido por um candidato de **token único** (peso D) ou por um de dois tokens que também elimine o custo. Isso coincide com o objetivo declarado (igual ou melhor que o B2), então **não afrouxo**; registro a consequência.
2. **"Fecha metade da diferença" interage com "não mexe nas células de parceiro observado".** A barra literal é o candidato contra o braço `null`, todas as células das colunas do mecanismo, variante com mecanismo, os mesmos 10 pares, ledger `pilot-chain5` congelado: razão logarítmica média ≤ −0,0373 (**−3,66%**), ou cerca de **−8,3% contra o B2**. Mas a régua ganha −7,3% nas células de parceiro observado, que o candidato não pode mexer: só 84% da diferença é alcançável, o que equivale a exigir −4,3% nas de parceiro ausente (59% do que a régua faz ali). A própria régua falharia no terceiro critério.

Esclarecimentos que proponho para a etapa C, **escritos depois de ver a etapa A e marcados como tal** (não mudam a barra nem as tolerâncias; só dizem contra o quê cada critério é medido):
- Barra: como acima, −3,66% contra o braço `null` (equivalente contra o B2 para um candidato de token único), sem exigência de intervalo, como escrito.
- Gêmeo: contra o B2, como escrito.
- Parceiro observado: medido contra o braço de base do candidato (B2 para token único, `null` para dois tokens), na variante com mecanismo; falha só se piorar com intervalo excluindo zero.
- Ao lado, sem decidir: líquido do gêmeo nas células de parceiro ausente e o viés absoluto ali (alvo de referência: 0,27 da régua, contra 0,43 do `null` e 0,61 do B2).
- Qualquer outra barra (líquida do gêmeo, só parceiro ausente, sem as colunas de preço, régua de um fluxo) seria escolhida depois de ver os números e fica de fora.

**Posição.**
- A etapa A deixou de ser "não resolvida": há espaço acima dos dois tokens, e ele é mais nítido no viés das células de parceiro ausente do que no RMSE agregado.
- O prêmio é menor do que −7,2% sugere. O que um estimador no Transformer pode fechar é da ordem de 2–3% de RMSE nas colunas do mecanismo (intervalo tocando zero), cerca de 5% nas células de parceiro ausente e 0,13 de viés. Toda a evidência de mesma classe vem de árvores; nada foi tentado no Transformer.
- O candidato coerente com os critérios é o **peso D em token único**, com três ressalvas:
  - **Inerte sob MCAR só na população.** Com propensões estimadas o peso é uma função ruidosa do próprio valor do alvo, e não uma constante: é o modo de falha do E65 (0/7/5 sob MCAR). No análogo ficou inerte nos gêmeos com o classificador regularizado e aparado; no Transformer não foi testado.
  - **A única evidência o põe na barra ou abaixo dela.** No análogo, nas células de parceiro ausente, o peso D fez −4,1% na `electricity` (58% do encadeado) e −3,4% na sintética (28%). A barra implica −4,3% ali.
  - Não é exato com mais de um par (5.8).
- **A ameaça ao artigo mudou de lugar:** neste mecanismo, a rota publicada com árvores fica 11,7% à frente do B2 e empata sob MCAR. Qualquer afirmação sobre MNAR sem autocensura precisa desse baseline no painel, e o que um estimador novo compraria é encostar nele, não passá-lo.
- A escala continua sendo a maior incerteza: 3.500 linhas de treino favorecem árvores; na tabela inteira (45 mil linhas) a parcela "árvores contra Transformer" pode mudar de sinal. Isso só se vê no servidor.

#### Como reproduzir os pilotos

- **Tabela:** `electricity_00nan.csv` (sha256 `a9cc4bfe…0341`), `.sample(5000, random_state=21).sort_index()`, gravada como `elec5k_00nan.csv` e `elec5kp_00nan.csv` (sha256 `293df1b4…256d`), com `datasets/categorical_columns/<base>.txt` contendo `day`.
- **Variantes:** `mnar_family.py nsc --bases elec5kp --pct 0.6 --slope {2,0} --seed {21,22} --pairs nswdemand:vicdemand date:transfer nswprice:vicprice`; `elec5k` sem `--pairs`, seed 21. Regeradas na revisão, saíram idênticas.
- **Treinos:** `pilot/pilot_cell.py`, de uma worktree de `explore/nsc-mnar` em `15ed88e` (código de treino igual ao de `499e774`; de lá até `6fd3ccd` o `origin` só mudou pontuação, baselines e o que fica gravado, não o modelo nem o ajuste), `configs/b2.json`, `TRIDENT_DATASETS_ROOT` apontando para as tabelas, RTX 3050, cerca de 25 minutos por célula. O braço `null` leva `DECODE_GAP_TOKEN="null" score_column_wise=true`. Nesta placa a rodada é determinística: o gêmeo do sorteio 21 treinou duas vezes e deu ledgers idênticos. Em outra placa o dropout muda.
- **Régua e árvores de um passe:** `pilot/ruler_averaged.py`, CPU.
- **Leituras:** `nsc_read.py pilot-chain5 --against pilot-null --read headline --against-read column_wise --root results/explore-pilots-2026-12-22/runs --data-root results/explore-pilots-2026-12-22/data`, e as irmãs. No Windows, com `PYTHONIOENCODING=utf-8`.
- **Onde estão:** 92 MB em `results/explore-pilots-2026-12-22/`, fora do git, só nesta máquina. Os hashes dos ledgers, inclusive o `pilot-chain5` congelado, estão em `pilot/ledgers.sha256`.

---

## 6. Onde investir, se esta linha fechar

> **Reescrita em 2026-12-25** com E239 a E271. A versão anterior recomendava a atenção entre linhas, que já estava encerrada (`feat/row-attention`, dois testes negativos).

- **O maior déficit medido é contra o TabPFN v3.5** (E270: +8,4% no Bloco 1, +4,6% em tabelas novas). As duas tentativas de baixar o MAE falharam: atenção entre linhas sem efeito, Huber troca MAE por `impute_score`.
- **Fidelidade distribucional:** guardar a época pelo `sw_score` nas células observadas escondidas melhora o `sw_score` em 12 de 24 variantes e não piora nenhuma (E248), com `impute_score` +0,3%; quase não move o B2 sob MAR e MNAR (E257). Quatro camadas lideram os escores distribucionais em duas tabelas grandes (E254); o E274 testa isso em tabelas novas. E269 avisa que esses escores ficam ao lado do `impute_score`, nunca no lugar.
- **Censura determinística:** o B2 perdeu no E261 e não se separou no E264. Corrigir depois do treino não funcionou; a nota do `origin` conclui que a próxima tentativa teria o mecanismo dentro do treino. É o TRIDENT-SM de 6-A, com os riscos que 6-A mediu, e contra um déficit ainda não replicado.
- **Onde esta linha fica:** o degrau `nsc` é obrigatório como avaliação e fraco como alvo de método. Nenhuma das frentes acima, sozinha, traz a novidade que um periódico Q1 pede.

---

## 6-A. Adendo (2026-12-22): a contraproposta TRIDENT-SM

Outra sessão propôs trocar o Caminho 1 por um modelo de seleção: cabeça gaussiana heteroscedástica, $p_\psi(M_{ij}=1\mid x)=\sigma(a_jx+b_j)$, lacunas reais contribuindo $-\log\int\sigma(a_jx+b_j)\,\mathcal N(x;\tilde\mu,\tilde\sigma^2)\,dx$ por Gauss–Hermite, e preenchimento por Bayes. A auditoria dela do Caminho 1 coincide com a das seções 2–3. O TRIDENT-SM é o elo (c) em forma de verossimilhança completa, isto é, o item que a seção 4.11 chama de único defensável. A matemática está correta. Três alegações não se sustentam como escritas.

Simulação (`audit/sm_check/sm.py`, `sm2.py`, com as saídas ao lado, refeitas em 2026-12-25): modelo linear-gaussiano com um covariável de contexto, $n=4000$, 60% ausente, 6–8 réplicas; mudança de RMSE nas lacunas contra OLS em observadas. **Não é o B2.** $\lambda_a$ na escala de média por célula.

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

**Posição (superada em 2026-12-22 pela troca de alvo; o TRIDENT-SM passa a ser sensibilidade, seção 5.7; e o passo (0) abaixo já rodou no `origin`, na forma do dial, e foi descartado):** se a linha continuar, o TRIDENT-SM substitui a Etapa 2 da seção 5 (mistura de vistas) como candidato, porque o teto é maior e é o item com novidade. Ele entra como modo opt-in com hipótese nomeada e curva de sensibilidade, nunca como padrão. A ordem de custo fica: (0) Etapa 0, mais uma emulação offline do SM nos ledgers do B2 (ajustar $(a_j,b_j)$ pela verossimilhança marginal com o $\hat\mu$ do B2 e o $\hat\sigma$ residual por coluna; conferir sinal em `probit`, zero em MCAR, e o que faz em `marf`); (1) `B2-Gauss` contra `B2`; (2) SM só se os dois passarem, com slope 2,0, pares `marf`/`marfctl`, viés com sinal e duas seeds.

## 7. Não verificado

- O controle `nsc` no B2 em escala: os números das seções 5.2 e 5.8 são de um análogo com HGB numa amostra de 15.000 linhas de `electricity` (uma ou duas máscaras, duas partições), e de dois pilotos locais do B2 real numa subamostra de 5.000 linhas, um sorteio cada, 5 pares de dobra. Nada rodou na tabela inteira, nas seeds 11 e 12, nem no servidor.
- O resultado com 10 pares do 5.9 vale para uma subamostra de 5.000 linhas, pares escolhidos depois de ver os pares por posição, um treino por braço e por sorteio (sem piso B2 contra B2), e dois sorteios cujas células pontuadas coincidem em 77%. A receita do encadeado (13 varreduras, 10 mantidas, 150 iterações) foi escolhida no análogo sobre a mesma tabela-base.
- A decomposição dos −7,2% (árvores, bagging, encadeamento, fluxos) é dos verificadores, com um controle de bagging de 12 ajustes; não foi refeita por mim.
- Os três candidatos do 5.8 (peso A, peso D, encadeado em dois estágios) no Transformer: nenhum foi implementado. O peso D e o peso A só rodaram no análogo com os pares dados; o encadeado só como HGB.
- Os pares dependentes da `electricity` foram escolhidos depois de ver o resultado dos pares por posição; `transfer`, `vicprice` e `vicdemand` têm 38,5% das linhas num valor só, o que pode inflar o efeito ali.
- A busca de trabalhos anteriores do 5.8: vários artigos lidos por resumo ou trecho; as citações de 2025 e 2026 (Phung, Xie, Yang, Shannon) não foram conferidas no original.
- O análogo em `mimic-sofa-donor` (a tabela não está neste checkout) e a escolha dos pares clínicos.
- Por que o braço de dois tokens piora em `kc2` no análogo: a explicação da seção 5.2 (pouco viés a corrigir, indicadores custam) é leitura minha dos números, sem teste.
- O caminho no servidor: o `cell.py` propriamente dito (os pilotos usaram uma cópia com outra raiz de saída e MLflow desligado), a `electricity` inteira, a receita de worktree do 5.4 (escrita lendo o código, nunca executada) e a `mimic-sofa-donor` (a correção do `round_trip` foi vista num substituto).
- As leituras novas da seção 0 (controle B2 + constante, painel com 10 pares, unidade comum): feitas na revisão, depois de ver os resultados, em células já lidas muitas vezes. Refiz as duas primeiras a partir dos scripts da revisão; a unidade comum e a versão com pesos de oráculo, não.
- As entradas E239 a E275 do `origin`: lidas no índice e, em E267, E269 e E270, no corpo. Os relatórios não foram abertos.
- A guarda `kc2` usa `z` bruto e sai com mecanismo mais fraco (AUC 0,69) que o do análogo com `--log` (0,85); o dano previsto ali pode não aparecer por isso.

- Transferência de qualquer número de brinquedo ou do análogo HGB para o B2: viés, teto, comportamento do portão e custo sob MCAR.
- Sobrevivência dos ledgers `nq-smoke-b2` e `b1-ple` nos servidores; existência dos arquivos `marf`, `marfctl`, `trand` e slope 2,0 no cluster.
- O que causa o imposto do `[NULL]` com forma casada sob MCAR, e o que causou a perda do E65 nos controles.
- Afirmações sobre artigos (Yang, Shannon, Li, DuETT, MISS, Marformer, MaskTab, AID-MAE): vêm das fichas da wiki e de busca; não foram relidas nos originais. Byrd & Lipton 2019 e Shimodaira 2000 são de memória.
- A resposta dos resultados da identificação quando as colunas-sombra também sofrem self-masking a 60% sob sorteio de contagem fixa.
