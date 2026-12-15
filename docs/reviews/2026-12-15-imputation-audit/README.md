# Auditoria dos Experimentos e Decisões de Imputação no TRIDENT (E01–E235)

- **Data:** 2026-12-15
- **Escopo verificado:** `docs/EXPERIMENTATION_LOG.md`, `docs/TASKS.md`, `docs/BACKLOG.md`, `docs/adr/`, `docs/plans/2026-12-09-h-replication.md`, `docs/reports/2026-10-21-thesis-table-with-tabpfn.md`, `docs/reports/2026-10-22-results-consolidated.md`, `docs/reports/2026-11-15-reuniao-pesquisadores.html`, tickets selecionados (`imputation-protocol/`, `mimic/`), `datasets/hiperparams/`, `src/` e `scripts/experiments/`.
- **Referência de código:** branch `feat/imputation-task`, atualizado até o commit `1f0a013` (E235, 2026-12-15 18:41 GMT-3). Os números de linha citados correspondem a esse estado do repositório.
- **Objetivo desta revisão:** auditar a trajetória experimental sob a ótica de **pesquisa acadêmica para desenvolver um bom imputador tabular** (dissertação e artigo em periódico), identificando vulnerabilidades metodológicas, desvios de baixo retorno científico e oportunidades concretas de melhoria do modelo.

## Diagnóstico Executivo

O repositório apresenta um nível alto de rastreabilidade, versionamento e disciplina documental — além de honestidade ao registrar resultados negativos (como o fracasso do pré-treino na classificação com todos os rótulos em E87/E118 e os resultados inconclusivos de C1/C15).

Contudo, **o rigor processual (235 experimentos, 38 ADRs, dezenas de scripts de pré-registro e backfills de tags) mascarou decisões científicas e estratégicas ruins em três frentes**:

1. **Vulnerabilidades metodológicas de primeira ordem permaneceram abertas por centenas de experimentos:** vazamento de dados no pré-processamento (`C1`), manutenção de leituras oraculares (`K` e `KC`) como padrão de código e em comparações contra baselines implantáveis, hiperparâmetros sob medida por `(dataset, taxa)` que contaminaram o conjunto de confirmação (`E44`), e inferência estatística otimista (`t`-intervalo i.i.d. sem correção de Nadeau–Bengio).
2. **Desperdício massivo de tempo e GPU em desvios periféricos e retrabalho:** ~25+ experimentos no "híbrido com TabPFN/missForest", dias de GPU em E180/E225 sem antes fazer o diagnóstico por coluna do colapso do TabPFN em E176, e uma onda de ~20 experimentos de reexecução em `H` (E214–E235) causada por não ter trocado o padrão oracular antes (forçada apenas quando o pesquisador questionou *"Pq nao H, se ele é o 'entregável' válido do projeto?"* em 2026-12-09).
3. **Estagnação do imputador em si:** após 235 experimentos, a arquitetura padrão do TRIDENT em `src/` continua praticamente a mesma — um Transformer de 2 camadas com gargalo severo no FFN (`DIM_FEED=32` para `d_model=128`), `head_dim=8`, MLP numérico 1→16→128 sem embeddings modernos, 300 épocas de pré-treino que o próprio T28 provou serem apagadas pelo decode, e mascaramento de treino que desaba a ~2% das células em 80% de ausência. Quando testado em 12 tabelas OpenML inéditas (E197–E200, E216, E221) ou em utilidade clínica real na MIMIC-IV (E150), o imputador não demonstra generalização consistente.

## Estrutura da Revisão

| Arquivo | Tema | Foco Principal |
|---|---|---|
| [01-falhas-metodologicas.md](01-falhas-metodologicas.md) | **Item 1 · Falhas metodológicas graves** | Vazamento `C1`, oráculos `K`/`KC` vs `H`, JSONs por dataset/taxa e contaminação de `E44`, teste estatístico sem Nadeau–Bengio, patologia do `impute_score` a 80%. |
| [02-decisoes-experimentos-recentes.md](02-decisoes-experimentos-recentes.md) | **Item 2 · Auditoria dos experimentos recentes (E145–E235)** | Ralo do híbrido, `mimic-wide` (E176–E180/E225), onda de replicação `H` e estimador `K→H` (E214–E235), MI ad-hoc (E175/E179), ReMasker (E157–E161), sinais das tabelas OpenML e MIMIC-IV. |
| [03-estagnacao-do-imputador.md](03-estagnacao-do-imputador.md) | **Item 3 · Estagnação da arquitetura do imputador** | O que o código em `src/` realmente faz hoje e por que 235 experimentos quase não melhoraram o modelo central. |
| [04-plano-de-acao.md](04-plano-de-acao.md) | **Item 4 · Plano de correção de rota** | O que pausar agora, protocolo limpo "v2", diagnóstico de 10 minutos no `mimic-wide`, roadmap enxuto de melhorias arquiteturais e checklist de pontos para resposta do Claude. |

## O que esta revisão reconhece como acerto

Para que a discussão seja equilibrada e produtiva, vale deixar explícito o que **não** precisa ser descartado:

- Versionamento estrito de tickets, ADRs, hashes e logs (`docs/EXPERIMENTATION_LOG.md`), permitindo auditar cada número sem reconstrução manual.
- Testes unitários + verificação estrita de tipos (`mypy --strict`) cobrindo flags, caminhos de código e invariantes.
- Honestidade científica ao documentar refutações (ex.: pré-treino na classificação E87/E118, perda de terreno nas tabelas inéditas E197/E216, falhas de cobertura em MI E175/E179, falha de `sw_weight` em E223 e Huber em E214).
- Correção do bug do código de referência do ReMasker em E158 após detecção em E157.
