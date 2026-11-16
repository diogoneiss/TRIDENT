# Beamer port of the 2026-11-15 deck: conventions

Source of truth for text and numbers: `../slides.template.html` (the HTML deck, fact-checked on 2026-11-16).
The port changes the medium, not the content.

## Layout of this folder

- `deck.tex`: driver (16:9, 11pt, theme Plex). `notas.tex`: same deck, speaker notes on a second screen.
- `beamerthemePlex.sty`: the theme the user chose. `preambulo.tex`: palette, Unicode, helpers, title metadata.
- `secoes/a-abertura-classificacao.tex`: HTML slides 1–8. `secoes/b-avaliacao-mcar.tex`: slides 9–17.
  `secoes/c-fora-mcar-fim.tex`: slides 18–27.
- `gerar.py`: reads `../extracts/*.json` and writes `gerado/figuras.tex` (every data figure). `stubs.tex`: placeholders
  with the same signatures, for compiling a section before the figures exist.

## Build

```bash
uv run --no-project --python 3.11 python gerar.py
D:/Programas/miktex/miktex/bin/x64/pdflatex.exe -interaction=nonstopmode -halt-on-error deck.tex   # twice
D:/Programas/miktex/miktex/bin/x64/pdftoppm.exe -png -r 110 deck.pdf png/p
```

Write TeX files with an editor or the Write/Edit tools, never through shell heredocs or `sed`: the shell
layer in this environment can collapse `\\` into `\`.

## Slide rules

- One HTML `<section class="slide">` = one Beamer frame, in the same order. 27 frames, no section dividers.
- `\section{<data-sec>}` when the HTML `data-sec` changes (it feeds the footline). `\sobretitulo{<eyebrow>}`
  right before every frame, with the HTML eyebrow text (it feeds the small line above the title).
- Text verbatim from the HTML, in Portuguese: `<b>` → `\textbf`, `<i>` → `\emph`, `<code>` → `\code`. Same
  numbers, same signs (`−` may stay as the Unicode minus), same experiment ids. Do not add, drop or reword content.
- Speaker notes: every `<aside class="notes">` becomes `\note{...}` inside its frame, complete, paragraphs
  separated by `\par`.
- HTML classes: `.note.claim` → `\destaque{}`; plain `.note` → `\nota{}`; `.src` → `\fonte{}`;
  `figcaption` → `\legenda{}`; `ul.points` → `itemize`; `ol.statement` / `ol.points` → `enumerate`;
  `.sm` → `\small` for that list; `.cols` → `columns` with the HTML's proportions; `.formula` → display math.
- Example tables (`.tablewrap.ex`): booktabs, `\lacuna` for a hidden cell, `\escolhido` before a highlighted row,
  `\vmelhor` / `\vequiv` / `\vsemdif` / `\vpior` for verdict words, caption via `\legenda{}` under the table.
- Smallest sizes: body `\footnotesize`, captions and source lines `\scriptsize`. No `shrink` frame option.
  Fit by trimming spacing, column widths and the figure size arguments, never by cutting text.
- Vocabulary: the model is always "o TRIDENT"; verdicts are melhor / sem diferença / equivalente / pior; no
  internal names (barra, tmatch, fork, `_20nan`); GBDT, XGBoost and CatBoost never appear. Light background only.

## Data figures (gerado/figuras.tex)

Every figure is a command drawn to fit the box it is given, with fixed font sizes (labels `\scriptsize` or
larger) and its own legend where the HTML has one. Text width is 142 mm; a full-width figure usually gets
3–5 cm of height.

| Command | HTML slide | Data (extract table ids) |
|---|---|---|
| `\figClsPretrain{w}{h}` | 4 | `cls_pretrain_e87`, `cls_pretrain_e118` |
| `\figPipeline{w}{h}` | 8 | static diagram |
| `\figMecanismos{w}{h}` | 12 | generator formulas Φ(λz), σ(1,5s) |
| `\tabDatasets` | 9 | `datasets_tese` |
| `\figVereditos{w}{h}` | 16 | `tallies_by_set` |
| `\figVereditosTabpfn{w}{h}` | 17 | `tallies_by_set` |
| `\figHibrido{w}{h}` | 21 | `e174_per_variant` (two verdict grids) |
| `\figMimic{w}{h}` | 23 | `e148_primary`, `e149_primary`, `mimic_wide_e176_e177` |
