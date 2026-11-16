# Publicação como artefato

As duas saídas do `build.py` estão publicadas como artefatos privados do claude.ai:

- Slides: https://claude.ai/artifact/HM7nDTsYTzdH2KkH8ogj6G (de `2026-11-15-reuniao-pesquisadores-slides.html`)
- Página longa: https://claude.ai/artifact/Xn9HtYiCQtt4JfUPfTBUMF (de `2026-11-15-reuniao-pesquisadores.html`)

Para republicar, rode o `build.py` e tire do arquivo gerado as linhas do esqueleto do documento, que o
artefato já fornece: `<!DOCTYPE html>`, `<html lang="pt-BR">`, `<meta charset="utf-8">`, a meta `viewport`
e `</html>`. Depois publique a cópia, passando o link acima como `url` para manter o mesmo endereço.

```bash
grep -v -E '^<!DOCTYPE html>$|^<html lang="pt-BR">$|^<meta charset="utf-8">$|^<meta name="viewport"|^</html>$' \
  docs/reports/2026-11-15-reuniao-pesquisadores-slides.html > reuniao-slides.html
```

Dentro do artefato, o Ctrl+P não gera o PDF 16:9; para o PDF, abra o arquivo local no navegador.

Histórico: `versions/slides-v7.html` e `versions/v4.html` são as versões publicadas em 2026-11-16.
