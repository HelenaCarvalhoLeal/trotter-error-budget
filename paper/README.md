# Paper: QP 2027 (ACM `sigconf`)


```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python make_assets.py      # numbers.tex, figures/*.pdf, tables/*.tex from quantum-compiler/results/*.csv
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`acmart.cls` and `ACM-Reference-Format.bst` are copies from `acmart-primary/`. Every number in the text is a macro of
`numbers.tex`; never type a result by hand. Authors and affiliations are set in `main.tex`.

## Reproducing the numbers

The paper's results come from `../quantum-compiler/experiments/` (see that README). After running them,
`make_assets.py` regenerates `numbers.tex`, `figures/` and `tables/`.
Build tools: any TeX Live with `acmart` dependencies (`libertine`, `newtx`, `hyperxmp`, `ncctools`, `totpages`, ...).
