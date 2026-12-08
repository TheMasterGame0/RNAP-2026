# Seleção de classes de "aprendizado lento" no TADA (áudio)

Arquivos
- `main.tex`, `references.bib` — artigo (classe `IEEEtran`, modo `conference`, duas colunas, babel `brazilian`).
- `selection.py` — critérios de seleção (TADA-base por exemplo, C4, P1–P4, orçamento igualado). Só numpy/scikit-learn.
- `run_experiment.py` — dados, CNN, aumento, aquecimento, cenários C0–C8, avaliação (PyTorch/torchaudio).
- `analysis.py` — médias ± dp, Wilcoxon pareado com Holm, Jaccard.

Compilar o artigo: `latexmk -pdf main.tex` (precisa de `IEEEtran.cls/.bst`, `babel-portuges`, `algorithms`).
Rodar: `python run_experiment.py --config v0.02 --seeds 10 --out results.jsonl && python analysis.py results.jsonl`

Estado de verificação
- `main.tex` foi compilado só com uma classe de teste no lugar da `IEEEtran` (sem erros); confira no Overleaf.
- `selection.py` e `analysis.py` foram executados com dados sintéticos. `run_experiment.py` foi apenas compilado
  (sintaxe), não executado: o ambiente de redação não tinha PyTorch nem acesso à base.
