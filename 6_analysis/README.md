# 6. Figures and tables

Every script reads `../data/` and writes `../figures/` (or `../tables/`):

```bash
python plot_parity.py      # Fig. 2
python fig1_workflow.py    # Fig. 1 (run after the others: reads their stats)
python fig4_database.py    # Fig. 3
python fig6_showcase.py    # Fig. 4
python fig3_structure.py   # Fig. S1
python fig5_generative.py  # Fig. S2
python toc_graphic.py      # TOC graphic
python make_tables.py      # Tables S1-S6
python fig_uff_bar.py      # all universal force fields
```

`figstyle.py` holds the shared colours and helpers.
