# 1. SciGlass and JARVIS-DFT

```bash
bash get_sciglass.sh sciglass_data          # SciGlass tables (ODbL)
python get_jarvis.py dft_3d.json            # 93,902 JARVIS-DFT 3D crystals
python sciglass_density.py sciglass_data    # glasses with a measured density
# match reduced compositions (ratio resolution 1/6) to JARVIS-DFT crystals,
# lowest formation energy per formula:
python match_jarvis.py sciglass_data dft_3d.json 1,2 6 sciglass_jarvis_matches.csv
python match_jarvis.py sciglass_data dft_3d.json 3,4 6 sciglass_jarvis_matches_34.csv
```

SciGlass lists 422,949 glasses, 98,824 with a measured density; the match
gives 352 compositions (`../data/sciglass_jarvis_matches*.csv`). The
experimental reference is the median of all SciGlass density entries of a
composition, with the interquartile range as its uncertainty.
