# Selvedge

A deterministic entry for [Beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). Given a population raster and a list of peaks, draw a connected railway that balances length, catchment, directness and resilience to a single break.

**53.8 on the public practice set.** All five networks passed the three service tests on my machine. The final cities remain unknown.

| Practice city | Track (km) | Population within 1 km | Mean detour | Track that can strand a counted peak | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 338.8 | 70.51% | 1.3634 | 2.54% | 36.7 |
| Madrid | 390.6 | 74.40% | 1.3938 | 2.18% | 55.0 |
| Seoul | 522.9 | 74.40% | 1.3973 | 0.89% | 47.5 |
| Vienna | 320.9 | 70.00% | 1.4534 | 15.47% | 52.7 |
| Warsaw | 324.1 | 54.00% | 1.3894 | 18.61% | 77.0 |

## Reproduce

Use a clean Python 3.12 environment. From the root of the linked kit, with this repository in a sibling directory, run

```sh
python -m pip install -r requirements.txt numba==0.61.2
python score.py --run ../selvedge-rail/entry.py
```

For the stripped input interface, `python entry.py city.json network.json` takes only `people` and `peaks`. There are no city lookups, learned parameters on disk, compiled caches or network calls. Each search uses a fixed seed and iteration budget. The implementation is single-process. Exact floating-point choices may differ across machines.

## How it works

1. **Offer a small number of meaningful routes.** Give every Delaunay edge, nearby pair and spanning-tree edge a straight path and 30 possible one-bend paths. Index which cells each path can serve within a conservative 999.3 m radius.
2. **Treat a corridor as one decision.** Each proposal opens, closes, bends or swaps a corridor. Maintain service counts per cell so that overlapping routes earn coverage only once. A low-link traversal measures exposed track. All-pairs shortest paths put a price on both network-wide and peak-weighted detours.
3. **Separate the backbone from the last kilometre.** A bend can bring several blocks into reach with a very small increase in route length. Move the line toward the nearest edge of a catchment disc, check its effect on detour, then add short terminal branches where necessary. Prune bends and redundant tails.
4. **Choose among six cost assumptions.** High density, the share of residents near the population centroid and total population set heuristic service budgets. Compare finished candidates on the same graph-level objective. No reference network or list of counted peaks is available to the optimizer.

## What can go wrong

The service targets are guesses. Thin urban corridors, outlying suburbs with few real stations, or an unusually extensive suburban railway can make them expensive or too modest. A short feeder earns credit in this model even where building a new junction would make no engineering sense. Crossings without a common node do not interchange. Geography, stations, schedules and construction costs are outside the model.

For an extra check I used the kit's city generator on Melbourne, Munich, Taipei and Toronto. The first Munich run exposed a coverage miss and informed the density heuristic. These are development checks. The revised run passed all three tests in all four places, but used more track than the reference in Taipei (111.5). None of the city files are included here.

Created by Qingyan Lab with OpenAI Codex (AI-generated implementation and write-up). The official kit supplies the scorer and practice data. Its [data credits](https://github.com/LordSecretive/beat-the-slime-mould/blob/867823f0b931eba8429a84e243f0974560872afa/README.md#data-and-licences) include WorldPop 2020 and © OpenStreetMap contributors.
