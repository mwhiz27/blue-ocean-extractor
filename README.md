# Blue Ocean Attribute Extractor: pro golf tours

Builds a Strategy Canvas for PGA TOUR, LIV Golf, DP World Tour, LPGA and TGL from fan language rather than analyst opinion.

**Live tool:** https://mwhiz27.github.io/blue-ocean-extractor/

| Step | File | What it does |
|---|---|---|
| Collect | `fetch.py` | r/golf comments per tour (Arctic Shift archive, 12-month window, ≤100/tour/month) and App Store reviews of each tour's app |
| Discover | `analyze.py terms` | ranks every word/phrase in tour-assigned sentences → `data/terms.json` |
| Code | `codebook.json` | groups discovered terms into attributes; inclusion test: ≥100 mentions, ≥4 tours |
| Score | `analyze.py score` | clause-level VADER sentiment (`data/vader_lexicon.txt`, golf overrides in `domain_neutral.json`) → score = 1 + 4·(pos + m·p₀)/(pos + neg + m) |
| Publish | `build.py` | embeds every coded sentence in `dist/index.html`; the page recomputes all scores in the browser |

Validation: `data/validation_sample.json` holds 60 random clauses, hand-labelled blind and compared with VADER.

```
python3 fetch.py && python3 analyze.py terms && python3 analyze.py score && python3 build.py
```
