# How Often Will Two New Raters Reject the Majority Choice?

Unpack the software and derived data archives into the same empty directory. The software contains the programs, protocols and manuscript sources. The data archive contains aggregate diagnostics, fixed model outputs and a Gram matrix for checking the gradient calculations. No underlying text corpus, raw individual votes, trained adapter weights or Git history is included. The result of each policy is a distribution over its own selected population.

## Quick checks without downloading datasets

Use Python 3.12 and the packages pinned in requirements.txt. No model inference is needed.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 study/check_panels.py
python3 theory/check_panel_depth.py --check
python3 theory/check_exchangeable_two.py
python3 theory/exchangeable.py
python3 theory/check_frontier.py --out /tmp/frontier-check.json
python3 theory/curve_decoder.py
~~~

The three input counts are the numbers of original 5–0, 4–1 and 3–2 panels. Try the following example with full retention, exact identification, an intermediate conditional iid policy and an exchangeable policy.

~~~bash
python3 theory/forecast.py 600 300 100
python3 theory/forecast.py 600 300 100 --budget-pp 0
python3 theory/forecast.py 600 300 100 --joint-only
python3 theory/forecast.py 600 300 100 --budget-pp 0.25
python3 theory/forecast.py 600 300 100 --budget-pp 2 --exchangeable
~~~

With zero budget the forecast for Table 1 is the normalized vector (600, 120, 10). For joint objections alone the alternative rule uses the original counts, keeps 780 in expectation and predicts 10/780 joint objections. It does not estimate splits. The nonzero bounds apply to exact population frequencies. Empirical errors can exceed the printed bound.

## Evidence by claim

| Question | Files |
|---|---|
| Why does squaring the mean fail? | results/opposition.json and paper/opening_figure.py |
| Which forecasts were fixed in advance? | study/panel_protocol.md, results/wiki_predictions.json and results/wiki_audit.json |
| Can the forecast be recovered without the held-out values? | study/wiki_crosscheck.py and results/wiki_crosscheck.json |
| What happens after exact comment deduplication? | results/wiki_duplicates.json |
| What if the fitted model sees extra labels? | results/wiki_calibration.json |
| What changes with the sampling model or budget? | results/coverage_curve.json, results/opposition.json and results/curve_replay.json |
| What if we sample only one panel? | results/finite_two.json |
| Why keep any 3–2 panels? | results/threshold_two.json |
| How do the two policies compare across archives? | results/panel_transfer.json and results/full_panel.json |
| Can fitted mixtures or fixed-histogram midpoints do better? | results/mixture_replay.json, including all 51 mixture fits and 25/100-prompt batches |
| How sensitive are the comparisons to workers? | results/reddit_two_workers.json and results/operational_audit.json |
| What if a release should capture disputed labels? | results/operational_audit.json gives event coverage and the excluded population |
| What happens within score groups? | results/reddit_score_groups.json |
| Are there observable departures from exchangeability? | results/panel_diagnostic.json |
| Does filtering improve training? | downstream/README.md and results/dpo_traces.json |

See [the full replay guide](study/panel_results.md) for the public archive preparation, analysis driver, interpretation and data terms. The verification scripts distinguish internal consistency of frozen results from a full replay of the public data. The primary Wikipedia audit and subsequent checks used previously published ballots. All authoring stages used AI assistance as disclosed in the manuscript.

## Recompile

The submitted article uses the ACL review template. Both plots can be regenerated from aggregate data. The figures in the archive allow recompilation without regenerating them.

~~~bash
python3 paper/opening_figure.py
python3 paper/frontier.py
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper/main.tex
~~~

The final command writes paper/build/main.pdf. Additional code and outputs record exploratory checks and earlier single-person studies. They are included for reproducibility.
