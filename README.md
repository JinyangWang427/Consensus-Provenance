# Forecasting agreement with the next human rater

Research manuscript and reproducible experiments for an ACL main-conference submission. The target is the probability that a future rater supports the majority of an odd panel, averaged across a batch of items. The paper includes the identification argument, an independently checked sharp lower bound, a test on workers excluded globally from the source pool, and a population-shift failure. No submission has been made.

- [English manuscript](paper/manuscript.pdf) and [LaTeX source](paper/main.tex)
- [Frozen study protocol](study/protocol.md), [source-only forecasts](results/sealed_forecasts.json), [external audit](results/audit.json), [worker partitions and audit budgets](results/robustness.json), and [theory certificates](results/theory.json), [crossed-worker sensitivity](results/external_workers.json) and [truthful randomized encoding](results/one_bit.json)
- [Earlier pilot report in Chinese](confirmation/validation.pdf), [original panel experiment](confirmation/panel_size_results.json), and [negative 7B primary gate](confirmation/model_gate_results.json)
- [Fresh single-card fixed-judge test on Reddit](results/reddit_judges.json) and [its frozen protocol](study/judge_protocol.md)
- [Independent human study design](prospective/README.md) and [blinded packet hashes](results/prospective_manifest.json). No fresh human responses have been collected.

## Results

For an exact histogram of the 5:0, 4:1, and 3:2 splits, the sharp worst-case population error for the specified same-population estimand is 3/512. The assumption is independent and identically distributed binary voters conditional on each item. Item preferences can vary arbitrarily. The finite-batch estimator has sampling error in addition to this identification radius.

The locked Reddit worker split produced a forecast of 78.95% and observed 78.01% agreement in 1,051 answer pairs from 243 held-out prompts. The signed error was +0.94 percentage points (95% paired prompt bootstrap −0.81 to +2.58). Ordinary leave-one-out was closer on this split. With prompts and target workers reweighted jointly, the sensitivity interval was −1.50 to +3.31 points, crossing the three-point equivalence margin. In SummEval, crowd ratings forecast 83.65% support while separately collected expert ratings yielded 57.86%. All five-voter cohorts, including sparse data and failures, are in the audit JSON.

## Reproduce

Use Python 3.12. The CPU study was tested with NumPy 1.26.4, SciPy 1.11.3, PyArrow 24.0.0, requests and Matplotlib 3.10.9. The command verifies and caches source files from immutable URLs, constructs separate source and audit inputs, and compares regeneration against the committed result JSONs. SummEval uses a content-addressed SHA-256 check on the authors' download URL. The code never displays dialog texts during this analysis. All paper statistics, including the Reddit fixed-judge test, can be regenerated from the bundled frozen scores on CPU.

```bash
python study/run.py --data data/public --out data/reproduction
python paper/figures.py
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The independent enumeration checks and linear-program certificates can also be run alone with `python theory/check.py --out /tmp/consensus-theory.json`. The prior single-device model study can be replayed from frozen scores with `python confirmation/reproduce.py --out data/pilot-reproduction`. To regenerate the later judge-choice diagnostic, use `python confirmation/judge_choice.py --coval data/public/coval.jsonl --infinity data/public/infinity.parquet --scores confirmation --output data/judge-choice.json`. Weight and dataset revisions are recorded in [the pilot manifest](confirmation/manifest.json). The new Reddit inference scored all 1,051 eligible comparison pairs with both Qwen and Skywork on one accelerator. To regenerate these margins run study/reddit_judges.py with the pinned snapshots (see --help) and a new output path for each judge. Repeating either text inference requires one accelerator.

## Study record

The initial protocol and original pilot were committed at `3745d83`. The original forecast input contained both pooled summaries for the finite-pool tests and separate rows for disjoint-worker source pools. The standalone [restricted forecaster](study/restricted_forecast.py) rejects any pooled record. Its [outputs](results/restricted_forecast.json) reproduce every disjoint-cohort analytic prediction without the pooled rows or audit file. This is computational separation on archival data. The new corpus-level forecasts were committed at `0f1c3ed` before the reserved-worker outcome file was evaluated. Hypothesis generation had used CoVal and INFINITY. The confirmatory Reddit results use previously unexamined preference-pair votes. The local commit sequence provides a reproducible audit trail, not third-party timestamped preregistration. The 200 worker assignments and fixed-budget audit are secondary sensitivity analyses.

The human packet is generated into the local ignored `data/prospective/` directory. Only `tasks.jsonl` belongs in a rater-facing system; `admin.json` carries the hidden targets, strata and predictions. Public versions of the data used by this project remain governed by their original terms. We keep raw responses, model weights, and participant-level files out of the repository. The ACL formatting files are from acl-org/acl-style-files, revision `d5adc823ff0f80f98c80405ca0ab66c68e684409`.
