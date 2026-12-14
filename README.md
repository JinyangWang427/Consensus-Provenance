<p align="center"><img src="docs/mark.svg" alt="" width="56"></p>

<h1 align="center">When Does Early Stopping Distort a Language Model’s Voting Score?</h1>

<p align="center">
  <a href="maj/paper/main.pdf"><strong>Paper</strong></a> &nbsp; · &nbsp;
  <a href="maj/paper/">LaTeX</a> &nbsp; · &nbsp;
  <a href="https://jinyangwang427.github.io/Consensus-Provenance/">Interactive figure</a> &nbsp; · &nbsp;
  <a href="maj/REPRODUCE.md">Reproduce</a> &nbsp; · &nbsp;
  <a href="results/maj/">Results</a> &nbsp; · &nbsp;
  <a href="maj/README.md">中文</a>
</p>

<p align="center"><a href="https://github.com/JinyangWang427/Consensus-Provenance/actions/workflows/verify.yml"><img alt="Archive checks" src="https://github.com/JinyangWang427/Consensus-Provenance/actions/workflows/verify.yml/badge.svg"></a></p>

**Research draft.** A 500-question benchmark with 32 votes per question can require 16,000 generations. If a few votes already agree, can an evaluator stop there and still estimate the full benchmark score?

Our evaluator keeps every early decision. On a question that reaches all 32 votes, it computes how often a different reveal order of those votes would have caused a mistake. Adjusting just those completed questions can remove bias from the benchmark mean. The correction also adds variance. The paper explains when one outweighs the other.

![Adjusted versus raw benchmark RMSE at identical reads on PRICE, SuperGPQA and 30-question math contests](docs/paired.png)

| Frozen 16/32 rule | Questions per group | Generation tokens saved | Raw RMSE | Adjusted RMSE | Lower error |
|---|---:|---:|---:|---:|---:|
| PRICE, MATH | 500 | 59.46% | 0.616 | 0.431 | 47/48 |
| Scorio Lite, SuperGPQA | 500 | 66.94% | 0.616 | 0.660 | 9/56 |
| Scorio Trace, four contests | 30 | 61.12% | 1.701 | 1.823 | 22/160 |
| DeepScaleR, Qwen3-4B-Base | 500 | 44.63% | 0.713 | 0.545 | 15/15 |
| NQ-Open and SQuAD, two models | 1,500 | 55.73% | 0.372 | 0.245 | 4/4 |

RMSE is in percentage points, conditional on fixed answer pools and independent random reveal orders. Multiple configurations and blocks share questions. These are expected token savings in replay. Costs depend on batching and do not measure serving speed. The fixed rule uses automatic prefix grades. We chose the [four-vote alternative](maj/holdout_cal.md) after seeing SuperGPQA.

**New short-answer experiments.** We collected 288,000 completions with Qwen2.5-0.5B-Instruct and SmolLM2-1.7B-Instruct. The first six groups of 500 questions include OpenBookQA. Each adjusted rule passes our joint threshold in only three. On the disjoint follow-up, the original 16/32 rule passes all four groups of 1,500 but only six of the twelve subgroups of 500. Two forecasts of whether correction helps tie a constant prediction. See the [complete results](maj/fresh_qa.md), [fitted adaptive audits](maj/fresh_adaptive.md) and [mathematics transfer checks](maj/novel_archive.md).

## Quick start

Check all headline summaries from the saved records with Python 3.12 and its standard library.

~~~bash
python3 -B -m maj.verify_paper
~~~

For a small runnable example, install the [study dependencies](maj/requirements.txt) and run the streaming tests. The [full guide](maj/REPRODUCE.md) covers rebuilding each experiment, fetching the public inputs, audited versions, licensing and calibration costs.

~~~bash
python3 -m pip install -r maj/requirements.txt
python3 -B -m unittest maj.test_stream_validation
python3 -B -m maj.vote_demo
~~~

## What to examine

| Question | Evidence |
|---|---|
| Where does the theory extend earlier work? | [Literature and counterexamples](maj/related_audit.md) · [Worst-case cost bounds](maj/paper/bounds.tex) |
| How were the new answers checked? | [Generation](maj/fresh_native.md) · [Independent counting](maj/fresh_review.md) · [Same-cost controls](maj/fresh_controls.md) · [Repeated archive files](maj/asc_transfer.md) |
| Can early scores be left intact? | [Proof](maj/screen.md) · [Streaming implementation](maj/screen.py) · [Worst cases](results/maj/worst.json) |
| Does the result survive different parsers? | [PRICE](maj/parser_price.md) · [GSM8K-Platinum](maj/parser_audit.md) · [OLMo archive](maj/olmo_audit.md) |
| Are there strong statistical baselines? | [PPAT and LURE](maj/ppat.md) · [GLIDE and adaptive audits](maj/cost_opt.md) · [SuperGPQA controls](maj/cost_opt_lite.md) |
| What was fixed before testing? | [PRICE plan](maj/price_protocol.md) · [External plan](maj/holdout_protocol.md) · [Outcomes](maj/holdout.md) |
| What happens on a single run? | [Error tails](results/maj/price_risk.json) · [Risk diagnostic](maj/gain.py) · [Batch overshoot](maj/price_batch.md) |

The [project page](docs/index.html) also runs locally. Open it in a browser or serve the directory with `python3 -m http.server --directory docs`. The curves average squared errors over uniform subsets and therefore differ slightly from the fixed groups above. Regenerate the inputs with `python3 -B -m maj.site_data`.

## Research lineage

The earlier study on human preferences has a [separate guide](HUMAN_VOTES.md), [manuscript](paper/manuscript.pdf) and [evidence archive](paper/all_evidence.pdf). It studies disagreement among human voters. The current language model evaluation study lives in [maj](maj/) and [results/maj](results/maj/).
