# Transfer to new conversational preference data

Locked before reading preferred responses. Topology alone was inspected. The Community Alignment archive has 2,694 exact four-response menus with at least five source workers and one reserved worker under the specified split, including 602 English menus. No exact two-response menu clears that screen. In the pinned PRISM release, no first-turn response pair or complete menu has six distinct users on the same prompt. The English Community Alignment cohort is primary. French, Hindi, Italian and Portuguese are reported separately regardless of result.

## Unit and estimand

Use the first turn only, the original language code, nonblank prompt, a nonempty worker ID, and four nonblank, byte-distinct answer texts. Group by language, exact prompt and the sorted tuple of exact answers. Drop all repeat exposures of one worker to one menu. Define H(parts) as SHA-256 of a compact UTF-8 JSON array, with non-ASCII characters unescaped. The menu ID is H(lang,prompt,sorted_answers). Sort its answer texts by H("community-focal-v1",menu_id,text) and take the first two. The first is A, the second B. A valid recorded first choice reveals a binary direction only when it equals A or B. Other first choices and unparseable choices contribute no binary vote. Report their counts. Do not infer a preference between two unchosen responses.

Globally reserve IDs with int(H("external-chat-workers-v1",str(id))[:16],16) modulo 3 equal to zero. No worker can contribute to both roles in any language. An evaluation menu needs five distinct decisive source workers and at least one decisive reserved worker. Target roster membership can be used to establish eligibility but the target A/B direction file stays sealed until all forecasts are committed. The target is outside support for the five-person source majority among respondents choosing a focal response from the original four. The source panel is sampled without replacement from those choosing a focal response. Each prompt gets equal weight, and eligible menus share that weight equally. Results condition on the eligible archive and the realized global worker split.

## Frozen forecasts and tests

The fit prompt fold is int(H("community-fit-v1",lang,prompt)[:16],16) modulo 5 equal to zero. All remaining prompts are test. Per language fit a symmetric beta-binomial prior from equally weighted fit prompts on source margins only, requiring five decisive source voters and no target minimum. Test no rule on its fit prompts. Use the existing five-person rule and integrate every possible five-person panel and retention coin exactly. For minority counts 0, 1, 2, retention probabilities are 1, 1, 2/5. On the same retained panels forecast with the hidden ballot (1, 4/5, 0), raw share (1, 4/5, 3/5), ordinary leave-one-out with random ties (1, 4/5, 3/10), and the fitted beta-binomial. Seal coverage, all forecasts, cohort counts and hashes of source and eligibility packets before reading target directions. Use the supplied repository defaults for fitting.

The English primary endpoint is hidden-ballot forecast minus observed conditional outside support. Equivalence requires both entire 95% intervals to fall strictly within −0.03 to +0.03. Use 3,000 paired prompt bootstraps (seed 493702) and the existing 3,000 crossed prompt/target-worker exponential-weight replicates (seed 973511); both condition on the observed source votes. Each test needs at least two prompts for uncertainty. Report absolute levels, signed differences and coverage for every language, including failures. No baseline-superiority gate or multiplicity-adjusted secondary claim. Describe sensitivity to unobserved pair directions with worst-case bounds conditional on the same realized source panel and retained menus: give every out-of-pair target voter either direction while retaining all observed focal choices. This is a range under an assumed stable latent pair preference for focal choosers, not data from a forced binary experiment. No new ratings, LLM calls or fine-tuning.

## Source revisions

Community Alignment source revision 97343c7f6399fcbea430ed0f37c1768281a78d56; parquet conversion 4d21f8db61c857e7d3aab33cbc3c6caf14a12df6. Shard SHA-256 hashes in filename order:

    82fbaba1939bb37dfbbfdc5089ce951c7d699e9de4256880a5982c4adbf8b7d6
    c313814a4d19c5be26bfb9465cbc6c2ab63f0cfca1734c0413beb2f3f9b231cf
    c9e823ed83e02830b98651fee8126571e1e3fb961277d6081f22c3c3b7670101

PRISM metadata screen revision 18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6. Search was based on rater and text multiplicity only. This repository has no earlier Community Alignment outcome analysis.
