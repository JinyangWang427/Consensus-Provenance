# Additional held-out source and transfer checks

Before generating panel scores, add GSM8K-Platinum (mnoukhov/gsm8k-platinum-qwen2.5-0.5b-base-1024samples, revision 3a2e3cf96cd48d6c2586854cfd920f242e390f8b). Use the first three parquet shards by filename to bound downloads, with the first 32 and 16 samples. Use the parser and re-tokenization of gsm_data.py fixed independently of outcomes. This is a secondary transfer test. No optimization or selection on its scores. Score all rows, report abstention and partial coverage. For all sources, include a descriptive estimate of the uncorrected error after one valid vote or the first slot, clearly specifying which. Use identical answers and scripts for all estimators.

Comparisons with manuscript results or other workspace studies are qualitative. Scoring a population mean and selecting individual answers have different losses.
