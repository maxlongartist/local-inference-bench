# Local inference on an RTX 4060 Laptop GPU

How much short-request throughput did a lower host-memory configuration give up? In this small experiment, median decode speed went from **70.95 to 68.00 tokens/s**. Both configurations retrieved a single identifier in a 32,345-token prompt.

| Configuration | Short requests | Median decode (tokens/s) | Median elapsed (s) |
| --- | ---: | ---: | ---: |
| Default, pooled across two runs | 6 | 70.95 | 2.445 |
| Lower host memory | 3 | 68.00 | 2.670 |

Run `python3 analyze.py` to see each run separately and `python3 -m unittest -v` to check the aggregation. Python 3.10+ is sufficient. The [22 request measurements](measurements.csv) contain timings, token counts, memory samples and recall outcomes.

## Experiment

I ran the same SC117 Qwen4 IQ3_XXS weights in Strata on Windows with the CUDA 13 Q4 Lite engine. The order was default, lower host memory, default. The CSV labels the middle run “tuned”. The default used a 640 MiB GPU reserve and 4,096-token prefill chunks. The alternative used a 768 MiB reserve and automatic chunk sizing. The profiles also differed in how the n-gram table was loaded.

At temperature zero, each run began with a warm-up. The summary includes only the three short requests per run with 588 prompt tokens, zero cached tokens and 128 generated tokens. Decode rates come from the engine. Elapsed time includes the local HTTP request.

## Interpretation

The short-request comparison favors the default in these samples. Multiple settings changed together, so the effect of one setting cannot be isolated. The long prompt used repeated text and one identifier near the beginning. There was only one maximum-length trial per profile. Blank recall cells correspond to coding probes, which were timed without grading correctness.

The scripts reproduce the analysis of recorded measurements. Model weights, raw prompts, machine logs and the inference runtime are excluded.
