# Costs

Every GPU hour and dollar we spend. Start with the [README](../README.md).

## Spent

| Milestone | GPU | Hours | $ | Result |
| --- | --- | --- | --- | --- |
| M1 compressor + generator | own RTX 4070 | ~99 | ~5 (power) | Gen. PPL 18.40 +- 0.32 |
| M2 compressor, 30,000 updates | one RTX 5090, vast.ai | 6.3 (8.2 billed) | 5.42 | - |
| M2 generator, 15,000 updates x 2,048 windows | one RTX 5090, vast.ai | ~23 | ~8.80 | valid CE 2.0200 (EMA), Gen. PPL 19.8 +- 0.3 (temp 0.8, top-p 0.9) |
| M2 generator, runs lost to interrupted machines | cheap interruptible GPUs, vast.ai | ~10 | ~5.90 | - |
| M2 continuation, 10,000 updates | one RTX 5090, vast.ai | ~25 | ~9.50 | continuation CE 1.60 (15k generator: 2.11); MultiPL-E Ruby pass@1 0.0 % (HumanEval) and 0.01 % (MBPP), temp 0.2 |
| M2.1 fine-tune, 5,000 updates x 1,024 pairs (function, repair, continuation) | one RTX 5080, vast.ai | ~11 | ~2.50 | MultiPL-E Ruby syntax errors, temp 0.2: HumanEval 64 % (51 % with the repair loop), MBPP 68 % (53 %); problems solved about 0 |
| Tests and benchmarks | various, vast.ai | - | ~2.70 | - |
| **Total** | | | **~39.50** | |

- vast.ai bills per machine and day. The M2 split by run is matched by date, so it is approximate.
- Interrupted machines are cheaper per hour, but we lost about $6 of runs to them. Now we train on-demand.
- M2.1 scoring ran on a Mac (Apple M5), no GPU rental.
- Gen. PPL judges differ: M1 uses GPT-2 large (upstream `evaluate.py`), M2 uses Ternary Bonsai 2.5 27B.
  Do not compare M1 and M2 numbers. Real Ruby scores 7.12 +- 0.09 on the M2 judge.

## Planned

| Milestone | Model | Data | GPU | Hours | $ |
| --- | --- | --- | --- | --- | --- |
| M3a | 300M params | 6B public tokens | one RTX 5090 | ~120 | ~60 |
| M3 | 0.7B params (0.5-1B) | ~20B public tokens | one RTX 5090 | ~1,060 | ~530 |
| M3, other option | 0.7B params (0.5-1B) | ~20B public tokens | one H100 | ~350 | ~750 |
| M4 | 2-3B params | ~50B tokens | - | - | ~4,000-5,000 (rough) |

- Planned costs use $0.50/h for an RTX 5090 (what a verified on-demand one usually costs on vast.ai, December 2026) and $2.16/h for an H100. Prices move.
