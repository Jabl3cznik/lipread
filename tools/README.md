# Tools

Command-line tools for personal tuning and research. Run them from the repository root with the project environment active.

| Tool | Purpose |
| --- | --- |
| [`personalize.py`](personalize.py) | Tune the model to one person: `prepare`, `train`, `auto`, `daily`, `evaluate`, `shrink` |
| [`word_prompts.py`](word_prompts.py) | Turn a word list into a shuffled recording script for `--record` |
| [`tune_lm.py`](tune_lm.py) | Tune the language model on a text corpus (research) |
| [`eval_utils.py`](eval_utils.py) | Text normalization and word error rate helpers |
| [`bench/`](bench) | Benchmark and experiment scripts |

Usage is described in [docs/personalization.md](../docs/personalization.md). Each script's `--help` and docstring list its arguments.

## Benchmark scripts

`bench/` holds the scripts behind [docs/benchmarks.md](../docs/benchmarks.md). They are research code: each one answers one question, reads clips and caches from `data/`, and writes results to `data/bench/`. Most need the downloaded models and the public datasets listed in the benchmarks. The commands for each experiment are under [Re-running the tests](../docs/benchmarks.md#re-running-the-tests). Shared helpers are in [`bench/lib.py`](bench/lib.py).
