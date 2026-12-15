# Changes from Chaplin

Lipread started from [Chaplin](https://github.com/amanvirparhar/chaplin), a real-time lip-reading demo by Amanvir Parhar, at the revision recorded in [`third_party/CHAPLIN_COMMIT`](../third_party/CHAPLIN_COMMIT). This page lists what changed and why. "Before" is Chaplin, or an earlier Lipread version where a feature did not exist in Chaplin. The measurements come from the experiments in [benchmarks.md](benchmarks.md). WER is the share of words read wrong.

## Recording and input

| Before | Now |
| --- | --- |
| The newest torch, torchvision, av and mediapipe releases break it | Versions are pinned in `requirements.txt` |
| Records at 213×160 pixels with heavy JPEG compression | Records at full camera resolution |
| Records at 16 fps, but the model expects 25 fps, so speech looks 1.5 times faster | Every clip is re-timed to exactly 25 fps; video files at 30 fps are re-timed too (12.2% → 11.0% WER) |
| No help with lighting or camera position | Live check for darkness, distance, a turned face and a camera that is too low or too high |
| Faces seen from the side read badly (45 degrees: 56% WER) | Faces turned 25 degrees or more are turned back to the front (35% WER) |
| The Alt hotkey opens the menu bar in many Windows programs | The default hotkey is F9 |

## Recognition and correction

| Before | Now |
| --- | --- |
| One reading per sentence; a wrong reading can only be retyped | F10 reads another take together with the first and replaces the text (two takes: 10.2% → 7.1% WER) |
| No way to correct a wrong reading quickly | F8 and the first letter of each word re-read it with that hint (31.9% → 11.1% WER) |
| No way to type a name or a single letter | F7 spelling, read against your own recordings of the alphabet (single letters: 38% → 60% right, 76% with a spelling model) |
| No hint when a reading is probably wrong | "Not sure" when the 40 best guesses disagree; three in four flagged readings are wrong |
| A sentence said again could come out differently | Optional learned phrases (said again: 14.2% → 7.1% WER) |
| Each sentence is read on its own | Optional `--listen`: the other person's last line re-ranks the ten best guesses (31.9% → 26.7% WER when your sentence answers theirs) |
| Requires Ollama and a 2.5 GB model for text cleanup | Cleanup is optional and off by default, because it did not improve accuracy; split compound words are joined by a rule instead |

## Personalization

| Before | Now |
| --- | --- |
| Setup recordings only produced a text report | Guided setup, sound library and one-command tuning (two takes: 5.5% → 4.7% WER; list words: 65% → 69% right) |
| Tuning on sentences barely helps single words (41% → 51%) | Tuning on recordings of the list words (41% → 87% right) |
| Commands can only be taught by recording each one 20 times | Own examples: about 3 recordings per item (73% → 93% right) |
| The model never improves after setup | Optional learning from daily use (12.2% → 10.2% WER) |

## Speed

| Before | Now |
| --- | --- |
| About 6 s per reading on a laptop CPU | About 1.7 s: an 8-bit model; face, mouth crop and visual front-end processed during recording; an early-stopping, vectorized sentence search with key/value caches |

## Other fixes

- `pipelines/data/` had been left out of Git by a broad `data/` ignore rule; it is restored, and the rule now only matches `/data/`.
- Tuning cached a 30 MB table per clip and needed about 11 GB of memory. It now keeps only what it needs: about 0.5 MB per clip and a 5.5 GB peak.
- Profiles saved the whole model twice, 2 GB per person. They now save only the tuned part, about 340 MB per person, with the same readings.
