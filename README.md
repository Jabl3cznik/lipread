# Lipread

Silent dictation: mouth words in front of your webcam and they are typed
wherever your cursor is. Like voice dictation, but without sound.

Built on [Chaplin](https://github.com/amanvirparhar/chaplin) (MIT) and the
[Auto-AVSR](https://github.com/mpc001/auto_avsr) lip-reading model.

## Install (Windows)

1. Download this repository as a ZIP from GitHub (green **Code** button, then
   **Download ZIP**) and unzip it, for example to `C:\Users\<you>\lipread`.
2. Double-click **`INSTALL.bat`**. Click **Yes** if Windows asks for permission.
   It downloads about 3 GB, so it takes 15-30 minutes.
3. When it says **Done**, double-click **Start Lipread** on your Desktop.

## Use

1. Wait for the camera window. The text at the top must say **Ready** (green).
   If it shows an orange message ("Too dark", "Move closer", ...), fix that first.
2. Click into the program you want to type in (Notepad, Word, a browser...).
3. Press **F9**, mouth a sentence slowly and clearly, press **F9** again.
4. A second or two later the text is typed at your cursor.
5. **Not right? Press F10, mouth the same thing again, press F10.** Both takes are
   read together and the typed text is replaced. You can do it again for a third
   take. This is the biggest accuracy gain for one sentence (see results).
6. To quit: click the camera window and press **Q**.

The black window shows `RAW` (what the lip reader saw) and `TYPED` (what was
typed). Options, added after `lipread_app.py` (or after `START.bat`):

| Option | What it does |
|---|---|
| `--hotkey "<alt>"` | use another hotkey |
| `--fast` | about 2.7x quicker, slightly less accurate |
| `--cleanup` | let an AI (Ollama, installed separately) fix the text - off by default, it did not help in tests |
| `--user Anna` | use Anna's profile (her setup recordings and tuned model) |
| `--enhance` | contrast boost for dim rooms |
| `--camera 1` | use your second camera |
| `--file a.mp4 [b.mp4 ...]` | read video file(s) and print the text; several files = takes of the same sentence, read together |
| `--again-key "<f11>"` | another key for "read again" (default F10) |
| `--templates my_patterns.txt` | sentence patterns like `{call\|text} {Anna\|Tom} {now\|tonight}` (see below) |
| `--phrases my_phrases.txt` | phrasebook (see below) |
| `--phrase-margin 15` | use phrases more readily (default 10; lower it if wrong phrases appear) |
| `--contacts names.txt` | names you use; recognised more often inside sentences (default: `data\profiles\<name>\contacts.txt`) |
| `--list words.txt` | list mode: always answer with one item of the list (single words, commands, names) |
| `--mirror` | also read the mirrored video (no clear gain in tests) |

## Phrasebook: your own phrases, typed exactly

Put the things you say often in `data\profiles\<name>\phrases.txt`, one per
line (start from `tools\phrases_example.txt`). When one of them fits your lips
about as well as the free guess, it is typed exactly as you wrote it,
punctuation included; anything else is still dictated normally. In tests,
93-98% of the phrases it chose were exactly right. This is especially useful
for people who cannot use their voice.

## Sentence patterns (templates)

Put sentences you say in many variations in `data\profiles\<name>\templates.txt`
(start from `tools\templates_example.txt`), one pattern per line:

```
I would like {a glass of water|a cup of tea|a coffee}
{Call|Text} {Anna|Tom|my mother} {now|later|tonight}
```

The lip reader then only has to choose between the options instead of all of
English, which is far more accurate (see results). When the best sentence of a
pattern fits about as well as the free guess it is typed exactly; anything else
is still dictated normally.

## Tips for good results

- Light **in front** of your face, not behind you.
- Camera at **eye level**, face filling a good part of the picture.
- Mouth clearly and a little slower than normal. Pause before and after.
- Sentences of at least one second. Very short words alone are hard.

## First-time setup: record the English sounds

The first time someone uses Lipread, the camera window offers a setup
(about 15 minutes). For each of the 44 sounds of English it asks for three
short recordings:

1. the sound on its own, e.g. /θ/ - "tongue between your teeth, blow: thhh"
2. an example word - "thin"
3. a sentence full of that sound - "I think three things are worth it"

Keys: **F9** record/stop, **R** redo the last recording, **N** skip a sound,
**Q** pause (it continues where you stopped next time), **S** skip the whole
setup on the welcome screen.

Each person has their own profile: `START.bat --user Anna`. Recordings are
saved in `data\profiles\<name>\`. When the setup is finished, a report
(`report.txt` in the same folder) lists which sounds the lip reader reads well
for that person and which it does not. Sounds made at the back of the mouth
(/k/, /g/, /ŋ/, /h/) are marked as hard to see for everyone.

Then tune the model on those recordings (one command, 10-30 minutes):
```
.venv\Scripts\python.exe tools\personalize.py auto data\profiles\<name>\manifest.tsv data\profiles\<name>\model.pth
```
From then on the app loads `data\profiles\<name>\model.pth` automatically
for that person.

Other options: `--setup` runs or continues the setup later, `--skip-setup`
hides it, `--report` remakes the report.

## Personal tuning with your own sentences

Tuning the model on your own recordings is the biggest accuracy gain we found
(see results below).

1. **Record** about 100 sentences. Double-click `START.bat` from a command window as:
   ```
   START.bat --record tools\sentences_en.txt
   ```
   Each sentence appears at the bottom of the camera window. Press F9, mouth it,
   press F9, and the next one appears. Clips are saved to `data\my_recordings`.
   You can stop with Q and continue later; it remembers where you were.
2. **Tune** (needs about 8 GB of free memory; takes roughly 10-30 minutes on a laptop):
   ```
   .venv\Scripts\python.exe tools\personalize.py prepare data\my_recordings\manifest.tsv data\cache
   ```
   Then split the clip ids (`me_0001`, `me_0002`, ...) into `train.txt` (about 85%) and
   `val.txt` (the rest), one id per line, and run:
   ```
   .venv\Scripts\python.exe tools\personalize.py train data\cache train.txt val.txt data\my_model.pth
   ```
3. **Use** it: `START.bat --weights data\my_model.pth`

## Test results

Measured in this repository's development session on public webcam recordings
(`eschmechel/stormhacks-lipread-recordings` on Hugging Face, 3 sessions, 2 people)
and GRID. "WER" = share of words wrong; lower is better.

| Test | WER |
|---|---|
| Webcam clips, full resolution, 25 fps (what this app records) (45 clips) | **32.5%** |
| Same clips shrunk to Chaplin's 214x160 | 42.3% |
| Same clips as Chaplin's live mode records them (214x160, 16 fps read as 25) | 55.2% |
| Same, with contrast boost (`--enhance`) | 35.3% (slightly worse, so off by default) |
| GRID robot-style sentences ("bin blue at f two now") | 66.7% |

Personal tuning, tested on sentences that were **not** in the tuning data:

| Person | Before | After tuning | Clips used |
|---|---|---|---|
| A (clean-shaven) | 27.6% | **18.7%** | 114 |
| B (beard, hat, dimmer light) | 52.1% | **38.6%** | 51 |

Larger test (all 238 webcam clips) - decoding settings:

| Setting | WER | Time per clip (4 CPU cores) |
|---|---|---|
| Default (language model 0.3, CTC 0.1, beam 40) | **32.6%** | 5.6 s |
| Language model off | 37.0% | |
| Language model stronger (0.5) | 35.8% | |
| CTC weight 0.3 | 33.5% | |
| Smaller beam (10) = `--fast` | 34.7% | **2.1 s** |

Official LRS3 benchmark, first 200 test clips: 24.7% (published: 19.1% on all
1,321 clips; this copy of the dataset crops the mouth slightly differently).

Things that did **not** help (so they are off by default):

| Tried | Result |
|---|---|
| AI text cleanup, Qwen3-4B (Ollama's default), app prompt, 100 sentences | 32.9% -> 32.7%, 3 better / 3 worse |
| Same with a stricter prompt | 32.9% -> 32.7%, 2 better / 2 worse |
| Tuning with random time-masking (`--augment`) | A: 27.6% (no gain), B: 46.4% (vs 38.6% without) |
| Mirrored-video averaging (`--mirror`), all 238 clips | 32.6% -> 32.1%, 13 better / 12 worse (noise) |
| AI choosing among the top-10 guesses (Qwen3-4B, worked examples), 118 fresh clips | 28.6% -> 29.7% |
| AI combining the top-10 guesses (Qwen3-4B) | 28.6% -> 29.3% |
| Same with Qwen3-8B | pick 30.2%, combine 32.9% (worse) |
| AI only when the lip reader is unsure | looked good on the 100 clips it was tuned on (32.9% -> 28.3%), failed on 118 fresh clips (28.6% -> 29.6%) |
| Tuning 6 layers instead of 3 | A: 27.6% (overfits, vs 18.7%), B: 37.1% (vs 38.6%, within noise) |
| Lower tuning learning rate (2e-5) | A: 21.8%, B: 44.3% (both worse) |
| Language-model weight 0.1 / 0.5 after tuning | A: 21.3% / 22.2%, B: 40.7% / 45.7% (0.3 stays best) |

If the best of the 10 guesses were always chosen, WER would be about 20%,
so better re-ranking could help a lot - but the local AI models tested could
not find the right guess reliably. A much larger (cloud) AI model might.

How many recordings does tuning need (person A, 30 fresh test sentences):

| Clips used for tuning | 0 | 25 | 50 | 114 |
|---|---|---|---|---|
| WER | 27.6% | 22.2% | 22.7% | **18.7%** |

Even 25 clips help; more help more (differences of 1-2 points are noise with
this small test set).

### Phrasebook mode

All 238 clips, untuned model:

- Every sentence in the phrasebook (192 phrases): the right phrase was picked
  for **91%** of clips.
- Half of the sentences in the phrasebook, the rest free dictation, margin 6:
  WER 32.6% -> 25-27%, and **93-98% of the phrases it typed were exactly right**
  (checked on 5 different random phrasebooks; with a quarter of the sentences
  in the book: 91-100%).

### Best combination: personal tuning + phrasebook

Tuned model, fresh test sentences. The phrasebook holds a share of the
person's sentences plus ~170 unrelated distractor phrases. Margin 15 was
chosen on separate check clips; margin 10 is the app default (safer for B).
Each number is the average of 5 random phrasebooks.

| Share of the person's sentences in the phrasebook | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Person A, margin 15 | 18.7% | 17.4% | 14.8% | **10.7%** | **7.6%** |
| Person A, margin 10 | 18.7% | 15.9% | 13.9% | **10.6%** | **8.0%** |
| Person B, margin 10 | 38.6% | 36.0% | 31.3% | 25.7% | 20.7% |
| Person B, margin 15 | 38.6% | 46.4% | 39.1% | 28.6% | 20.0% |

So **12% or fewer words wrong is reached for person A once about three
quarters of what they say is in their phrasebook**. It is not reached for
free dictation of new sentences (best: 18.7%, person A) or for person B
(beard, dim light).

Also tried without gain: an everyday-speech language model (Tatoeba, 914k
sentences; untuned 32.6% -> 31.4%, nothing measurable after tuning; tool:
`tools/tune_lm.py`), AI-as-scorer re-ranking of the top-10 guesses (fresh
clips 28.6% -> ~28.2%), tuning on both people together (A 19.6%, B 40.7%,
both worse than tuning alone), and tuning with 4 varied copies of each clip
(speed, mirror, shift, brightness; `--copies 4`) plus averaging the best rounds
(A 22.2%, B 41.4% - worse, although the check-clip loss looked better).

### Single words, look-alike words and names

**Single words** - Confusable-100 (Hugging Face `diddmstjr/confusable-100-lipreading`,
CC-BY-NC-SA): one speaker, 100 single words built from look-alike pairs
(back / bad / ban / bat ...), 72% of them look identical on the lips to another
word in the set. Deliberately very hard.

| Method | Right first choice | In top 3 | In top 5 |
|---|---|---|---|
| Free recognition (the dataset authors report 19%) | 21% | - | - |
| Choose from the 100 words | 42% | 63% | 74% |
| ... with the "magnet word" correction (`--list`) | **50%** | **75%** | - |
| Choose from 1,079 words | 33% | 47% | 59% |
| Choose from 5,041 words | 28% | 39% | 47% |
| Tuned to the speaker on 67 *other* words (4 rounds, every word tested once unseen) | free 26%, list 40% (48% with correction) | | |

Why the 58 list errors happen: 17 words look **identical** on the lips (bake->back,
ban->bad), 25 differ by an extra or missing hidden sound (bank->back, bar->bark),
6 differ only in tongue / back-of-mouth sounds (blade->black); only ~10 involve
clearly visible sounds (bill->beer, boss->both). Lip reading cannot separate
the first groups without context.

The "magnet word" correction: some words (here "back") score well for almost any
mouth movement. Subtracting each item's average score on other recordings fixes
this. On independent data (192 webcam sentences as a closed list) it raised the
right answer from **91% to 99-100%**. In the app, `--list` uses the person's setup
recordings as the reference.

**Names** - LRS3 test sentences containing person names (12 clips, 20 names,
e.g. "Jerry Seinfeld", "Martin Luther King", "Hamilton and Madison"):

| Method | Names right | Wrong names inserted into 238 name-free sentences |
|---|---|---|
| Free recognition | 6/20 | 0 |
| Contacts list (48 names), bonus 2 | 9/20 | 2 |
| **Contacts list, bonus 4 (app default)** | **10/20** | **4** |
| Contacts list, bonus 8 | 12/20 | 9 |

Single names said on their own (June, Kent) were both missed. Typical name
errors: Kennedy -> "Canada", Chuck -> "John", Madison -> "medicine".

## Changes compared to Chaplin

| Problem in Chaplin | Fix here |
|---|---|
| Newest torch / torchvision / av / mediapipe break it | versions pinned in `requirements.txt` |
| Records at 213x160 pixels with heavy JPEG compression | records at full camera resolution |
| Records 16 fps, model expects 25 fps (speech looks 1.5x faster) | every clip is re-timed to exactly 25 fps |
| No help with lighting or camera position | live check: dark, too far, turned away |
| Needs Ollama + a 2.5 GB AI model for text cleanup | cleanup is optional; it did not improve accuracy in tests |
| Alt opens the menu bar in many Windows programs | default hotkey is F9 |

## Licenses

The app is adapted from Chaplin, MIT license (see `third_party/CHAPLIN_LICENSE`;
the exact Chaplin commit is in `third_party/CHAPLIN_COMMIT`). Model code in `pipelines/` and
`espnet/` is Apache 2.0 (Imperial College London / ESPnet).
**The downloaded model weights were trained on LRS3 and are for
non-commercial research use only.** Selling this product would require
retraining on data you have rights to.
