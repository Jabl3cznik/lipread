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
   If it shows an orange message ("Too dark", "Move closer", "Camera too low", ...),
   fix that first.
2. Click into the program you want to type in (Notepad, Word, a browser...).
3. Press **F9**, mouth a sentence slowly and clearly, press **F9** again.
4. About 2 seconds later (on a 4-core laptop) the text is typed at your cursor.
5. **Not right? Press F10, mouth the same thing again, press F10.** Both takes are
   read together and the typed text is replaced. You can do it again for a third
   take. This is the biggest accuracy gain for one sentence (see results).
   When the lip reader is unsure of a reading, the camera window says
   **"Not sure - press F10 and mouth it again"**: three in four of those readings
   are wrong, while the others are mostly right (see "Speed and unsure readings").
   The app remembers what it typed: say a sentence again later and it tends to come
   out the same way (see "Learned phrases").
6. **Still wrong? Press F8, type the first letter of each word, press F8.** For
   "Can you help me please" type `cyhmp` (spaces are fine, `?` = a letter you do not
   want to give). The last utterance (all its takes) is read again, allowing only
   sentences whose words start with those letters, and the text is replaced; the letters
   you typed are removed. This cuts the errors to about a third (see "First letters").
7. **Spell a name or word letter by letter: press F7.** Each F9 recording is then one
   letter, typed with no space (the first one as a capital): mouth the letter's name
   (*bee*) or, better, its spelling word (*bravo* - the words look clearly different on
   the lips; b/p, d/t and c/z do not). F10 reads the last letter again together with
   the new take and replaces it. F7 again ends the word with a space. Record the
   alphabet a few times first so the app knows how *you* mouth each letter (see
   "Single letters and spelling"):
   ```
   .venv\Scripts\python.exe tools\word_prompts.py spelling.txt --times 3 --last > data\spell_prompts.txt
   START.bat --record data\spell_prompts.txt
   ```
   (without `--last` the prompts are the letter names instead of the spelling words).
   Most accurate: record each letter 20 times instead (`--times 20`, into a fresh
   `data\my_recordings` folder as for word lists) and tune a model used only for
   spelling (about 30 minutes; dictation keeps its own model):
   ```
   .venv\Scripts\python.exe tools\personalize.py auto data\my_recordings\manifest.tsv data\profiles\<name>\spell_model.pth
   ```
8. **Talking with someone? Add `--listen`.** The microphone hears the other person (your
   own mouthing is silent), a local speech recognizer (Whisper) writes down what they say,
   and the lip reader's 10 best guesses for your reply are re-ranked by a local text model
   (Qwen2.5-1.5B) by how well each one answers their last line. When your sentence answers
   what they said ("How are you today?" -> "I am not feeling well"), about 1 in 6 of the
   wrong words go away (with a tuned profile about 1 in 4, also when Whisper mishears a word in
   a noisy room); a wrong line does no harm (see "Context: what was said before").
   The black window shows `THEY:` with the last line it heard. Nothing is recorded to disk.
   Install the extra packages once (~3.2 GB download on first use):
   ```
   .venv\Scripts\python.exe -m pip install -r requirements-listen.txt
   START.bat --listen
   ```
   It needs 6.3 GB more memory and adds 1.5-2 s to each reading (4-core CPU); on computers
   with less than 16 GB it uses an 8-bit text model: 3.6 GB and ~1 s, slightly less accurate.
   Add `--topic "at the doctor"` if you like (no measurable gain in tests, no harm either).
9. To quit: click the camera window and press **Q**.
10. **Let it learn from your dictation.** The app keeps each clip it read well, with
   the text that ended up typed (after any F10 or F8), in `data\profiles\<name>\daily`.
   It drops single takes it was unsure about. Once 30 or more are kept, it suggests
   tuning again; close the app and run
   `.venv\Scripts\python.exe tools\personalize.py daily <name>` (10-30 minutes). This
   tunes on your setup recordings plus those clips (person A: one take 12.2% -> 10.2%
   words wrong; see "Learning from daily use"). If you fix a reading by retyping it
   yourself, the app cannot tell, so delete such a clip's line from
   `daily\daily.tsv` or use `--no-daily` while testing.

The black window shows `RAW` (what the lip reader saw) and `TYPED` (what was
typed). Options, added after `lipread_app.py` (or after `START.bat`):

| Option | What it does |
|---|---|
| `--hotkey "<alt>"` | use another hotkey |
| `--fast` | about 2.7x quicker, slightly less accurate |
| `--full-precision` | do not use the 8-bit model (1.6x slower, same accuracy in tests) |
| `--no-live-faces` | find the face after recording instead of during it (for very slow computers) |
| `--no-live-crop` | cut out the mouth after recording instead of during it (slower; for very slow computers) |
| `--no-turn-back` | do not turn a face seen from the side (45 deg) back to the front before reading |
| `--cleanup` | let an AI (Ollama, installed separately) fix the text - off by default, it did not help in tests |
| `--user Anna` | use Anna's profile (her setup recordings and tuned model) |
| `--enhance` | contrast boost for dim rooms |
| `--camera 1` | use your second camera |
| `--file a.mp4 [b.mp4 ...]` | read video file(s) and print the text; several files = takes of the same sentence, read together (a 30 fps phone/camera video is re-timed to the model's 25 fps first) |
| `--again-key "<f11>"` | another key for "read again" (default F10) |
| `--templates my_patterns.txt` | sentence patterns like `{call\|text} {Anna\|Tom} {now\|tonight}` (see below) |
| `--phrases my_phrases.txt` | phrasebook (see below) |
| `--phrase-margin 15` | use phrases more readily (default 10; lower it if wrong phrases appear) |
| `--contacts names.txt` | names you use; recognised more often inside sentences (default: `data\profiles\<name>\contacts.txt`) |
| `--list words.txt` | list mode: always answer with one item of the list (single words, commands, names) |
| `--letters-key "<f6>"` | another key for the first-letters hint (default F8; `""` turns it off) |
| `--no-learn` | do not remember what was typed (learned phrases, see below) |
| `--no-daily` | do not keep well-read clips to tune on later (step 10) |
| `--spell-key "<f6>"` | another key for spelling (default F7; `""` turns it off) |
| `--spell-weights FILE` | spell with this model (default: `data\profiles\<name>\spell_model.pth` if it exists); a second reader takes ~0.7 GB more memory (2.5 -> 3.2 GB) |
| `--spell-case lower` | spelled letters all lower case (`upper`: all capitals; default: the first one capital) |
| `--mirror` | also read the mirrored video (no clear gain in tests) |
| `--listen` | write down what the other person says (microphone, local Whisper, never saved) and use their last line to pick your words (step 8; needs `requirements-listen.txt`) |
| `--listen-model small.en` | Whisper model for `--listen`: `tiny.en` (fastest), `base.en` (default), `small.en` (most accurate) |
| `--topic "at the doctor"` | what the conversation is about, added to the text model's prompt with `--listen` (no measurable gain) |
| `--no-context` | turn `--listen` and `--topic` off without removing them from your shortcut |
| `--context-int8` | the `--listen` text model in 8 bits even with 16 GB of memory or more: 3.6 instead of 6.3 GB, ~0.7 s quicker per reading, 27.4% instead of 26.7% words wrong in tests |
| `--context-full-precision` | the `--listen` text model in 32 bits even with less than 16 GB of memory |
| `--context-model NAME` | another text model from Hugging Face for `--listen` (default `Qwen/Qwen2.5-1.5B`) |

## Phrasebook: your own phrases, typed exactly

Put the things you say often in `data\profiles\<name>\phrases.txt`, one per
line (start from `tools\phrases_example.txt`). When one of them fits your lips
about as well as the free guess, it is typed exactly as you wrote it,
punctuation included; anything else is still dictated normally. Once the
first-time setup is recorded, those recordings are used to check which phrases
"fit everything" (see the magnet correction below), which makes the phrasebook
much more reliable: with all of what you say in the book, 3.7% of words were
wrong (100% of the phrases typed were exactly right); with three quarters,
11.5%. This is especially useful for people who cannot use their voice.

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
- Camera at **eye level**, face filling a good part of the picture. You can sit to
  the side of the camera if you turn your face to it, but keep it within about 30
  degrees: from 45 degrees to the side, or with the camera 20 degrees above or below
  your eyes (a laptop on your lap, a webcam on a tall monitor), it makes 1.5-3x more
  errors (see "Facing the camera from an angle"). The live check tells you when:
  "Turn your face straight to the camera", "Camera too low", "Camera too high".
- If you moved the camera after the setup, you do not need to record it again: the setup
  still helps single words at an angle (list words at 45 deg: 44% -> 61% right with F10;
  see "At an angle after the setup").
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

**Sound library.** The app then builds the person's sound library from the same
recordings (`library.png`, `library.txt`, `library.pt` in the profile folder):
every sound is found in the words and sentences, and for each one the library
keeps a picture of the person's mouth (the sound-on-its-own clip gives the
clearest one) and a fingerprint of how the lip reader sees it. `library.txt`
lists the sounds that look most alike when this person speaks; with `--list`,
the app prints the list words that look most alike for them, so one of a
pair can be replaced. To build it again: `.venv\Scripts\python.exe sound_library.py data\profiles\<name>`.

Then tune the model on those recordings (one command, 10-30 minutes):
```
.venv\Scripts\python.exe tools\personalize.py auto data\profiles\<name>\manifest.tsv data\profiles\<name>\model.pth
```
From then on the app loads `data\profiles\<name>\model.pth` automatically
for that person. Because the setup mixes single words with sentences, `auto`
tunes only the visual part of the model on it (how the person's lips look, not
which sentences they say), while tuning the whole model on the same recordings
gained nothing. It tunes three times and averages the three results (one run
alone is a lottery with this few recordings), then saves a blend - 70% tuned,
30% original - as `model.pth` for dictation and the full-strength model as
`model_full.pth`, which list mode uses. Both files hold only the part of the
model that tuning changed (about 170 MB each instead of 1 GB; readings are the
same). Profiles made before this change can be shrunk with
`tools\personalize.py shrink data\profiles\<name>\model.pth data\profiles\<name>\model_full.pth`.
Expect a small gain, not a big one:
tested through the app on person A, two takes (F10) 5.5% -> 4.7% words wrong,
one take 10.2% -> 12.6%, single words in list mode 65% -> 69% right (see
"The personal sound library" below). Recording your list words
(next section) is what doubles single words.

Other options: `--setup` runs or continues the setup later, `--skip-setup`
hides it, `--report` remakes the report.

## Tuning for a word list

**Quick way: your own examples, no tuning.** Record every item of the list about 3
times (steps 1-2 below with `--times 3`, a few minutes) and just run
`START.bat --list words.txt`. List mode then also compares each new clip with your
own recordings of each item (person A, 35 words, through the app: 73% -> 93% right;
see "Your own examples"). They are used only once every item of the list has at least
one recording; until then the app names the items still missing. The setup's single
words count as examples too.

**Most thorough: tune on the list words** themselves. This doubled single-word accuracy
in our tests (41% -> 87%). (Own examples on top of a model tuned on the same
recordings were not tested.)

1. Make a recording script with every word 20 times, shuffled (8 times also works,
   but look-alike words gain a lot from more: letters 57% at 8, 66% at ~22):
   ```
   .venv\Scripts\python.exe tools\word_prompts.py words.txt --times 20 > data\word_prompts.txt
   ```
2. Record it: `START.bat --record data\word_prompts.txt` (F9, mouth the word, F9).
   Use a fresh `data\my_recordings` folder (move old sentence recordings away first).
3. Tune into a separate model, so free dictation keeps its own:
   ```
   .venv\Scripts\python.exe tools\personalize.py auto data\my_recordings\manifest.tsv data\words_model.pth
   ```
4. Use it: `START.bat --list words.txt --weights data\words_model.pth`. If a word
   comes out wrong, F10 and say it again: the takes are read together (2 takes:
   87% -> 93% on GRID words, letters 66% -> 78%).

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
2. **Tune** (needs about 6 GB of free memory; takes roughly 10-30 minutes on a laptop):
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

Measured in this repository's development sessions on public webcam recordings
(`eschmechel/stormhacks-lipread-recordings` on Hugging Face, 3 sessions, 2 people),
GRID (`bekalemu/grid-corpus-compressed`, speaker s10) and Confusable-100.
"WER" = share of words wrong; lower is better. All tests can be re-run with the
tools in `tools/bench/` (see "Re-running the tests" at the end of this section).

### What gets long statements under 5% words wrong, and single words to double

No lip reader reads *new, unpredictable* sentences with 5% errors: the best
published systems make 12-19% errors on their own test sets, and this app makes
32% on webcam clips (19% after personal tuning). What works is giving the lip
reader **more evidence** (a second take) and **fewer things to tell apart**
(phrasebook, sentence patterns, word lists), and tuning it to the person.

**Long statements** (4-10 word sentences):

| Setup | WER |
|---|---|
| Free dictation, one take, untuned (238 webcam clips) | 31.9% |
| ... tuning the search weights / subtracting the decoder's internal language model | 32.0% (no gain) |
| ... re-ranking the 40 best sentences with a local LLM (Qwen2.5 0.5B / 1.5B, weights fit leaving one person out) | 32.5% -> 32.0% / 30.9% (small gain; not built in: 3 GB model, slow on a laptop CPU) |
| **Two takes of the same sentence (F10)**, same person, 23 sentences | 10.2% -> **7.1%** |
| Three takes (two people), 24 sentences | 14.0% -> **4.6%** |
| Person A tuned + two takes, 23 sentences not used for tuning | 15.4% (one take) -> **6.3%** |
| Phrasebook, new decision rule, all of what is said in the book, untuned, 238 clips | 13.7% (old rule) -> **3.7%** |
| Person A tuned + two takes + phrasebook holding 25% / 50% / 75% / 100% of what is said | **4.7% / 3.4% / 1.3% / 0.0%** |
| GRID sentences ("bin blue at f two now"): free / with the sentence pattern / pattern + tuned | 101% / 17.3% / **10.7%** |

So **5% or fewer words wrong in long statements is reached** when the person is
tuned and repeats the sentence once (F10) and at least a quarter of what they say
is in their phrasebook - or, untuned, when everything said is in the phrasebook.
With the GRID pattern, the remaining errors are almost all in two slots that are
nearly invisible on the lips (at / by / in / with: 23%, the letter: 35%); the
other four slots are 0-2% wrong.

Phrasebook decision rule (all 238 clips, untuned, 5 random phrasebooks per share,
settings chosen on 2 books and tested on 3 others):

| Share of what is said in the phrasebook | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Old rule (fixed margin) | 35.4% | 30.6% | 24.1% | 19.5% | 13.7% |
| **New rule** (magnet-corrected, language-model aware) | 33.7% | 25.3% | 17.5% | 11.5% | **3.7%** |
| New rule: phrases typed that were exactly right | - | 71% | 86% | 94% | 100% |

**Single words and look-alike words** (GRID speaker s10, words cut from 400
sentences not used for tuning, 2,400 recordings; +-2 points for 51 words, +-5 for letters):

| Setup | 51 GRID words | 25 letters (b/d/e/g/p/t/v/z...) |
|---|---|---|
| One take, choose from the list | 32% | 9% |
| + magnet correction (the current `--list`) | 41% | 37% |
| + 3 takes (F10 twice), untuned | 57% | 46% |
| Tuned on 200 of the person's sentences, one take | 51% | 42% |
| **Tuned + 2 takes** | **61%** | **51%** |
| Tuned + 3 takes | 65% | 50% |
| Tuned on the list words themselves, 8 recordings per letter, one take | 82% | 57% |
| ... + 2 / 3 takes | 90% / 92% | 70% / 72% |
| **Tuned on the list words, ~22 recordings per letter, one take** | **87%** (2.1x `--list`) | **66%** (1.8x) |
| **... + 2 takes (F10 once)** | **93%** | **78%** (2.1x) |
| ... + 3 takes | 95% | 86% |

**Single words double** when the lip reader is tuned on recordings of the list
words themselves (see "Tuning for a word list" below): 41% -> 87% for the 51 GRID
words in one take, against the current `--list`. Letters are the hardest list
there is (b/p, c/z and d/t look identical on the lips): the tuned app gets 66% in
one take and 78% when the letter is said a second time (F10), 2.1x the 37% of
`--list`. More recordings per word help: 8 per letter gave 57%, ~22 gave 66%.
Before tuning, only a quarter of the letter mistakes were true look-alikes
(b/p, c/d/t/z, l/n/s); the rest (f/m, g/c, u/q...) were learnable, which is why
tuning helps so much. Tuning on sentences helps much less (51% / 42%) because the
words in sentences are run together and shaped by their neighbours.

**The same on webcam clips** (person A, silent webcam recordings: 254 words cut
out of 46 sentence clips, a list of the 63 different words; word boundaries
found by aligning the known sentence to the lip reader's own output, since the
clips have no sound). Each take was tested with a model tuned on the *other*
take's words plus the words of A's 98 training sentences, so every list word
had only about one tuning recording:

| Setup | Right | Wrong |
|---|---|---|
| Current `--list` (with magnet correction) | 65% | 35% |
| Tuned on A's sentences | 68% | 32% |
| **Tuned on the list words**, one take | **75%** | 25% |
| **... + 2 takes (F10 once)** | **92%** | **8%** |
| ... + 3 takes | 93% | 7% |

This list is easy (few look-alikes), so `--list` already gets 65% and doubling
is not possible; the errors fall from 35% to 8%, more than four times fewer, with
one tuning recording per word and one repeat.

**Why single words cannot get much better without a list or repeats.** Several
sounds look identical on the lips (p/b/m, t/d/n/s/z, k/g/ng/h). Using the CMU
pronouncing dictionary: in Confusable-100 only 74 of the 100 words have a
distinct lip pattern, so even a perfect lip reader choosing from that list
would be right at most ~74% of the time. Without a list (any English word), a
perfect lip reader that always picks the most common word with that lip pattern
would get only **43%** ("bad", "ban", "bat" all look like the more common "man").
The current free recognition gets 19%. Scoring a 100,000-word vocabulary with a
word-frequency prior did not beat it (18%).

Tried for single words without gain: test-time variants of the video (mirror,
3-pixel shifts, 0.9x/1.1x speed) averaged, trimming the clip to the moving part,
other CTC weights. Averaging views of the *same* recording adds no information;
a second *recording* does.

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

### The personal sound library (setup recordings)

Tested on person A's webcam clips. No one here recorded the actual setup, so
each person's library was made from their own clips: the 44 sentences that
together cover every English sound at least 3 times (all 39 sounds of the CMU
dictionary; OY and ZH only 1-2 times), plus 44 single words cut from them,
like the setup's word + sentence per sound. Testing used other sentences
(23 sentences x 2 takes, ~250 words, so +-3-4 points).

**1. Does the library know which words look alike for this person?** The
library's fingerprints predict which word pairs the current `--list` mixes up
for that person, better than the textbook look-alike groups:

| Person, list | the 5% most alike pairs by the personal library hold | by the textbook groups | random |
|---|---|---|---|
| Person A, 63 webcam words | **24%** of all mix-ups | 7% | 0% |
| GRID speaker, 51 words | **21%** | 14% | 6% |

Dropping the words the library flags from a list helps more than dropping the
textbook's picks: person A 65% -> 69% (6 of 63 words dropped; textbook 65%,
random 67%), GRID 41% -> 47% (5 of 51; textbook 45%, random 43%). That is why
`--list` now names the most alike words.

**2. Tuning on the library:**

| Tuned on (person A) | Free dictation, one take | Two takes (F10) | Single words, one take | Single words, two takes |
|---|---|---|---|---|
| nothing | **10.2%** | 7.1% | 65% | 76% |
| 98 sentences, whole model | 15.4% | **6.3%** | 68% | 79% |
| 98 sentences, visual part only | 13.0% | **6.3%** | 66% | 76% |
| library (44 sentences + 44 words), whole model | 10.2% (gained nothing) | 7.1% | 65% | 76% |
| **library (44 sentences + 44 words), visual part only** | 12.6% | 7.1% | **75%** | **84%** |
| library sentences only, visual part only | 16.5% | **6.3%** | 69% | 77% |

- For single words, the library with visual-only tuning is the best of all
  (65% -> 75%, 84% with F10, one tuning run; 69-72% over several runs, see 6.),
  without recording the list words themselves.
- For free dictation of these short everyday sentences, no tuning beat the
  untuned model in one take; tuning on sentences helps when a second take is
  read with it (7.1% -> 6.3%). (On the harder, varied webcam sentences, tuning
  on 114 clips did help: 27.6% -> 18.7%, table above.)
- Tuning the whole model on the word + sentence mix gained nothing - its check
  loss never improved - so `personalize.py auto` now tunes only the visual part
  when a quarter or more of the clips are single words.

**3. Blending the tuned model with the original.** Tuning on a few recordings makes
the model forget some general skill (one take above got worse). Mixing the
weights - a share of the tuned model, the rest original - keeps most of the
personal gain without that loss (person A, same test):

| Model | Free dictation, one take | Two takes (F10) | Single words, one take | Single words, two takes |
|---|---|---|---|---|
| untuned | 10.2% | 7.1% | 65% | 76% |
| library, visual part: 30% / 50% / **70%** / 100% tuned | 10.2% / 10.6% / **10.6%** / 12.6% | 5.5% / 4.7% / **3.9%** / 7.1% | 68% / 69% / **70%** / 75% | 79% / 81% / **82%** / 84% |
| 98 sentences, whole model: 30% / 50% / 70% / 100% tuned | 10.2% / 11.4% / 11.8% / 15.4% | 5.5% / 3.9% / 3.9% / 6.3% | 67% / 67% / 67% / 68% | 77% / 78% / 79% / 79% |

With only the setup recordings, a 70% blend keeps one take at the untuned level
(10.6% vs 10.2% is one word in 250) and brings **two takes under 5% (3.9%)** in
this run (about 5% averaged over runs, see 6.).
(The 70% was picked among three values on this same test; the trend is the same
for both models.) Checked on person B, who was not used to pick it (library of
44 of their sentences + 44 words, 23 other sentences tested): one take 23.4%
untuned, **33.9% tuned at full strength, 21.8% with the 70% blend**; single
words 51% / 50% / 52% (only ~100 recordings, +-10 points). `personalize.py auto` therefore saves the 70% blend as
`model.pth`; for word-list recordings it keeps the full-strength model.

**4. Building list words from the library instead of recording them** (the
longest pieces of each word's sounds that the person said in the library,
joined - like speech synthesis by unit selection): the untuned lip reader reads
words that were cut whole out of library sentences 57% right (the person's real
recordings: 65%), but words joined from pieces only 14% - lips move continuously,
so a sound looks different with other neighbours, and joined pieces do not look
like the real word. Not used; recording the list words (`tools/word_prompts.py`)
remains the way to double single words.

**5. Calibrating the video to the library** (zoom, position, speed and contrast
chosen so the lip reader fits the library's known text best, no training): no
gain - person A 10.2% -> 10.6%, person B 23.4% -> 31.5%. The face tracker already
frames the mouth the way the model expects, so this is not used.

**6. Run-to-run luck, and the whole app replayed.** Tuning on ~90 setup clips is
partly luck: the same recordings tuned with three different random orders gave
one take 10.2% / 10.6% / 12.2% words wrong and two takes 4.7% / 5.5% / 7.1%
(with 15 separate check sentences instead of 6 setup ones: 10.2-13.4% and
3.9-5.5%; no real difference between the two check sets). So the single-run
numbers above (3.9%, 75%) were a lucky run; averaged over runs the 70% blend
gives about 11% one take and 5% two takes, and single words about 70% (69-72%).
Averaging the *weights* of three runs reads like a typical run (10.2% / 5.5%,
single words 70% / 83% with F10) and removes the unlucky ones, so
`personalize.py auto` now does that (`--runs 3`, about 3 x 2-4 minutes of
training after the clips are prepared).

`tools/bench/replay.py` then replays person A through the app's own code - the
setup clips written as the app writes them (gray, re-timed to 25 fps), the sound
library, `personalize.py auto`, and the app's `Recognizer` with F10 and `--list`:

| Through the app (person A) | Dictation, one take | Two takes (F10) | List words, one take | List, F10 |
|---|---|---|---|---|
| untuned | 10.2% | 5.5% | 65% | 83% |
| after setup tuning (3 runs averaged) | 12.6% | **4.7%** | 69% | 82% |

Setup tuning helps two takes a little and list words a little, and costs one
take about two points (6 words of 254, within the +-3-4 point noise); the large
single-word gain still needs the list words recorded (`tools/word_prompts.py`).
A reading took 6.0 s on this 4-core machine and an F10 reading 8.2 s on average
(before the 8-bit model and live face finding; now ~3.5 s and ~5 s, see "Speed")
(re-scoring all candidates of both takes adds ~2 s). The replay also found that
`--file` read 30 fps videos as if they were 25 fps (speech 20% slow): 12.2% words
wrong vs 10.2% for the same videos recorded by the app. `--file` now re-times
such files in gray like the app: 11.0%.

### Facing the camera from an angle (camera beside, above or below)

People often face the camera from an angle: a webcam on a second screen, a laptop on
the lap (camera below the face), a webcam clipped on a tall monitor (above). All test
recordings here are straight on (MediaPipe measures the people at yaw -3 to -6 deg and
pitch -4 to -10 deg), so side views were **simulated**: `face_turn.py` finds the 3D face
mesh in every frame, turns it by a yaw (camera to the side) and pitch (camera above /
below) and warps the picture to it, and the turned clips were read by the app's own
`Recognizer` exactly as recorded clips are (`tools/bench/angle_sweep.py`; person A: 23
sentences x 2 takes and the 254 single words cut from them, person B: 23 sentences, no
personal tuning). MediaPipe measures the turned clips at 0.7x the yaw and 0.9x the pitch
(`tools/bench/angle_check.py`), and the face tracker never failed. Limits: the lips are
the person's real pixels seen from a new angle, but what a real side view shows that a
front view never saw (the far side of the lips) is missing, so **real side views are
likely harder than these numbers**; 60 deg was dropped because the simulation breaks
down there (the face was lost in 24% of frames).

| Camera position (yaw, pitch) | One take, words wrong (A / B) | F10, A | List words right, A |
|---|---|---|---|
| straight on (0, 0) | 16.1% (10.2 / 28.2) | 5.5% | 64% |
| 15 deg to the side (15, 0) | 15.3% (13.0 / 20.2) | 5.5% | 64% |
| 30 deg to the side (30, 0) | 23.3% (21.3 / 27.4) | 5.5% | 62% |
| 30 deg to the other side (-30, 0) | 24.3% (16.5 / 40.3) | 9.4% | 62% |
| 45 deg to the side (45, 0) | 56.3% (40.9 / 87.9) | 23.6% | 43% |
| ... read with the face turned back (app default now) | **34.9%** (23.2 / 58.9) | **8.7%** | 49% |
| 20 deg above (0, 20) | 29.6% (25.6 / 37.9) | 7.1% | 57% |
| 20 deg below (0, -20) | 24.6% (20.9 / 32.3) | 8.7% | 57% |
| 35 deg below (0, -35) | 47.1% (42.9 / 55.6) | 29.1% | 48% |
| 30 deg to the side and 20 above (30, 20) | 31.0% (28.7 / 35.5) | 18.9% | 56% |

Up to 15-30 deg to the side the app reads nearly as well as straight on (F10 unchanged);
camera height matters more than the side: 20 deg above or below costs 9-14 points on one
take, and the far angles (45 deg to the side, 35 below) break it.

**Turning the face back to the front.** `Recognizer(frontalize=True)` (on in the app;
`--no-turn-back` turns it off) fits the still parts of the face (forehead, nose, eye
corners, cheekbones) to an average straight-on face made from person A's *training*
clips (`tools/bench/make_front_mesh.py`) and renders the clip from the front before
reading it. Reading every clip of the sweep turned back again (`--front`): a large gain
at 45 deg to the side (56.3% -> 34.9%, 90% interval of the gain 14-29 points), nothing
clear at 15 / 30 deg or below the face, and a loss when the camera is above (20 above:
29.6% -> 36.5%; 30 side + 20 above: 31.0% -> 52.9%). So the app turns a face back only
when its measured yaw is at least 25 deg (`FRONT_MIN_YAW`, `tools/bench/front_gate.py`),
never for the height alone:

| Turn back... | All angles, words wrong | straight on | 45 to the side | 30 side + 20 above |
|---|---|---|---|---|
| never | 30.4% | 16.1% | 56.3% | 31.0% |
| always | 31.8% | 14.0% | 34.9% | 52.9% |
| when the yaw is >= 25 deg (app) | **27.6%** | 16.1% | 34.9% | 30.2% |

The gate was chosen on these same clips (the measured yaw separates the angles cleanly:
straight on -4..+7, 30 deg -14..-24, 30 side + 20 above -16..-26, 45 deg -25..-37), so
treat it as a sensible setting rather than a proven gain. The check costs ~0.3 s per
reading; turning back, when it happens, ~5 s more.

**The live check.** It used to look only at the side turn, and with the camera 45 deg to
the side it mostly said "Move closer" (a turned face looks narrower). It now judges the
angle first, on the median of the last ~2 s, and also the camera height (eyes-nose vs
nose-mouth distance, corrected for the side turn). Share of the time each message is
shown, 12 clips of both people (`tools/bench/check_calib.py`):

| Camera position | Live check says |
|---|---|
| straight on | Ready (camera height warned 3% of the time) |
| 15 deg to the side | Ready; turn 4%, height 6% |
| 25 / 30 / 45 deg to the side | "Turn your face straight to the camera" 37% / 56% / 97% |
| 30 deg to the other side | turn 53% |
| 10 / 20 deg above | "Camera too high" 14% / 52% |
| 10 / 15 / 20 / 35 deg below | "Camera too low" 26% / 52% / 84% / 82% |

### At an angle after the setup (sound library)

Does the setup (the person's sound library: 44 sentences + 44 words, tuning with
`tools/personalize.py auto` and the "magnet" reference for list mode) still help when the
camera is at an angle? Two cases: the setup was recorded **straight on** and the camera
was moved later, or the setup was recorded at the **same angle** as daily use (camera fixed
beside or above the screen). Everything goes through the app's code: setup clips written
as the app writes them, tuned, then the test clips read with the app's reader (8-bit,
face turned back at >= 25 deg). Angles are simulated (3D re-render, see above); person A
(23 sentences x 2 takes, 254 recordings of 63 list words) and person B (23 sentences);
no test sentence is in either library (`tools/bench/angle_library.py`, `angle_library.sh`).

| Camera | Sentences, one take (A+B) | F10 (A) | List words (A) | List words, F10 (A) |
|---|---|---|---|---|
| straight on: no setup / setup | 15.6% / 15.9% | 4.7% / 3.9% | 61% / **69%** | 70% / **84%** |
| 30 deg to the side: no setup / setup straight / setup at 30 | 23.8% / 24.6% / 23.8% | 7.9% / 6.3% / 7.9% | 54% / **64%** / 58% | 59% / **77%** / 74% |
| 45 deg to the side | 37.0% / 34.4% / **33.3%** | 11.0% / 10.2% / 11.8% | 40% / 52% / **54%** | 44% / 61% / **68%** |
| 20 deg above | 27.8% / 28.3% / 26.7% | 7.9% / 9.4% / 7.9% | 53% / 65% / **66%** | 65% / **78%** / **78%** |
| 20 deg below | 25.1% / 23.5% / 23.0% | 11.0% / 10.2% / 8.7% | 55% / 60% / 61% | 62% / 75% / 76% |

(sentences: 378 words per cell, 1 point = 4 words; list words: 254 recordings, 1 point = 2.5)

* **Single words: the setup helps at every angle**, +5 to +14 points in one take and
  +13 to +24 with F10, also when the setup was recorded straight on and the camera
  moved. At 45 deg the setup makes F10 list words go from 44% to 61-68%.
* **Sentences: the setup changes little**, as straight on (it is tuned mostly for
  single sounds). Small gains only where reading is hard: 45 deg 37.0% -> 33-34%,
  20 deg below 25.1% -> 23%.
* **Recording the setup at the same angle** gave about the same as a straight-on setup:
  slightly better at 45 deg and 20 deg above/below, slightly worse for list words at
  30 deg; none of the differences is larger than the noise. So **you do not need to
  redo the setup when you move the camera**; if the camera always sits far to the side,
  recording the setup there helps a little.
* Tuning now turns side-view setup faces back to the front like reading does
  (`recognizer.to_front`, used by `personalize.py`; `--no-turn-back` skips it). At 45 deg
  this made no measurable difference (A+B sentences 33.3% vs 33.6% without it, list
  words equal), so it is kept only because tuning then sees the same faces as reading.
* Found on the way: list mode with setup recordings crashed on start after the learned
  phrases change (fixed).

### Speed and unsure readings

**Speed.** On a 4-core laptop CPU a reading took about 6 s after the key press:
finding the face in every frame 1.5-2 s, cutting out the mouth 0.5 s, the video
network 0.5 s and the search for the best sentence (beam search with the language
model) 4-8 s. Two changes, both with no measurable loss:

* **8-bit model** (int8 weights for the network's Linear layers, PyTorch dynamic
  quantization; `--full-precision` turns it off). 69 test clips (`tools/bench/speed.py`):

  | | One take, A / B | F10, A | Time one take / F10 |
  |---|---|---|---|
  | full precision | 11.0% / 28.2% | 5.5% | 4.3 s / 5.7 s |
  | **8-bit** | 11.0% / 25.8% | 4.7% | **2.7 s / 3.5 s** |
  | smaller search (beam 20 instead of 40) | 12.6% / 29.0% | 5.5% | 2.5 s / 4.1 s |

  Through the whole app (`tools/bench/replay.py`, person A, setup-tuned): one take
  12.6% -> 11.4%, F10 4.7% -> 5.5%, list words 69% -> 68% (F10 82% -> 81%), all
  within the +-1 point (2 words) noise; a reading 5.9 s -> 4.7 s, F10 8.4 s -> 6.2 s.
* **The face is found while you are still mouthing** (`LiveFaces`): each recorded
  frame goes to the same face detector in a background thread, so the reader does not
  wait for it after the key press. Same 69 clips (`tools/bench/live_faces_check.py`):
  15.6% words wrong with the face found in the written clip, 15.9% found during
  recording (11 clips read differently, in both directions); 1.1 s less per reading.

Together a reading took about **3.5 s** after the key press (F10 about 5 s), from 6 s and 8.4 s.

**Faster again, identical results.** Three more changes that do the same arithmetic in
less time, so the text typed does not change:

* **The search stops as soon as its answer is settled** (`fast_decoding.py`). Every
  score in the search only goes down as a guess grows (the length bonus is 0), so once
  40 guesses have ended and the 40th best of them beats the best one still running,
  nothing can change the 40 best any more. The search also no longer recomputes, at
  every step and for each of the 40 guesses, the same view of the video (the decoder's
  keys and values of the video encoding): they are computed once per reading.
  `LIPREAD_FAST=0` turns both off.
* **The clip is decoded once** (`recognizer.read_frames`): the turn check, the face
  finder and the mouth crop each used to decode the clip file again (with OpenCV and
  twice with torchvision). The pixels are the same, so the encodings are bit-identical.
* **The face turn is measured while you are mouthing** (`LiveFaces`, face mesh on every
  5th frame): the reader skips its own turn check (about 0.1 s) when the face is clearly
  not turned (under 22 deg, 3 deg below the 25 deg threshold). Unlike the other two this
  is measured on slightly different pixels (the frames before they are written to the
  clip), so it was checked on 299 clips, including faces turned 30 and 45 deg
  (`tools/bench/live_turn_check.py`): the angle differed by 0.12 deg on average and
  1.56 deg at most, and no turn decision changed.

| Check | Before | After | Same result? |
|---|---|---|---|
| Search only, 69 test clips (`fast_check.py run` / `compare`): one take / F10 | 2.49 s / 3.40 s | **1.31 s / 1.74 s** | 69/69 texts and 40-best lists identical (A 11.0%, B 25.8%, F10 4.7%) |
| Clip file to encoding, 69 clips (`fast_check.py files`): face points given / not | 1.40 s / 2.92 s | **1.17 s / 1.92 s** | 138/138 encodings bit-identical |
| F8 first letters, 40 clips | 2.30 s | **1.10 s** | 40/40 lists of 40 best identical |
| Whole app, person A setup-tuned (`angle_library.py read A 0,0 straight`): one take, F10, 63 list words with F10 | 953 s | **479 s** | 46/46 sentence and 254/254 word readings identical: 12.2%, 3.9%, 69% (F10 84%) |
| Own examples in list mode (`own_examples_app.py --both`) | 73% -> 93% | 73% -> 93% | same |
| App worker, key press to typed text, 10 sentences facing the camera (`worker_check.py`) | 3.8 s | **2.2 s** | same text typed |
| same, face turned 45 deg (turned back to the front) | 5.8 s | 5.8 s | the re-render of the face dominates; unchanged |

So a reading now takes about **2.2 s** after the key press (from 3.8 s on the same
clips; 1280x720 test videos, a 640x480 webcam is a little quicker).

**Twice as fast again: about 1.7 s.** What was left after the key press: write the clip,
decode it again, cut out the mouth and run the video network's first part (about 1 s), then
the rest of the video network (0.2-0.3 s) and the sentence search (1.3 s). Ideas from the
literature and open-source speech toolkits were ranked by expected gain, built in that
order, and kept only when accuracy stayed the same (ESPnet's speed work, arXiv 2012.13006,
and its ONNX export, arXiv 2209.09756: key/value caches and batched beam search; fast
transformer decoding for offline recognition, arXiv 2101.05600; streaming / light visual
front-ends, LiteVSR, arXiv 2312.09727). Two ideas did not help and were dropped (see
"Tried in this round without gain").

1. **The mouth is cut out and the video network's first part runs while you are still
   mouthing** (`live_reader.py`). The crop of frame k needs the face points of frames
   k-6..k+6 and the first part (a 3D convolution 5 frames deep, then a 2D network per frame)
   frames k-2..k+2, so both can run in chunks of 8 frames a few frames behind the camera,
   with the same arithmetic as the reader. After the key press only the last ~8 frames,
   the conformer and the search are left; the clip file is written only if it is needed
   (daily learning, or a face turned far enough to be turned back to the front, which
   re-renders the clip). Checked: the live encoder output is bit-identical to the same
   frames cropped and encoded at once (48 recordings through the app, `app_latency.py
   --check`: largest difference 0.0). The crops now come from the camera frames themselves
   instead of the clip after mp4 compression: 61 clips (`turbo.py pixels`) 16.7% words wrong
   from the clip, 17.9% from the frames (52 read the same, 3 better, 4 worse: noise).
   A webcam's frames are not compressed, so they carry camera noise that mp4 compression
   used to smooth away: with noise like a webcam's added to every frame (`PIXEL_NOISE=2`,
   60 clips) 32.3% from the clip, 30.3% from the frames (50 the same, 4 better, 2 worse).
   `--no-live-crop` turns it off.
2. **The sentence search without per-guess Python loops** (`fast_search.py`). ESPnet's
   batched beam search scores the 40 guesses of a step in one batch, but then splits every
   state (6 decoder layers, 16 language-model layers, the CTC state) into 40 pieces, builds
   40 objects with score dictionaries and stacks them again for the next step; the CTC
   scorer loops over the 40 guesses three times per step. Here every state stays one
   tensor and the guesses that survive are picked with one index; the CTC loops are
   scatter / gather operations. Same arithmetic in the same order: **bit-identical 40-best
   lists** (60/60 clips, 20/20 F10 pairs). `LIPREAD_VSEARCH=0` turns it off.
3. **Key/value cache in the decoder and the language model**: each step computes only the
   newest position instead of all earlier ones again (`LIPREAD_KV=0` turns it off).
4. **The CTC prefix probability as a scan** (log-cumulative-sum over frames) instead of a
   Python loop over the frames (`LIPREAD_CTC_SCAN=0`; relative difference 2e-7). The cache
   changes scores a little more (by up to ~0.4 of scores around -10): the 8-bit layers pick
   their scale from the rows they get, and with the cache they get only the newest position.
   57 of 60 texts and 20 of 20 F10 texts the same, words wrong unchanged.

| Search only, 60 clips + 20 F10 pairs (`tools/bench/turbo.py`) | Seconds per reading | Words wrong, one take / F10 | Same text as before |
|---|---|---|---|
| before | 1.29 | 33.5% / 3.7% | - |
| + vectorized search | 1.16 | 33.5% / 3.7% | 60/60, 20/20 (40-best lists bit-identical) |
| + key/value cache | 0.99 | 33.5% / 3.7% | 57/60, 20/20 |
| **+ CTC scan** | **0.89** | 33.5% / 3.7% | 57/60, 20/20 |
| F8 first letters, 30 clips: before / vectorized / **+ caches** | 2.19 / 1.90 / **0.93** | 5.0% / 5.0% / 5.5% | vectorized 30/30 lists identical; with the caches 28/30 texts |

Through the whole app (`tools/bench/app_latency.py`: the app's own code, the clip's frames
sent at 25 fps as the camera loop sends them, the time from the second F9 to the typed
text), 20 sentences, each also read again as an F10 take:

| Key release to typed text | One take | F10 | Words wrong | Same text |
|---|---|---|---|---|
| before | 3.52 s | 4.22 s | 25.0% | - |
| **now** | **1.72 s** | **2.30 s** | 22.7% | 17/20, F10 18/20 |
| keeping still 1.5 s before the key press (`--pause 1.5`), before | 4.26 s | 4.84 s | 25.0% | - |
| same, **now** | **1.97 s** | **2.52 s** | 28.0% | 16/20, F10 16/20 |

The different texts go both ways (e.g. "We ran out of milk this morning" is now read right,
"I would like some water" became wrong in the pause test): 3 words of 132 fewer wrong
without the pause, 4 more with it (F10: 2 more).

**Unsure readings.** How sure the lip reader is shows in its own 40 best guesses: if
most of their probability (softmax of the scores) is on guesses with the same words as
the answer, it is usually right. Below 50% agreement the app suggests F10 (one take,
free dictation; `Recognizer.confidence`, `UNSURE`). The threshold was chosen on 169
webcam clips and checked on the 69 test clips:

| Clips (untuned model) | Readings flagged | Flagged that were wrong | Words wrong, flagged / not flagged |
|---|---|---|---|
| 169 (threshold chosen here) | 50% | 90% | 50% / 25% |
| person A, 46 test clips | 26% | 75% | 26% / **4%** |
| person B, 23 test clips | 30% | 86% | 41% / 13% |

So a reading that is *not* flagged is usually right, and a flagged one is worth a
second take. With a setup-tuned model fewer readings are flagged (A: 15%, 86% of them
wrong). This is measured on the n-best lists of earlier test runs, not yet on people
using the hint.

### First letters: a hint that removes most errors

Most lip-reading errors are look-alike sounds (p/b/m, t/d/n, f/v...), and those are often
the first sound of a word. Google's SpeakFaster let people with ALS type only the first
letters of a phrase and had a language model expand them; here the lip reader does the
expanding. With F8 the person types the first letter of every word, and the beam search
may only build sentences whose words start with those letters (`scoring.InitialsScorer`,
`Recognizer.with_letters`; tokens that would break the pattern are forbidden at every step,
so it is not just a filter on the usual 40 best guesses). Untuned model
(`tools/bench/initials.py`):

| All 238 webcam clips | Words wrong | Sentences exactly right |
|---|---|---|
| lips only | 31.9% (A 24.1%, B 48.0%) | 40% |
| lips + number of words | 29.1% | 43% |
| lips + first letters, picked from the usual 40 best guesses | 27.2% | 52% |
| **lips + first letters (search restricted to them)** | **11.1%** (A 7.4%, B 18.7%) | **64%** |

| Person A, 23 test sentences | One take | With F10 (2 takes) |
|---|---|---|
| lips only | 11.0% | 4.7% |
| **+ first letters** | **2.4%** | **1.6%** |

What stays wrong are sentences with the same first letters ("the children will play" /
"were playing", "a ride" / "a run"). A reading with letters takes about as long as a
normal one (4-6 s on 4 cores, two takes 6.5 s). It suits people who can type a little;
for everyone else F10 and the phrasebook remain the way to fix a reading.

### Learned phrases: a sentence said again comes out the same

People who dictate with their lips say many things more than once ("Can you help me
please", "Thank you so much"). The app now remembers every text it types
(`data/profiles/<name>/learned.txt`, the 100 most recent; a plain text file, delete a
line to forget it, `--no-learn` turns it off). On the next readings these texts compete
like phrasebook phrases (rule R1, magnet-corrected against the setup recordings) but
with **no bonus**: a learned text is typed only when it fits the lips at least as well as
the free reading with its language-model score. When you press F10, a text learned from
the reading you rejected is forgotten and the new reading is remembered. It needs the
setup recordings (they are the magnet reference); each remembered text adds about
6 ms per reading.

Through the app's reader (`tools/bench/learned_check.py`): person A's 23 test sentences,
all first takes read, then all second takes, untuned:

| | First time a sentence is said | Said again |
|---|---|---|
| without learned phrases | 7.9% | 14.2% |
| **with learned phrases** | 7.9% | **7.1%** (a learned text typed for 21 of 23) |

A replay of all 238 webcam clips in recording order (`tools/bench/auto_phrasebook.py`,
both people) chose the bonus: with no bonus, sentences said before 13.4% -> 8.7% words
wrong and new sentences 33.5% -> 33.9% (2 words). Giving learned texts the phrasebook's
bonus (6) hurt new sentences (35.0%), because a typed text is often not exactly right
and then pulls in other sentences; remembering only confident readings helped repeats
less (11.8% instead of 8.7%). Two limits: a sentence read wrong the first time tends to
come out the same wrong way (press F10 to replace it), and two near-identical sentences
("Could you help me please" / "Can you help me please") can be merged into one.
For texts you want typed exactly, the phrasebook (with its bonus) remains better.

### Learning from daily use

Can the app teach itself from what it reads during normal use, without the person
typing anything? Test (`tools/bench/daily_learn.py`): person A's setup profile read 69
of their other sentence clips as the app would (25.9% words wrong; the 39 readings it
was sure of: 17.9%). Then the setup was tuned again with those clips added, labelled by
the app's own readings, and read the same 46 test clips as before (none of the 69
sentences is among them). Same tuning as the setup (visual part only, 3 runs, 70/30
blend), straight on:

| Tuned on | One take | Two takes (F10) | List words (F10) |
|---|---|---|---|
| Setup only | 12.2% | 3.9% | 69% (84%) |
| + 39 readings it was sure of (built in) | **10.2%** | 3.9% | 70% (86%) |
| + all 69 readings, sure or not | 10.6% | 5.5% | 68% (85%) |
| + all 69 with the true text (for comparison) | 11.0% | 3.9% | 71% (86%) |

Keeping only the readings it was sure of is about as good as being told the true text,
and better than keeping everything (the unsure readings are half wrong and taught it
mistakes: F10 3.9% -> 5.5%). The gain is modest (one take: about 5 words fewer wrong on
the 46 test clips) and was measured on one person. The app now keeps such clips (and the
ones fixed with F10 or F8) and `tools\personalize.py daily <name>` tunes on them (Use, step 10).

### Your own examples (commands, single words)

Idea from LipLearner (2023): let people teach the reader their own commands by recording
them, and match new clips against those recordings. Test
(`tools/bench/own_examples.py`, `own_examples_app.py`): person A's 254 recordings of 63
list words, cut from their test sentences; setup-tuned profile, list mode. The examples
always come from **other** sentences than the clip being read (another take of the same
sentence shares the neighbouring words at the clip edges and made matching look far too
easy: 95%). Matching = distance between the model's encoder outputs, time-warped (DTW),
added to the list-mode score after scaling.

| 37 words recorded in 2+ sentences, 202 clips | Right |
|---|---|
| List mode (as before) | 73% |
| + 1 own example per word | 81% |
| + 2 examples | 87% |
| + 3 examples | 89% |
| + all (about 5 per word) | 94% |
| **Through the app**, 35 words, examples from one half of the sentences, the other half read (~3 per word) | **73% -> 93%** |

When only some list items have examples, the others lose out: through the app with 47
of 63 words covered, words with examples went 65% -> 91% but the rest 82% -> ~32%. So
the app uses examples only when every item has at least one. Not tested: examples
recorded alone (here they are cut from sentences, which should if anything make matching
harder), recordings from another day or light, and combining with a model tuned on the
same words.

### Single letters and spelling

**Test** (`tools/bench/letters.py`): GRID full-face videos of 8 speakers (4 women, 4 men;
the letter is word 4 of every GRID sentence, e.g. "set blue at **f** two now"), 25
letters (GRID has no w). Each letter is cut out with 4 frames on each side, through the
app's own pipeline (face finder, turn-back at >= 25 deg, mouth crop, `Recognizer`), and
scored with the app's list arithmetic. Per speaker and letter, 20 recordings are "the
person's own" (setup) and 10 are read (1,500 per arm and angle, 6 test speakers, +-2.5
points; every choice below was made on 2 other speakers first). Angles were made with
`face_turn.py` as in "Facing the camera from an angle". The magnet reference is the
speaker's own other recordings (GRID speakers have no sound setup; 44 of their other
sentences stand in for it). Limits: the letters are cut from sentences, so the
neighbouring words bleed in (letters mouthed alone are probably easier), and side views
are simulated.

| Camera (yaw, pitch) | List as before | + letter spellings (bee, see, you...) | **+ alphabet recorded 3x** (1 / 2 / 3 takes) | alphabet recorded 10x | same-looking letters counted right (10x) |
|---|---|---|---|---|---|
| straight on (0, 0) | 38% | 43% | **60% / 69% / 73%** | 63% / 70% / 75% | 82% |
| 30 deg to the side (30, 0) | 33% | 36% | **55% / 64% / 67%** | 57% / 66% / 69% | 76% |
| 30 deg to the other side (-30, 0) | 32% | 35% | **52% / 60% / 63%** | 53% / 62% / 66% | 73% |
| 45 deg to the side (45, 0), turned back | 25% | 29% | **44% / 52% / 55%** | 46% / 54% / 58% | 67% |
| 20 deg above (0, 20) | 33% | 38% | **56% / 64% / 67%** | 59% / 66% / 69% | 77% |
| 20 deg below (0, -20) | 34% | 39% | **55% / 63% / 65%** | 57% / 65% / 68% | 78% |

What changed in the app (and is used by spelling, F7):
- **Letter spellings.** A list line may now give several written forms,
  `c = c | see | sea | charlie`; the item scores as its best form (`Recognizer._items`).
  The reader writes "see" or "you" far more readily than a lone "c" or "u":
  38% -> 43% straight on, at every angle.
- **Your own recordings of the alphabet** work twice: as own examples (matched as in
  "Your own examples") and as magnet reference. 3 recordings per letter: 43% -> 60%;
  10: 63% (20 gave no more on the dev speakers). This is the step that matters.
- **Spelling words** (alpha, bravo, charlie...) are in the same list (`spelling.txt`), so
  either can be mouthed. Having them there costs plain letters 1-4 points (58.6% vs
  60.0% straight on); delete the last form of each line to drop them.

**A spelling model tuned on your own letters** (Use, step 7: 20 recordings per letter,
`personalize.py auto` into `spell_model.pth`; used only while spelling, through
`Recognizer.use_spell_reader`). Tested on 2 of the test speakers (s01, s07; 500 reads per
cell, +-4 points), tuned like the app but with one run instead of three averaged (to save
time; three may be steadier). Own examples (10 of the 20 per letter) and magnet as
above:

| Camera (yaw, pitch) | Alphabet 10x, not tuned (1 / 2 / 3 takes) | **+ spelling model** (1 / 2 / 3 takes) | same-looking letters counted right (tuned) |
|---|---|---|---|
| straight on (0, 0) | 62% / 70% / 76% | **76% / 86% / 90%** | 90% |
| 30 deg to the side (30, 0) | 58% / 66% / 69% | **74% / 81% / 88%** | 88% |
| 30 deg to the other side (-30, 0) | 52% / 63% / 69% | **64% / 75% / 81%** | 81% |
| 45 deg to the side (45, 0) | 52% / 59% / 66% | **60% / 70% / 74%** | 78% |
| 20 deg above (0, 20) | 57% / 67% / 71% | **73% / 82% / 89%** | 87% |
| 20 deg below (0, -20) | 57% / 64% / 67% | **70% / 78% / 84%** | 85% |

The best speaker (s07) reached 86% in one take and 96% with three, straight on. With
the tuned model the own examples add little (one take 78% with the magnet alone, 76%
with examples too: noise). The dev speaker (s02) gained the same way (67% -> 76%).

**What does not reach 100%: plain letters, at any angle.** About half of the errors
left (287 of 552 straight on) are letters whose names look the same on the lips; the
sound that differs is made behind the lips: bee/pee; see/dee/ee/gee/tee/zee; you/queue;
ess/ex; ay/aitch/jay/kay; eye/why; el/en. Most common: p->b, d->c, t->c, u->q, s->x.
Counted as right when only a same-looking letter was chosen, the reader is at 82%
straight on (67% at 45 deg; 90% with the spelling model): even a perfect lip reader would
not tell p from b. The best that was measured for plain letters is 90% with the
spelling model and three takes straight on (96% for one speaker); no angle or setup
reached 100%.

**Spelling words are the likely way to 100%** (not measured). "papa" and "bravo", "delta" and "tango" look
different on the lips. GRID has no spelling words, so how well they read could not be
measured here. Record them (Use, step 7: `word_prompts.py spelling.txt --times 3 --last`)
and check how well they read for **you** with
`python tools/bench/spell_check.py` (each recording read as a new take, your other
recordings as examples; per letter and per prompt). On GRID letters this tool gives
exactly the numbers above (s01: 122/250 both ways).

### Context: what was said before

**Can the conversation help pick the words?** With `--listen`, the lip reader's 10 best
guesses are re-ranked by a local text model (Qwen2.5-1.5B) that scores each guess as your
reply to what the other person just said:

```
Other person: How are you today?
Me: I am not feeling well.
```

total = the reader's score + w x log P(guess | their line) + c x number of words.

**Test** (`tools/bench/context_test.py`): 238 webcam clips, 192 different sentences (person
A 24.1%, B 48.0% words wrong today). w and c are fit on one person and tested on the other;
95% intervals by paired bootstrap over clips. The contexts:

- **their line, written by hand** (`tools/bench/partner_lines.tsv`): for each sentence,
  something a person would say just *before* it ("How are you today?" -> "I am not feeling
  well"; "Why is the living room so cold?" -> "I left the window open last night"), never
  a reply to it and with none of its content words (checked by script). Written knowing
  the answer, so this is a good partner whose questions lead to your answers;
- **their line, written by a small model**: the same task given to Qwen2.5-1.5B-Instruct.
  Noisier: about 1 in 10 lines is broken ("Sure, here's a possible response:", refusals)
  and some are replies that give the meaning away ("You're welcome." before "Thank you so
  much");
- **their line, from real chats**: for each sentence, the closest line in three chat
  corpora (DailyDialog, BlendedSkillTalk, EmpatheticDialogues) and the 1-2 lines the other
  speaker said before it. Real conversation, but our sentences are not from those chats,
  so the lines lead to them only loosely;
- **your sentences**: your 1-3 sentences before, as the app typed them (with their errors);
- **topic**: one of 12 (health, food and drink, home, family, travel, weather, shopping,
  work, school, free time, pets, greetings), the one under which the sentence is likeliest;
- **wrong**: the same kind of context taken from another sentence: what happens when the
  speech recognizer mishears or the conversation has moved on.

| Context (10 best guesses, weights from the other person) | WER (A / B) | vs no context | right vs wrong context |
|---|---|---|---|
| the reader alone (today) | 31.9% (24.1 / 48.0) | | |
| text model, no context | 30.2% (22.6 / 45.7) | | |
| **their line, written by hand** | **26.7% (18.2 / 44.2)** | **[-5.2, -1.8]** | **26.7% vs 30.2% [-5.2, -1.9]** |
| their line, written by a small model | 27.7% (19.1 / 45.3) | [-3.9, -1.0] | 27.7% vs 30.3% [-3.9, -1.3] |
| ... + your sentences | 27.9% | [-3.7, -0.9] | |
| ... + topic | 27.5% | [-4.2, -1.3] | |
| their line, from real chats | 30.1% | [-1.2, +1.2] | 30.1% vs 30.7% [-2.4, +1.3] |
| your sentences | 31.0% | [-0.3, +2.2] | |
| topic | 30.2% | [-0.8, +0.9] | 30.2% vs 30.5% [-0.8, +0.4] |
| best possible (the right sentence among the 10) | 21.1% | | |

- **A line from the other person that leads to your answer helps**: about 1 in 6 wrong
  words go away (31.9% -> 26.7%; 60 clips better, 15 worse), and the gain comes from what
  the line says: the same lines under other sentences give 30.2%.
- **A wrong line does no harm**: 30.2%, the same as the text model with no context and not
  worse than today's reader. A misheard line or a change of subject costs nothing.
- **Your own sentences and the topic add nothing**, alone or on top of their line. Lines
  from real chats that only loosely lead to the sentence add nothing either: the gain
  needs a line your answer actually responds to, as in a real exchange.
- **The model size matters.** Qwen2.5-0.5B could not use the context (small-model line
  30.5% vs wrong 31.0%; no context 31.7%). Re-ranking the 40 best guesses instead of 10
  gave the same gain (28.5% vs wrong 30.5%) at 4x the time; the best 5 gave 28.4%, the
  best 7 28.0% (small-model lines).
- **Two takes (F10)**, person A, 23 sentences said twice (127 words, `eval2`, small-model
  lines): 7.1% -> 3.9% words wrong with their line (3.1% with the 32-bit model); a wrong
  line 3.9%, no context 4.7%. Too few words to tell these apart, but no harm.
- **Settings in the app** (`context.py`): w 0.7, c +2 (fit on all clips with the
  small-model lines; with the hand-written lines they give 26.6% and a wrong line 29.0%),
  the best 10 guesses, the other person's last line from the last 3 minutes. Nothing is
  loaded without `--listen`, and nothing changes until the other person has said something.

| Text model (10 guesses, 4 threads) | memory | time added per reading (bench / through the app) | WER, hand-written line (weights from the other person / app weights) |
|---|---|---|---|
| 32-bit (default with 16 GB of memory or more) | 6.3 GB | 1.2 s (1.4 s limited to AVX2) / 1.4-2.0 s | 26.7% / 26.6% |
| 8-bit, down-projections 32-bit (default below 16 GB; `--context-int8`) | 3.6 GB | 0.8 s (0.8 s limited to AVX2) / 0.7-1.1 s | 27.4% / 27.2% (vs 32-bit [+0.1, +1.2]) |
| 8-bit, all layers | 2.4 GB | 0.6 s | small-model lines 28.7% vs 26.9% at 32-bit [+0.7, +2.8] |
| bfloat16 | 3.3 GB | 0.4 s, but 100 s without bfloat16 hardware (most laptops) | the same picks as 32-bit (no context) |

Through the app (`tools/bench/worker_check.py --context`, person A's 5 clips with
hand-written lines), "I'd like to meet you" became "Nice to meet you" (said: "Hi, nice to
meet you") and "I'm not feeling well" became "I am not feeling well" (said); the other
readings were the same.

**Real conditions: a tuned reader, and their line heard by Whisper** (`tools/bench/context_app.py`).
The tests above used cached guess lists of the untuned reader and the lines as text. Here,
the app's own code runs end to end:
- the 69 test clips (person A 23 sentences x 2 takes, person B 23, none of them used for
  tuning) are read by the app's `Recognizer`, untuned or tuned on the person's setup
  recordings (as after the first-time setup; person B's tuned with one run instead of
  three);
- the hand-written lines are spoken by a local voice (`facebook/mms-tts-eng`) with a room
  echo and pink noise 20 dB or 10 dB below the voice (a quiet room / a busy cafe), and
  written down by `listen.py` with the app's settings (`base.en`).

| Whisper `base.en` on their lines | words wrong | seconds per line |
|---|---|---|
| no noise (echo only) | 6.7% | 0.8 |
| noise 20 dB below the voice | 8.6% | 0.8 |
| noise 10 dB below the voice | 13.4% (`small.en`: 8.3%, 2 s) | 0.8 |

(Part of these are spellings: "10" for "ten", "traveling", "check".)

| Reader (69 clips, one take, app weights) | no line | written line | Whisper, 20 dB | Whisper, 10 dB | wrong line |
|---|---|---|---|---|---|
| **tuned** | 16.4% (A 12.6, B 24.2) | **12.7%** [-6.7, -1.1] | **11.6%** [-8.0, -2.0] | **12.7%** [-6.7, -1.1] | 14.8% [-4.7, +1.6] |
| tuned, 8-bit text model | 16.4% | 13.0% [-6.4, -0.8] | 12.2% [-7.4, -1.6] | 13.0% [-6.5, -0.8] | 15.3% [-4.4, +2.2] |
| untuned | 15.9% (A 11.0, B 25.8) | 14.8% [-4.8, +3.3] | 14.6% [-5.1, +2.9] | 15.6% [-4.0, +4.0] | 15.6% [-3.8, +3.7] |
| tuned, two takes (F10), A's 23 sentences | 3.9% | 4.7% | 4.7% | 4.7% | 4.7% |

- **With the tuned reader that a real user has, their line removes about 1 in 4 wrong
  words** (16.4% -> 12.7%; person B 24.2% -> 17.7%), and **Whisper's transcripts keep
  all of it**, even in noise: a word misheard here and there barely changes which of your
  guesses fits. A wrong line: 14.8%, no harm.
- **Untuned**, on these 69 clips (easier than the 238: 15.9% instead of 31.9%), the gain
  is small and within noise. On the same 69 clips the cached lists gave 14.6% -> 10.6%
  with the line, but 10.8% with the text model alone, so on easy clips the line adds
  little.
- **F10**: one sentence of 23 got worse in every condition, a wrong line included ("Hi
  nice to meet you" -> "Nice to meet you": the text model prefers the shorter sentence);
  the cached lists gave one better (`eval2`). So: no effect on two takes.
- **Time through the app**: +1.35 s per reading (32-bit), +0.85 s (8-bit); Whisper
  writes their line in ~0.8 s, while you are still mouthing your answer.
- Using the text model only on unsure readings (the "Not sure" measure) did not help:
  the gains also come from confident readings (238 clips: 26.6% always, 27.4% below 0.7
  confidence).

**Limits.** The other person's lines are written by hand, spoken by a synthetic voice
with synthetic noise: no recordings of real conversations with lip videos were available.
A real partner's lines will often lead less clearly to your answer than the hand-written
ones (the 238-clip test: between the 26.7% of those and the 30.1% of loosely related chat
lines), and a real room and voice may be harder for Whisper than this. Since a wrong line
does no harm, the risk is only a smaller gain.

### Tried in this round without gain

| Idea | Result |
|---|---|
| Read the clip faster or slower (frames re-sampled x0.8-x1.25; people mouth slowly for a lip reader), 69 test clips, `tools/bench/tempo.py` | normal speed best for both people: A 11.0% (x0.9 12.2%, x1.1 14.6%), B 25.8% (x0.9 42.7%, x1.1 32.3%) |
| Keep ~0.5 s from before the key press (pre-roll), `tools/bench/edges.py` | not needed: cutting 0.2 / 0.4 s from the start changed nothing (A 11.0%, B 25.8% / 24.2%); still frames added at the edges A 11.0% -> 13.4% |
| When unsure, offer the 3 best guesses to pick from (238 clips) | the right sentence among them: 12% -> 21% of unsure readings; a second take (F10) helps far more |
| Bonus for words the person typed before (personal vocabulary), `tools/bench/vocab_cache.py` | uncorrected text: 31.9% -> 32.0-38.7% (worse); even perfectly corrected text 31.4% at best (noise) |
| Low-rank tuning of the setup (LoRA, rank 8 / 32 on the last 3 visual blocks) instead of full tuning, `tools/bench/lora_test.py` (`personalize.py --lora`) | person A one take 12.2% -> 10.6% / 10.2%, F10 3.9% -> 4.7% / 3.9%, but list words 69% (F10 84%) -> 66% (75%) / 68% (79%); person B one take 23.4% -> 27.4% (rank 32; untuned 25.0%) - not built in |
| Conversation-style language model: the built-in one tuned on 302k sentences from everyday chats (DailyDialog, BlendedSkillTalk, EmpatheticDialogues; our 11 test sentences that appear in them removed), 4000 steps, `tools/bench/convo_lm.py` + `tools/tune_lm.py` | it learned the style (chat-text perplexity 58 -> 35) but readings did not improve: 238 clips 31.9% -> 31.9% (weight and mix chosen on the other person), tuned person A 10.2% -> 10.6%, tuned person B 21.8% -> 20.2% (23 clips: one or two words) |
| Letters: an item's forms combined (log-sum-exp) instead of the best form | dev speakers 64.4% -> 65.2%, within noise; best form kept (simpler) |
| Letters: magnet weight 0.5 / 1.5 instead of 1.0 | dev 64.4% -> 62.2% / 61.8% |
| Letters: the alphabet recorded at the angle the camera will be at (examples and magnet) | 30 deg 54.9% -> 54.3%, 45 deg 44.4% -> 44.9% |
| Letters without own recordings: a magnet reference from other people's letters | dev 46.4% -> 54.8% (setup magnet -> others' letters), but recording the alphabet 3 times gives 64.4%; tied to the model's version, not built in |
| Context: your own sentences before (as typed, with their errors) in the text model's prompt, `tools/bench/context_test.py` | 31.0% vs 30.2% without them [-0.3, +2.2]; with the other person's line (small-model lines) 27.9% vs 27.7% |
| Context: a topic ("at the doctor"; 12 topics) | 30.2% vs 30.2% [-0.8, +0.9]; with the other person's line (small-model lines) 27.5% vs 27.7% (kept as `--topic`: harmless) |
| Context: the other person's line taken from real chats (closest match in DailyDialog, BlendedSkillTalk, EmpatheticDialogues) | 30.1% vs 30.2% [-1.2, +1.2]: these lines lead only loosely to our sentences |
| Context with a smaller text model (Qwen2.5-0.5B) | the right line 30.5% vs a wrong one 31.0%: it cannot use the context |
| The text model in 8 bits everywhere / bfloat16 | 8-bit: 28.7% vs 26.9% [+0.7, +2.8]; bfloat16: same picks but 100 s per reading without bfloat16 hardware |
| Speed: the language model scored in a second thread while the decoder runs (`turbo.py`) | slower: with 4 cores each the two threads compete (search 0.89 -> 1.32 s); with 2 cores each the search takes 1.02 s and the video network 0.47 -> 0.80 s (reading in all 1.36 -> 1.82 s) |
| Speed: start reading before the key press, as soon as the mouth stops moving (the mouth's movement measured from the live crops) | camera noise in the still frames looks like movement: with a 1.5 s still pause (noise like a webcam's) the end of the movement was found in 0 of 20 recordings, and trying cost CPU while recording (1.97 -> 3.05 s); a threshold adapted to each clip put the end anywhere from inside the last word to deep in the pause. Not built in |
| Speed: read only up to the end of the mouth's movement (+ 2-12 frames), 60 test clips (`turbo.py trim`) | the test clips end where the mouth stops: 33.5-33.7% at every margin (15% movement threshold); cutting deeper (25%) 33.0-34.2%: noise |
| Context only on unsure readings (confidence below a threshold) | 238 clips: 26.6% always vs 27.4% below 0.7 / 28.3% below 0.5: the gains also come from confident readings |

### Re-running the tests

```
python tools/bench/prepare.py data/bench/webcam.tsv data/cache/base      # mouth crops + encoder output
python tools/bench/decode.py data/cache/base all data/bench/nbest.json    # n-best lists
python tools/bench/sentences.py report data/bench/nbest.json              # WER, oracle, error types
bash tools/bench/daily_learn.sh                                          # learning from daily use
python tools/bench/own_examples.py; python tools/bench/own_examples_app.py --both   # own examples
python tools/bench/fusion.py data/cache/base data/bench/nbest.json        # several takes
python tools/bench/phrasebook.py matrix ... ; python tools/bench/phrasebook.py eval ...
python tools/bench/listmode.py scores ... ; python tools/bench/grid_words.py scores ...
python tools/bench/webcam_words.py cut|scores|eval ...                   # words cut from webcam sentences
python tools/bench/library_test.py webcam|grid ...                        # sound library look-alike check
python tools/bench/calibrate.py ...                                       # video calibration from the library
python tools/bench/angle_sweep.py data/bench/angles.json "0,0 30,0 45,0 0,-20" [--front]   # off-camera angles
python tools/bench/front_gate.py ; python tools/bench/check_calib.py <ids>              # turn-back gate, live check
tools/bench/angle_library.sh ; python tools/bench/angle_library.py summary data/bench/angle_library.json  # angles after the setup
python tools/bench/speed.py base q8all beam20 ; python tools/bench/live_faces_check.py   # speed
LIPREAD_FAST=0 python tools/bench/fast_check.py run base ; python tools/bench/fast_check.py run fast ; python tools/bench/fast_check.py compare base fast   # faster search
python tools/bench/fast_check.py files ; python tools/bench/live_turn_check.py ; python tools/bench/worker_check.py   # decode once, live turn angle, app worker
python tools/bench/turbo.py prep ; LIPREAD_VSEARCH=0 LIPREAD_KV=0 LIPREAD_CTC_SCAN=0 python tools/bench/turbo.py run base ; python tools/bench/turbo.py run fast ; python tools/bench/turbo.py compare base fast   # vectorized search, caches
python tools/bench/turbo.py pixels 60 ; PIXEL_NOISE=2 python tools/bench/turbo.py pixels 60 ; python tools/bench/turbo.py profile   # live crops vs the written clip, where the time goes
LAT_TAG=before LIPREAD_VSEARCH=0 LIPREAD_KV=0 LIPREAD_CTC_SCAN=0 python tools/bench/app_latency.py --n 20 --again --no-live-crop ; LAT_TAG=after python tools/bench/app_latency.py --n 20 --again [--pause 1.5] [--check]   # whole app
python tools/bench/auto_phrasebook.py data/bench/pb_auto.npz data/bench/nbest.json ; python tools/bench/learned_check.py  # learned phrases
python tools/bench/initials.py ; python tools/bench/initials.py --takes                     # first letters
python tools/bench/letters.py cut|refs|render <angle>|read base <angle>|tune <spk> --runs 1|summary ; python tools/bench/spell_check.py --grid s01   # single letters
python tools/bench/context_test.py contexts ; python tools/bench/context_test.py topics --model Qwen/Qwen2.5-1.5B ; python tools/bench/context_test.py partner_q ; python tools/bench/context_test.py partner_h   # contexts
python tools/bench/context_test.py score --model Qwen/Qwen2.5-1.5B [--int8] --topn 10 --ctx none,partner_h,partner_h_wrong,partner_q,... ; python tools/bench/context_test.py eval --model Qwen/Qwen2.5-1.5B --topn 10   # what was said before
python tools/bench/context_test.py fit --model Qwen/Qwen2.5-1.5B --ctx partner_q --topn 10 ; python tools/bench/context_test.py eval2 --model Qwen/Qwen2.5-1.5B --topn 10 ; python tools/bench/context_speed.py [--int8]   # app weights, F10, speed
python tools/bench/context_app.py tts ; python tools/bench/context_app.py whisper [--model small.en] ; python tools/bench/context_app.py read untuned|tuned [--int8] ; python tools/bench/context_app.py eval   # real conditions
python tools/bench/worker_check.py --context [--context-int8] --partner "This is my friend Sam.|You look a bit lost. Is everything okay?|Can I get you anything to drink?|Here, I brought you a little gift.|How are you today?"   # through the app worker
python tools/bench/tempo.py ; python tools/bench/edges.py ; python tools/bench/vocab_cache.py data/bench/nbest.json      # tried without gain
```

Each script's docstring explains its inputs. `manifest.tsv` = `<id>\t<video>\t<text>`.

## Changes compared to Chaplin

| Problem in Chaplin | Fix here |
|---|---|
| Newest torch / torchvision / av / mediapipe break it | versions pinned in `requirements.txt` |
| Records at 213x160 pixels with heavy JPEG compression | records at full camera resolution |
| Records 16 fps, model expects 25 fps (speech looks 1.5x faster) | every clip is re-timed to exactly 25 fps |
| No help with lighting or camera position | live check: dark, too far, turned away, camera too low / high (angle judged before distance, over ~2 s) |
| Faces seen from the side read badly (simulated 45 deg: 56% words wrong) | the face is turned back to the front when the side turn is >= 25 deg: 35% |
| Needs Ollama + a 2.5 GB AI model for text cleanup | cleanup is optional; it did not improve accuracy in tests |
| Alt opens the menu bar in many Windows programs | default hotkey is F9 |
| One reading per utterance; a wrong reading can only be retyped | F10 reads another take of the same utterance together with the first and replaces the text |
| (this repo) `pipelines/data/` was missing from git because `.gitignore` had `data/` | restored; the ignore rule is now `/data/` |
| Tuning only on sentences; single words gained little (41% -> 51%) | `tools/word_prompts.py` + tuning on the list words: 41% -> 87% (letters 37% -> 66%, 78% with F10) |
| Setup recordings only made a text report | sound library: picture + fingerprint of every sound per person, look-alike words named in `--list`, visual-only tuning of the setup, 3 runs averaged, blended 70/30 with the original (through the app: two takes 5.5% -> 4.7%, list words 65% -> 69%) |
| A reading took ~6 s on a laptop CPU | 8-bit model + face found during recording: ~3.5 s; then a search that stops when its answer is settled, the clip decoded once and the face turn measured during recording: ~2.2 s, identical text; then the mouth cut out and the video network's first part run during recording, and a vectorized search with key/value caches: ~1.7 s |
| A wrong reading could only be fixed by mouthing it again or retyping it | F8 + the first letter of each word: read again with that hint (all clips 31.9% -> 11.1% words wrong; person A with F10 1.6%) |
| Commands could only be taught by recording each 20 times and tuning | own examples: record each list item ~3 times, list mode matches against them (through the app 73% -> 93% right) |
| No way to type a name or a single letter | F7 spelling: letter names (with their spellings: bee, see, you) or spelling words, read against your own recordings of the alphabet (single letters straight on 38% -> 60%, 76% with a spelling model tuned on your letters; 45 deg 25% -> 44% / 60%) |
| The model never improved after the setup | learn from daily use: well-read clips are kept and `personalize.py daily` tunes on them (person A one take 12.2% -> 10.2%) |
| A sentence said again could come out differently each time | learned phrases: what was typed before is typed again when it fits (said again: 14.2% -> 7.1% words wrong) |
| No hint when a reading is probably wrong | "Not sure - press F10" when the 40 best guesses disagree (3 in 4 flagged readings are wrong) |
| (this repo) `--file` read 30 fps phone/camera videos as 25 fps | re-timed to 25 fps in gray: 12.2% -> 11.0% words wrong |
| (this repo) tuning cached a 30 MB table per clip and needed ~11 GB of memory | only the needed part is kept: ~0.5 MB per clip, 5.5 GB peak |
| (this repo) every profile saved the whole model twice (2 GB per person) | only the tuned part is saved: ~340 MB per person, same readings (`personalize.py shrink` for older profiles) |
| Each sentence was read on its own, whatever had just been said to you | `--listen`: the other person's last line (local Whisper) re-ranks the 10 best guesses with a local text model (238 clips: 31.9% -> 26.7% words wrong when your sentence answers their line; tuned reader, their line heard by Whisper: 16.4% -> 11.6-12.7%; a wrong line does no harm) |

## Licenses

The app is adapted from Chaplin, MIT license (see `third_party/CHAPLIN_LICENSE`;
the exact Chaplin commit is in `third_party/CHAPLIN_COMMIT`). Model code in `pipelines/` and
`espnet/` is Apache 2.0 (Imperial College London / ESPnet).
**The downloaded model weights were trained on LRS3 and are for
non-commercial research use only.** Selling this product would require
retraining on data you have rights to.
