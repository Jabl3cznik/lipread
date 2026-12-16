# Lipread user guide

Run commands from the repository root in Command Prompt. See [privacy and licensing](../README.md) before recording and [benchmarks](benchmarks.md) for historical results.

## Install (Windows)

1. Download this repository as a ZIP from GitHub (green **Code** button, then
   **Download ZIP**) and unzip it, for example to `C:\Users\<you>\lipread`.
2. Double-click **`INSTALL.bat`**. Click **Yes** if Windows asks for permission.
   It downloads about 3 GB, so it takes 15-30 minutes.
3. When it says **Done**, open **REVIEW.bat** in the extracted folder to preview guesses. The **Start Lipread** desktop shortcut uses immediate typing and offers personal setup.

## Review before typing

Double-click `REVIEW.bat` or run `START.bat --review --skip-setup` to try this in a blank editor. Omit `--skip-setup` for personal setup. Keep the camera window visible beside the editor.

1. Press **F9**, mouth a sentence, and press **F9** again. The camera panel shows one draft and the number of choices. “Check wording” means the reader is uncertain.
2. **F4** cycles through distinct guesses. **F10** starts and finishes another take of the same words. If the retry is empty, the last draft stays available.
3. **F5** discards the draft. To keep it, focus the destination and press **F6** once. Lipread types the selected text and a space wherever the cursor is. Wait for confirmation before moving the cursor.
4. Start the next sentence with **F9**. While a draft is pending, F9 cannot overwrite it. Closing the session drops an unaccepted draft.

Review mode works with webcam dictation and word lists. F7 spelling and F8 first-letter editing require ordinary mode. F10 works only before acceptance in review mode. Reserve F4 through F6 for review. On Windows Lipread consumes those unmodified shortcuts while a draft is pending. Other platforms may also pass them to the focused application.

Preview text appears on screen and the first guess appears in the console. With `--learn`, only accepted text is learned. With `--daily`, only the final accepted take and selected wording are kept, even for an uncertain guess. List mode keeps no daily clips. Optional `--cleanup` processes the first guess before preview. It may send that text to your configured Ollama endpoint even if you later discard it.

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
   With `--learn`, the app remembers what it typed: say a sentence again later and it tends to come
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
   uv pip install --python .venv\Scripts\python.exe -r requirements-listen.txt
   START.bat --listen
   ```
   It needs 6.3 GB more memory and adds 1.5-2 s to each reading (4-core CPU); on computers
   with less than 16 GB it uses an 8-bit text model: 3.6 GB and ~1 s, slightly less accurate.
   Add `--topic "at the doctor"` if you like (no measurable gain in tests, no harm either).
9. To quit: click the camera window and press **Q**.
10. **Optional daily tuning (`--daily`).** Only with this flag, the app keeps each clip it read well, with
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
| `--review` | check each webcam result before typing it |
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
| `--learn` | use and remember dictated phrases (off by default) |
| `--daily` | keep selected clips and transcripts for tuning (off by default) |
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

## Troubleshooting

If the camera returns no frames for five seconds, Lipread ends the session. Reconnect the webcam, close any other app using it and start Lipread again.

- **No winget or uv** — install or update Microsoft's App Installer, reopen Command Prompt and run `INSTALL.bat` again. If a previous environment uses another Python version, move the local `.venv` aside first.
- **Model download fails** — check HTTPS access to Hugging Face, its download hosts and raw.githubusercontent.com. Retry the installer. If verification keeps failing, report the filename and error without private paths. Do not edit the checksums.
- **No camera** — close other video apps, check Windows camera access for desktop apps and try `START.bat --camera 1` for a second device.
- **Slow readings** — try `START.bat --fast`. This trades some accuracy for speed. For a repeatable file test use `.venv\Scripts\python.exe lipread_app.py --file "my-clip.mp4"` with a consented, front-facing clip.
- **New version** — preserve your private data folder separately before upgrading. Existing profiles remain usable. Enable `--learn` to reuse learned phrases. Enable `--daily` only if you want to collect new training clips.
