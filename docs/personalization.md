# Personalization

Lipread becomes much more accurate when it knows **who** is speaking and **what** they are likely to say. This page covers both: tuning the model to one person, and giving it the phrases, patterns and word lists they use.

Commands run from the Lipread folder in Command Prompt. On Linux, replace `.venv\Scripts\python.exe` with `python` and `START.bat` with `python -m lipread`.

- [Profiles](#profiles)
- [First-time setup](#first-time-setup)
- [Tune the model to a person](#tune-the-model-to-a-person)
- [Phrasebook](#phrasebook)
- [Sentence patterns](#sentence-patterns)
- [Contacts](#contacts)
- [Word lists and commands](#word-lists-and-commands)
- [Spelling](#spelling)
- [Learned phrases](#learned-phrases)
- [Learn from daily use](#learn-from-daily-use)
- [Tune on your own sentences](#tune-on-your-own-sentences)

## Profiles

Each person has a profile folder at `data\profiles\<name>\`. Select a profile with `--user`:

```bat
START.bat --user Anna
```

A profile can contain:

| File | Purpose |
| --- | --- |
| `clips\`, `clips.tsv`, `manifest.tsv` | First-time setup recordings |
| `report.txt` | Which sounds are read well for this person |
| `library.pt`, `library.png`, `library.txt` | Personal sound library |
| `model.pth`, `model_full.pth` | Tuned model, loaded automatically |
| `spell_model.pth` | Optional model tuned for spelling only |
| `phrases.txt`, `templates.txt`, `contacts.txt` | Phrasebook, sentence patterns and names |
| `learned.txt` | Learned phrases (only with `--learn`) |
| `daily\` | Kept dictation clips (only with `--daily`) |

Profiles hold face recordings and text; treat them as personal data. See [Privacy](privacy.md).

## First-time setup

The first time someone uses Lipread, the camera window offers a setup that takes about 15 minutes. For each of the 44 sounds of English, it asks for three short recordings:

1. the sound on its own, e.g. /θ/: *"tongue between your teeth, blow: thhh"*;
2. an example word: *"thin"*;
3. a sentence full of that sound: *"I think three things are worth it"*.

| Key | Action |
| --- | --- |
| <kbd>F9</kbd> | Start or stop a recording |
| <kbd>R</kbd> | Redo the last recording |
| <kbd>N</kbd> | Skip a sound |
| <kbd>Q</kbd> | Pause; the setup continues where you stopped next time |
| <kbd>S</kbd> | Skip the whole setup (on the welcome screen) |

`--setup` runs or continues the setup later, `--skip-setup` hides it, and `--report` remakes the report.

When the setup is finished, Lipread writes `report.txt`, which lists the sounds the lip reader reads well for that person and the ones it does not. Sounds made at the back of the mouth (/k/, /g/, /ŋ/, /h/) are marked as hard to see for everyone.

### Sound library

From the same recordings, Lipread builds a personal sound library. For every sound, it keeps a picture of the person's mouth and a fingerprint of how the lip reader sees it. `library.txt` lists the sounds that look most alike for this person. With `--list`, Lipread also warns about list words that look alike for them, so you can replace one of a pair. To rebuild the library:

```bat
.venv\Scripts\python.exe -m lipread.sound_library data\profiles\<name>
```

## Tune the model to a person

After the setup, tune the model on its recordings. This takes 10–30 minutes and about 6 GB of free memory:

```bat
.venv\Scripts\python.exe tools\personalize.py auto data\profiles\<name>\manifest.tsv data\profiles\<name>\model.pth
```

From then on, Lipread loads `model.pth` automatically for that person.

The setup mixes single words with sentences, so `auto` tunes only the visual part of the model: how the person's lips look, not which sentences they say. Tuning the whole model on these recordings gained nothing. It runs three times and averages the results, because a single run on so few recordings is unreliable. It then saves two files:

- `model.pth`: a blend of 70% tuned and 30% original weights, used for dictation;
- `model_full.pth`: the full-strength model, used for list mode.

Both files store only the tuned part of the model, about 170 MB each instead of 1 GB. To shrink profiles made before this change:

```bat
.venv\Scripts\python.exe tools\personalize.py shrink data\profiles\<name>\model.pth data\profiles\<name>\model_full.pth
```

Expect a modest gain. For one test speaker, two takes went from 5.5% to 4.7% words wrong and list words from 65% to 69% right. Recording the words you actually use, as described below, has a much larger effect.

## Phrasebook

Put the things you say often in `data\profiles\<name>\phrases.txt`, one per line. Start from [`examples/phrases.txt`](../examples/phrases.txt). When a phrase fits your lips about as well as the free reading, it is typed exactly as written, punctuation included. Anything else is still dictated normally.

With the setup recordings available, the phrasebook uses a "magnet" correction that makes it much more reliable. When everything said was in the phrasebook, 3.7% of words were wrong, and every phrase that was typed was exactly right. When three quarters of what was said was in the phrasebook, 11.5% were wrong.

`--phrase-margin` controls how readily phrases are used. The default is 10; try 15 if your phrases are almost always right, or 6 if wrong phrases appear. Use `--phrases FILE` to load a different file.

## Sentence patterns

For sentences you say in many variations, put patterns in `data\profiles\<name>\templates.txt`. Start from [`examples/templates.txt`](../examples/templates.txt):

```text
I would like {a glass of water|a cup of tea|a coffee}
{Call|Text} {Anna|Tom|my mother} {now|later|tonight}
```

The lip reader then only has to choose between the options, which is far more accurate than reading open English. On GRID sentences, errors went from 101% words wrong to 17.3%. When the best sentence of a pattern fits about as well as the free reading, it is typed exactly. Use `--templates FILE` to load a different file.

## Contacts

Names you use often go in `data\profiles\<name>\contacts.txt`, one per line. They get a small bonus inside sentences, so they are recognized more often. Use `--contacts FILE` to load a different file.

## Word lists and commands

List mode always answers with one item from a list, for example single words, commands or names:

```bat
START.bat --list words.txt
```

### Quick way: your own examples

Record every item of the list about three times; this takes a few minutes:

```bat
.venv\Scripts\python.exe tools\word_prompts.py words.txt --times 3 > data\word_prompts.txt
START.bat --record data\word_prompts.txt
```

Then run `START.bat --list words.txt`. List mode compares each new clip with your own recordings of each item. For one speaker with 35 words, this raised accuracy from 73% to 93% right. The examples are used once every item has at least one recording; until then, Lipread names the missing items. Single words from the setup count as examples too.

### Most accurate: tune on the list words

Tuning on recordings of the list words themselves doubled single-word accuracy in testing, from 41% to 87% right.

1. Make a recording script with every word 20 times, shuffled. Eight times also works, but look-alike words gain a lot from more recordings.
   ```bat
   .venv\Scripts\python.exe tools\word_prompts.py words.txt --times 20 > data\word_prompts.txt
   ```
2. Move any older recordings out of `data\my_recordings`, then record the script: `START.bat --record data\word_prompts.txt`. Press F9, mouth the word, press F9.
3. Tune a separate model, so that free dictation keeps its own:
   ```bat
   .venv\Scripts\python.exe tools\personalize.py auto data\my_recordings\manifest.tsv data\words_model.pth
   ```
4. Use it: `START.bat --list words.txt --weights data\words_model.pth`. If a word comes out wrong, press F10 and mouth it again. With two takes, accuracy rose from 87% to 93% on GRID words.

## Spelling

Spelling (<kbd>F7</kbd>, see [Usage](usage.md#spell-a-word-f7)) reads letters against your own recordings of the alphabet. Record it a few times first:

```bat
.venv\Scripts\python.exe tools\word_prompts.py lipread\resources\spelling.txt --times 3 --last > data\spell_prompts.txt
START.bat --record data\spell_prompts.txt
```

With `--last`, the prompts are the spelling words (*alpha, bravo, …*); without it, they are the letter names. For the best results, record each letter 20 times instead, into an empty `data\my_recordings` folder, and tune a model used only for spelling. This takes about 30 minutes, and dictation keeps its own model:

```bat
.venv\Scripts\python.exe tools\personalize.py auto data\my_recordings\manifest.tsv data\profiles\<name>\spell_model.pth
```

Lipread loads `spell_model.pth` automatically. This second reader uses about 0.7 GB more memory. Single letters read straight on went from 38% right to 60% with recordings, and to 76% with a spelling model. See `--spell-case` and `--spell-weights` in the [option reference](configuration.md).

## Learned phrases

With `--learn`, Lipread remembers the texts it types in `data\profiles\<name>\learned.txt`, keeping the 100 most recent. When you say the same sentence again, it tends to come out the same way. For one speaker, sentences said a second time went from 14.2% to 7.1% words wrong.

- `learned.txt` is a plain text file: delete a line to forget it.
- Pressing F10 forgets the text learned from the reading you rejected.
- Learned phrases need the setup recordings, and they have no bonus. For texts that must be typed exactly, use the phrasebook.

Learning is off by default.

## Learn from daily use

With `--daily`, Lipread keeps each clip it read well, together with the text that ended up typed after any F10 or F8, in `data\profiles\<name>\daily\`. It drops single takes it was unsure about. Once 30 or more clips are kept, it suggests tuning again. Close Lipread and run:

```bat
.venv\Scripts\python.exe tools\personalize.py daily <name>
```

This takes 10–30 minutes and tunes on the setup recordings plus the kept clips. For one speaker, single takes went from 12.2% to 10.2% words wrong.

Lipread cannot tell when you fix a reading by retyping it yourself. Delete the line for such a clip from `daily\daily.tsv`, or use `--no-daily` while testing. Clip retention is off by default.

## Tune on your own sentences

Tuning on about 100 of your own sentences was the largest gain for free dictation in testing: one speaker went from 27.6% to 18.7% words wrong.

1. **Record.** Each sentence appears at the bottom of the camera window. Press F9, mouth it, press F9, and the next one appears. Clips are saved to `data\my_recordings`. You can stop with Q and continue later.
   ```bat
   START.bat --record examples\sentences.txt
   ```
2. **Prepare and tune.** This needs about 6 GB of free memory and takes 10–30 minutes.
   ```bat
   .venv\Scripts\python.exe tools\personalize.py prepare data\my_recordings\manifest.tsv data\cache
   ```
   Split the clip IDs (`me_0001`, `me_0002`, …) into `train.txt` (about 85%) and `val.txt` (the rest), one ID per line, then run:
   ```bat
   .venv\Scripts\python.exe tools\personalize.py train data\cache train.txt val.txt data\my_model.pth
   ```
3. **Use** the model: `START.bat --weights data\my_model.pth`.
