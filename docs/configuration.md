# Option reference

Pass options after `START.bat` on Windows, or after `python -m lipread` (or `lipread`) on Linux:

```bat
START.bat --user Anna --fast
```

`python -m lipread --help` prints the same list. Paths such as `data/profiles/<user>/` are relative to the Lipread folder.

## Keys

| Option | Default | Description |
| --- | --- | --- |
| `--hotkey KEY` | `<f9>` | Start and finish a take. Uses [pynput](https://pynput.readthedocs.io/) syntax, e.g. `<f9>`, `<alt>`, `<ctrl>+<alt>+l`. |
| `--again-key KEY` | `<f10>` | Record another take of the last sentence; all takes are read together and the typed text is replaced. `""` turns it off. |
| `--letters-key KEY` | `<f8>` | First-letter hint for the last reading. `""` turns it off. |
| `--spell-key KEY` | `<f7>` | Toggle spelling mode. `""` turns it off. |

## Profile and personal data

| Option | Default | Description |
| --- | --- | --- |
| `--user NAME` | `default` | Profile to use. Each person records their own setup. |
| `--setup` | off | Run or continue the first-time sound setup now. |
| `--skip-setup` | off | Do not offer the first-time setup. |
| `--report` | off | Remake the sound report and sound library for `--user`, then exit. |
| `--weights FILE` | `data/profiles/<user>/model.pth` if present | Personal model made by `tools/personalize.py`. |
| `--learn` / `--no-learn` | off | Use and remember typed phrases in the profile. |
| `--daily` / `--no-daily` | off | Keep well-read dictation clips and their text for later tuning. |
| `--record FILE` | — | Recording mode: show each sentence of `FILE` and save clips to `data/my_recordings` for tuning. |

## Vocabulary

| Option | Default | Description |
| --- | --- | --- |
| `--phrases FILE` | `data/profiles/<user>/phrases.txt` if present | Phrasebook, one phrase per line, typed exactly when it matches. |
| `--phrase-margin N` | `10` | How readily phrases are used; higher means more often. Try 15 if your phrases are almost always right, or 6 if wrong phrases appear. |
| `--templates FILE` | `data/profiles/<user>/templates.txt` if present | Sentence patterns such as `{call\|text} {Anna\|Tom} {now\|tonight}`. |
| `--contacts FILE` | `data/profiles/<user>/contacts.txt` if present | Names, one per line, recognized more often inside sentences. |
| `--list FILE` | — | List mode: always answer with one item of the list, for single words, commands or names. |

See [Personalization](personalization.md) for file formats and results.

## Spelling

| Option | Default | Description |
| --- | --- | --- |
| `--spell-weights FILE` | `data/profiles/<user>/spell_model.pth` if present | Model tuned on your alphabet recordings, used only for spelling. Uses about 0.7 GB more memory. |
| `--spell-case MODE` | `name` | `name`: first letter capitalized; `lower`: all lower case; `upper`: all capitals. |

## Camera and recognition

| Option | Default | Description |
| --- | --- | --- |
| `--camera N` | `0` | Camera number, if you have more than one. |
| `--enhance` | off | Contrast boost for dim rooms. |
| `--fast` | off | About 2.7 times quicker, slightly less accurate (smaller beam search). |
| `--full-precision` | off | Do not use the 8-bit model: 1.6 times slower, with the same accuracy in testing. |
| `--no-live-faces` | off | Find the face after recording instead of during it, for slow computers that drop camera frames. |
| `--no-live-crop` | off | Cut out the mouth after recording instead of during it. Readings are slower. |
| `--no-turn-back` | off | Do not turn a face seen from the side back to the front before reading. |
| `--mirror` | off | Also read the mirrored video and average. No clear gain in testing. |
| `--file FILE [FILE ...]` | — | Read video files instead of the camera, print the text and exit. Several files are read together as takes of the same sentence. |

## Conversation context

These options need the packages in `requirements-listen.txt`; see [Installation](installation.md#optional-conversation-context).

| Option | Default | Description |
| --- | --- | --- |
| `--listen` | off | Write down what the other person says (microphone, local Whisper, never saved) and use their last line to choose your words. |
| `--listen-model NAME` | `base.en` | Whisper model: `tiny.en` (fastest), `base.en` or `small.en` (most accurate). |
| `--topic TEXT` | — | What the conversation is about, e.g. `"at the doctor"`. No measurable gain in testing. |
| `--context-model NAME` | `Qwen/Qwen2.5-1.5B` | Hugging Face text model that judges which guess answers the other person. |
| `--context-int8` | auto | Use the text model in 8 bits even with 16 GB of memory or more: 3.6 GB instead of 6.3 GB, a little faster and slightly less accurate. |
| `--context-full-precision` | auto | Use the text model in 32 bits even with less than 16 GB of memory. |
| `--no-context` | off | Turn `--listen` and `--topic` off without removing them from a shortcut. |

## Text cleanup

| Option | Default | Description |
| --- | --- | --- |
| `--cleanup` | off | Pass the text through an [Ollama](https://ollama.com) model. It did not improve accuracy in testing. Check which Ollama endpoint is configured before enabling it. |
| `--cleanup-model NAME` | `qwen3:4b` | Ollama model used by `--cleanup`. |

## Other

| Option | Description |
| --- | --- |
| `--version` | Print the version and exit. |
| `-h`, `--help` | Print the option list and exit. |

## Environment variables

Some optimizations can be switched off for comparisons. They are meant for benchmarking, not everyday use:

| Variable | Effect when set to `0` |
| --- | --- |
| `LIPREAD_FAST` | Disable shared cross-attention and the exact early stop in the sentence search. |
| `LIPREAD_FAST_KV` | Disable only the shared cross-attention keys and values. |
| `LIPREAD_FAST_STOP` | Disable the exact early stop and the vectorized search. |
| `LIPREAD_VSEARCH` | Use ESPnet's original beam search instead of the vectorized search. |
| `LIPREAD_KV` | Disable the key/value cache in the decoder and language model. |
| `LIPREAD_CTC_SCAN` | Run the CTC forward recursion as a loop instead of a scan. |
