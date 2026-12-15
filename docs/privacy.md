# Privacy

Lipread processes video of your face, and optionally audio of the people around you. It is designed to keep that data on your computer and to store as little of it as possible.

## Defaults

| Feature | Default | What it stores |
| --- | --- | --- |
| Dictation | always on | Clips in a temporary folder, deleted after reading |
| First-time setup | offered on first launch | Setup recordings in the profile |
| `--record` | off | Training clips and their text in `data/my_recordings/` |
| `--learn` | **off** | Typed texts in `data/profiles/<user>/learned.txt` |
| `--daily` | **off** | Well-read clips and their text in `data/profiles/<user>/daily/` |
| `--listen` | **off** | Nothing: audio and transcripts are kept in memory only |
| `--cleanup` | **off** | Nothing locally, but sends text to an Ollama server |

Retention and microphone features are opt-in, and upgrading never turns them on. Existing data stays where it is when you upgrade.

## Where data lives

All personal data is under the `data` folder inside the Lipread folder:

```text
data/
├── profiles/<user>/   setup recordings, sound library, tuned models, phrasebooks,
│                      learned phrases (--learn), kept clips (--daily)
├── my_recordings/     clips made with --record
└── cache/             caches made by the tuning and benchmark tools
```

During dictation, clips are written to a temporary folder whose name starts with `lipread_`, in the system's temporary directory, and removed when Lipread closes. After a crash or a forced shutdown, that folder may be left behind; close Lipread before deleting it.

## What leaves your computer

- **Installation** downloads packages from PyPI and model files from Hugging Face and GitHub.
- `--listen` downloads the Whisper and text models from Hugging Face the first time; after that, recognition runs locally.
- `--cleanup` sends each reading to the Ollama server configured on your computer. That server is local by default, but it can be configured to be a remote machine. Check its address before enabling cleanup.

Recognition itself never sends video, audio or text anywhere.

## Things to keep in mind

- **Lipread types into whichever window has focus.** Keep the focus where you expect it, and avoid password fields and terminals.
- **The console shows everything you dictate**, including other likely readings. Keep it private, and be careful when sharing your screen.
- **Consent.** Ask before recording another person's face, and before using `--listen` around other people.
- **Sharing data.** Never attach recordings, profiles, transcripts or model files to public issues. See [SECURITY.md](../SECURITY.md) for sensitive reports.

## Removing data

Close Lipread first. Then delete:

- a whole profile: `data\profiles\<user>\`;
- learned phrases: `learned.txt` in the profile, or single lines from it;
- kept daily clips: the profile's `daily\` folder;
- training recordings: `data\my_recordings\`.

Back up a profile first if you want to keep its tuned model. Optional `--listen` models are cached by Hugging Face, usually in `%USERPROFILE%\.cache\huggingface`.
