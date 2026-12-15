<h1 align="center">Lipread</h1>

<p align="center">
  <strong>Type by mouthing words to a webcam.</strong><br>
  Local visual speech recognition for people who cannot use their voice or who need silent dictation.
</p>

<p align="center">
  <a href="https://github.com/Jabl3cznik/lipread/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Jabl3cznik/lipread/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB">
  <img alt="Platform: Windows" src="https://img.shields.io/badge/platform-Windows-0078D6">
  <img alt="Status: research preview" src="https://img.shields.io/badge/status-research%20preview-orange">
  <a href="NOTICE.md"><img alt="License: under review" src="https://img.shields.io/badge/license-under%20review-lightgrey"></a>
</p>

<p align="center">
  <a href="docs/installation.md">Install</a> ·
  <a href="docs/usage.md">Usage</a> ·
  <a href="docs/personalization.md">Personalization</a> ·
  <a href="docs/configuration.md">Options</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

Lipread watches your mouth through a webcam, reads what you say without any sound, and types its best guess into whichever window has focus. Recognition runs entirely on your own computer, and a normal laptop CPU is enough.

> [!IMPORTANT]
> Lipread is research software. Different words can look identical on the lips, so review the text before sending it. Do not use it for passwords, terminals or safety-critical communication. The supplied model weights are restricted to non-commercial research; see [NOTICE.md](NOTICE.md).

## Features

- **Dictation into any app**: press F9, mouth a sentence, press F9 again. The text appears at your cursor about two seconds later.
- **Fast corrections**: repeat a sentence (F10) to read both takes together, or type the first letter of each word (F8) to narrow the guess.
- **Spelling mode** (F7) for names and single letters, read against your own recordings of the alphabet.
- **Personal tuning**: a 15-minute guided setup records the sounds of English, and one command tunes the model to your face.
- **Phrasebooks, sentence patterns and word lists**: when the vocabulary is known, recognition becomes much more accurate.
- **Conversation context** (optional): with `--listen`, local speech recognition hears the other person, and their last line helps choose your reply.
- **Live camera check**: warnings for poor lighting, distance and camera angle before you record, and faces seen from the side are turned back to the front.
- **Private by default**: clip retention, phrase learning and the microphone stay off until you turn them on.

## Quick start

You need a 64-bit Windows PC with a webcam, Microsoft's App Installer (winget), internet access during setup, and several gigabytes of free disk space. No GPU is required.

1. Download the repository (**Code → Download ZIP**) and extract it to a writable folder.
2. Double-click **`INSTALL.bat`**. It installs Python 3.12 with [uv](https://github.com/astral-sh/uv), the dependencies and the models (about 3 GB, 15–30 minutes), then creates a **Start Lipread** shortcut on your desktop.
3. Start Lipread from the shortcut. On first launch it offers a 15-minute personal setup. To try it straight away, run `START.bat --skip-setup` from a Command Prompt in the folder instead.
4. Wait until the camera window shows **Ready**. Click into Notepad, press **F9**, mouth *"Can you help me please"*, then press **F9** again.

See the [installation guide](docs/installation.md) for details, the developer setup on Linux and how to upgrade.

## Controls

| Key | Action |
| --- | --- |
| <kbd>F9</kbd> | Start or finish a take |
| <kbd>F10</kbd> | Mouth the same sentence again: all takes are read together and the typed text is replaced |
| <kbd>F8</kbd> | Type the first letter of each word as a hint, e.g. `cyhmp` for *"Can you help me please"* |
| <kbd>F7</kbd> | Toggle spelling mode: one letter per take |
| <kbd>Q</kbd> | Quit (with the camera window focused) |

All keys can be changed; see the [option reference](docs/configuration.md).

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[Face mesh and<br>mouth crop at 25 fps]
    B --> C[Visual speech encoder<br>Auto-AVSR conformer]
    C --> D[Beam search<br>CTC + language model]
    D --> E[Phrasebook, patterns,<br>learned phrases, context]
    E --> F[Typed text]
```

While you record, Lipread finds your face, cuts out the mouth and runs the first part of the network. When you press the key again, only the rest of the network and the sentence search are left, so a reading takes about 1.7–2.2 seconds on a 4-core laptop CPU. The [architecture overview](docs/architecture.md) describes each stage and its module.

## Accuracy

Word error rate (WER) is the share of words read wrong; lower is better.

| Scenario | WER |
| --- | --- |
| Free dictation, one take, no personal tuning (238 webcam clips) | 31.9% |
| Two takes of the same sentence (F10), 23 sentences | 7.1% |
| First-letter hint (F8), all clips | 11.1% |
| Everything said is in the phrasebook, no tuning | 3.7% |

These results come from the author's own testing on public webcam recordings and two volunteers, not from an independent evaluation. Results depend heavily on the speaker, lighting, camera and vocabulary. Methods, sample sizes and limitations are in [the benchmarks](docs/benchmarks.md).

## Privacy

Ordinary dictation keeps clips only in a temporary folder and deletes them after reading. Personal setup recordings and tuned models are saved under `data/profiles/<user>/`. Clip retention (`--daily`), phrase learning (`--learn`) and the microphone (`--listen`) are off unless you turn them on. Lipread types into whichever window has focus, so keep the focus where you expect it. Read the [privacy guide](docs/privacy.md) before recording other people.

## Documentation

| Guide | Contents |
| --- | --- |
| [Installation](docs/installation.md) | Requirements, Windows installer, developer setup, upgrading |
| [Usage](docs/usage.md) | Dictation, corrections, spelling, conversation context, tips |
| [Personalization](docs/personalization.md) | Profiles, setup, tuning, phrasebooks, sentence patterns, word lists |
| [Option reference](docs/configuration.md) | Every command-line option |
| [Privacy](docs/privacy.md) | What is stored, where, and how to remove it |
| [Troubleshooting](docs/troubleshooting.md) | Installer, camera, download and performance problems |
| [Architecture](docs/architecture.md) | Pipeline, modules and design constraints |
| [Benchmarks](docs/benchmarks.md) | Experiments, results and how to re-run them |

## Project status

Lipread is a research preview maintained by one developer. Windows is the primary platform, and Linux is used for development and CI. Planned work is in the [roadmap](ROADMAP.md), and changes are recorded in the [changelog](CHANGELOG.md).

Bug reports and feedback are welcome through [issues](https://github.com/Jabl3cznik/lipread/issues). Code contributions are on hold until the rights review below is complete; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Lipread builds on:

- [Chaplin](https://github.com/amanvirparhar/chaplin) by Amanvir Parhar (MIT), the real-time lip-reading app it started from ([what changed](docs/changes-from-chaplin.md));
- [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Pingchuan Ma et al. (Apache 2.0), which provides the visual speech recognition model and pipeline;
- [ESPnet](https://github.com/espnet/espnet) (Apache 2.0), which provides the transformer, CTC and beam-search components;
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) for face landmarks.

## License

Lipread's original code has **no license grant yet**, pending a rights review. Public access does not grant permission to reuse or redistribute it. Third-party components keep their own licenses (MIT and Apache 2.0), and the model weights have separate non-commercial terms. See [NOTICE.md](NOTICE.md) for details.
