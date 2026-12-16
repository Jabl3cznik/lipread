# Lipread

**Type English by mouthing words to your webcam.** Lipread runs on your PC. Preview what it understood, try another take, and choose what goes into your document.

[![Download Windows ZIP](https://img.shields.io/badge/Download_Windows_ZIP-Review_preview-116B54?style=for-the-badge)](https://github.com/Jabl3cznik/lipread/releases/download/v0.1.0-preview.1/Lipread-Windows.zip)
[![Checks](https://github.com/Jabl3cznik/lipread/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/Jabl3cznik/lipread/actions/workflows/checks.yml)

[Download ZIP](https://github.com/Jabl3cznik/lipread/releases/download/v0.1.0-preview.1/Lipread-Windows.zip) · [User guide](docs/guide.md) · [Troubleshooting](docs/guide.md#troubleshooting) · [Benchmarks](docs/benchmarks.md) · [Release notes](CHANGELOG.md)

> **Research preview** · English · 64-bit Windows · Webcam required · CPU supported.
> The downloadable models are restricted to non-commercial research. Read the [terms](NOTICE.md) before installing.

## Start in Windows

1. **Extract** the ZIP to a writable folder. Open the extracted **Lipread** folder.
2. **Install once** by double-clicking `INSTALL.bat`. Keep the folder in place. Setup uses Windows App Installer (winget) and downloads Python 3.12, packages and model files. Allow several GB and an internet connection.
3. **Double-click `REVIEW.bat`** for a first try without enrollment. Open a blank Notepad document next to the camera preview.
4. When you see **Ready**, press **F9**, mouth “Can you help me please”, then press **F9** again. Check the preview. Click inside Notepad and press **F6** to type.

You can also use GitHub’s **Code → Download ZIP** on main. The files are inside the extracted `lipread-main` folder.

## Choose a workflow

| In review mode | Key |
| --- | --- |
| Start or finish a sentence | **F9** |
| See the next guess | **F4** |
| Repeat the same sentence before accepting | **F10** to start and finish |
| Discard without typing | **F5** |
| Type the selected guess in the focused window | **F6** |

For **immediate typing**, launch `START.bat`. It offers personal setup and types each result automatically. In this mode **F10** replaces the previous reading, **F8** lets you supply first letters, and **F7** toggles spelling. To quit either mode, focus the camera window and press **Q**.

[Personal training](docs/guide.md#personal-tuning-with-your-own-sentences) · [Phrasebooks](docs/guide.md#phrasebook-your-own-phrases-typed-exactly) · [Word lists](docs/guide.md#tuning-for-a-word-list)

## How accurate is it?

The app’s historical tests used two people’s webcam recordings. On the same **238 clips**, supplying the first letter of each word helped substantially.

| Input | Word score | Entire sentence exactly right |
| --- | ---: | ---: |
| Webcam alone, untuned | 68.1% | 40% |
| Webcam and correct first letters (F8 in immediate mode) | 88.9% | 64% |

Word score is 100% minus word error rate. Extra words, missing words and substitutions all count as errors. On a separate set of 23 sentences from one person, repeating the sentence increased the untuned score from **89.8% to 92.9%**. These results predate the review controls. Individual results vary.

[See comparisons for training, names, word lists and conversational context](docs/benchmarks.md)

## Privacy and safety

- Try a blank editor first. Check the cursor before typing. Avoid password fields, terminals and safety-critical communication. Similar lip movements can produce very different words.
- Ordinary dictation uses temporary clips and displays guesses in the console. Learning, daily clip retention and microphone use are off by default. Existing data stays on disk.
- Personal setup saves recordings and derived data under `data/profiles/<user>/`. Explicit `--record` saves training material under `data/my_recordings/`. Back up profiles before upgrading.
- Optional `--listen` uses local microphone transcription. Get consent first. Optional `--cleanup` sends text to the configured Ollama endpoint, including guesses you may discard.

## Project

[Run tests](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md) · [Development history](docs/history.md)

Built on [Chaplin](https://github.com/amanvirparhar/chaplin), [Auto-AVSR](https://github.com/mpc001/auto_avsr) and [ESPnet](https://github.com/espnet/espnet). Original Lipread contributions are unlicensed pending review. See [attribution and restrictions](NOTICE.md).
