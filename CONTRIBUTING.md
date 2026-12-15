# Contributing to Lipread

Thank you for your interest in Lipread. Please read this guide and [NOTICE.md](NOTICE.md) before you start.

## Current status: feedback welcome, code on hold

Lipread's original code has no license grant while its rights review is in progress. Until contribution terms are settled:

- **Welcome**: bug reports, reproducible problems, documentation feedback, accessibility feedback and feature ideas, through [issues](https://github.com/Jabl3cznik/lipread/issues/new/choose).
- **On hold**: pull requests with code. Please describe the change in an issue instead.

Never upload personal video, transcripts, model files or profile folders, in issues or anywhere else in the repository. Use synthetic examples. For security problems, follow [SECURITY.md](SECURITY.md).

## Development setup

Use Python 3.12 from the repository root.

**Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The full install needs a C compiler and the Linux input headers, for `evdev`. Set `CC=gcc` if Python expects a compiler that is not installed.

**Windows**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```

Then run the same `pip install` commands. If the environment was created by `INSTALL.bat` without pip, use `uv pip` instead of `python -m pip`.

**Minimal setup.** To run only `tests/test_app.py` without PyTorch, install just NumPy and OpenCV:

```sh
python -m pip install numpy==1.26.4 opencv-contrib-python==4.11.0.86
python -m unittest discover -s tests -p test_app.py -v
```

## Checks

Run these before sending a change. CI runs the same checks on Linux and Windows.

```sh
ruff check .
python -m pip check
python -m lipread --help
python -m unittest discover -s tests -v
```

The tests are model-free. They cover the command line, temporary clips, keyboard input, downloads, face detection and profiles, using synthetic fixtures. They download no speech weights and need no camera or display.

A model-free suite cannot establish accuracy or latency. If a change affects recognition, also follow the [manual verification](#manual-verification) steps, and say clearly in your report which hardware checks you did not run.

## Guidelines

- **Privacy defaults.** Phrase learning (`--learn`), clip retention (`--daily`) and the microphone (`--listen`) must stay opt-in, and upgrades must not enable them. Personal data, profiles, downloads and generated caches stay out of Git.
- **Headless-safe imports.** Importing `lipread` or `lipread.app` must not import the camera, keyboard or model libraries. Import `pynput`, `mediapipe`, the recognizer and optional packages inside the functions that use them.
- **Documentation.** When you add or change a command-line option in `lipread/cli.py`, update [docs/configuration.md](docs/configuration.md) and any affected guide. Note user-visible changes in [CHANGELOG.md](CHANGELOG.md) under *Unreleased*.
- **Upstream code.** `espnet/` and `pipelines/` are vendored. Keep changes there minimal, and keep their license notices and the separate licensing terms in [NOTICE.md](NOTICE.md) and `third_party/`.
- **Tests.** Use synthetic fixtures: generated frames, temporary folders and mocked downloads. Never use real recordings.
- **Style.** Code is checked with [ruff](https://docs.astral.sh/ruff/), configured in `pyproject.toml`, with a line length of 120.

## Project layout

See [docs/architecture.md](docs/architecture.md) for the pipeline and a description of each module. In short:

- `lipread/app.py` coordinates the camera loop, hotkeys, live feedback and the recognition worker. `lipread/cli.py` defines the options.
- `lipread/recording.py` re-times frames to 25 fps, and `lipread/live_reader.py` processes them while recording.
- `lipread/reader_setup.py` loads a user's profile. `lipread/recognizer.py` runs the visual encoder and beam search, and `lipread/text_output.py` formats the result.
- `lipread/daily.py` manages opt-in clip retention. Enrollment and explicit training recordings are stored separately.

## Manual verification

For changes that affect the live app or recognition:

1. Review the model terms in [NOTICE.md](NOTICE.md) and run `python -m lipread.download`.
2. Run `python -m lipread --file path/to/consented.mp4` on a clip you are allowed to use.
3. In a blank editor, check start (F9), repeat (F10), first letters (F8), spelling (F7) and quit (Q).
4. Using a fresh test profile, compare what is kept on disk with and without each opt-in.
5. Keep test recordings private.

For recognition changes, compare the same clips, model hashes, settings and hardware before and after. Report the word error rate, sample size, median end-of-take latency and peak memory. See [Re-running the tests](docs/benchmarks.md#re-running-the-tests). The historical private data is not available from a fresh clone.

## Reporting issues

Use the [issue forms](https://github.com/Jabl3cznik/lipread/issues/new/choose). Include the commit or version (`python -m lipread --version`), operating system, Python version, camera type and the options you used, and describe how to reproduce the problem with synthetic input.

## Code of conduct

This project follows its [code of conduct](CODE_OF_CONDUCT.md). By participating, you agree to uphold it.
