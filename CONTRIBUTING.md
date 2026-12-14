# Working on Lipread

Start with [the rights notice](NOTICE.md). While code licensing is under review, please use issues for feedback and do not submit code. Never upload personal video, transcripts, model files or profile folders.

## Reproduce the checks

Use Python 3.12 from the repository root. For a minimal, camera-free test on Windows, run these commands in Command Prompt.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install numpy==1.26.4 opencv-contrib-python==4.11.0.86
python -m unittest discover -s tests -p test_app.py -v
```

On Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate` instead of the first two commands. The full install needs a C compiler and Linux input headers for evdev. Use `CC=gcc` if Python expects an unavailable clang.

For the full camera-free suite, run the following in the activated environment. If the Windows installer created the environment without pip, replace `python -m pip` with `uv pip`.

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python lipread_app.py --help
python -m unittest discover -s tests -v
```

These checks cover the command line, temporary clips, keyboard input, downloads, face detection and profiles. They do not download speech weights. Linux is a test target. Windows is the primary desktop target.

## Architecture and manual verification

- `lipread_app.py` coordinates hotkeys, live feedback and the recognition worker. `app_config.py` defines command options.
- `recording.py` resamples frames to 25 fps. `live_reader.py` can start processing while recording.
- `reader_setup.py` selects profile data. `recognizer.py` uses the visual encoder and beam search, then `text_output.py` formats the result.
- `daily.py` manages optional clip retention. Enrollment and explicit training have separate storage.

For model testing, review the [terms](NOTICE.md), run `python download_models.py`, then `python lipread_app.py --file path/to/consented.mp4`. Check start, repeat, correction, spelling and quit in a blank editor. Compare retention with and without each opt-in using a fresh test profile. Keep test recordings private.

For recognition changes compare the same clips, model hashes, settings and hardware before and after. Report word error rate, sample size, median end-of-take latency and peak memory. See [benchmark prerequisites](docs/benchmarks.md#re-running-the-tests). Historical private data is unavailable from a fresh clone.
