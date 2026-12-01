# Lipread

Silent dictation: mouth words in front of your webcam and they are typed
wherever your cursor is. Like voice dictation, but without sound.

Built on [Chaplin](https://github.com/amanvirparhar/chaplin) (MIT) and the
[Auto-AVSR](https://github.com/mpc001/auto_avsr) lip-reading model.

## Install (Windows)

1. Download this repository as a ZIP from GitHub (green **Code** button, then
   **Download ZIP**) and unzip it, for example to `C:\Users\<you>\lipread`.
2. Double-click **`INSTALL.bat`**. Click **Yes** if Windows asks for permission.
   It downloads about 5 GB, so it takes 20-40 minutes.
3. When it says **Done**, double-click **Start Lipread** on your Desktop.

## Use

1. Wait for the camera window. The text at the top must say **Ready** (green).
   If it shows an orange message ("Too dark", "Move closer", ...), fix that first.
2. Click into the program you want to type in (Notepad, Word, a browser...).
3. Press **F9**, mouth a sentence slowly and clearly, press **F9** again.
4. A second or two later the text is typed at your cursor.
5. To quit: click the camera window and press **Q**.

The black window shows `RAW` (what the lip reader saw) and `TYPED` (after the
cleanup AI). Options, added after `lipread_app.py` (or after `START.bat`):

| Option | What it does |
|---|---|
| `--hotkey "<alt>"` | use another hotkey |
| `--no-cleanup` | type the raw lip-reading text, skip the cleanup AI |
| `--enhance` | contrast boost for dim rooms |
| `--camera 1` | use your second camera |
| `--file clip.mp4` | read a video file and print the text |

## Tips for good results

- Light **in front** of your face, not behind you.
- Camera at **eye level**, face filling a good part of the picture.
- Mouth clearly and a little slower than normal. Pause before and after.
- Sentences of at least one second. Very short words alone are hard.

## Make it learn your face (personal tuning)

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

## Changes compared to Chaplin

| Problem in Chaplin | Fix here |
|---|---|
| Newest torch / torchvision / av / mediapipe break it | versions pinned in `requirements.txt` |
| Records at 213x160 pixels with heavy JPEG compression | records at full camera resolution |
| Records 16 fps, model expects 25 fps (speech looks 1.5x faster) | every clip is re-timed to exactly 25 fps |
| No help with lighting or camera position | live check: dark, too far, turned away |
| Types nothing if Ollama is not running | falls back to the raw text |
| Alt opens the menu bar in many Windows programs | default hotkey is F9 |

## Licenses

The app is adapted from Chaplin, MIT license (see `third_party/CHAPLIN_LICENSE`;
the exact Chaplin commit is in `third_party/CHAPLIN_COMMIT`). Model code in `pipelines/` and
`espnet/` is Apache 2.0 (Imperial College London / ESPnet).
**The downloaded model weights were trained on LRS3 and are for
non-commercial research use only.** Selling this product would require
retraining on data you have rights to.
