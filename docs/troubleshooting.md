# Troubleshooting

If a problem is not covered here, [open an issue](https://github.com/Jabl3cznik/lipread/issues/new/choose). Include your Windows version, the command you ran and the error text. Leave out recordings and private paths.

## Installation

**`winget` or `uv` is not found.** Install or update Microsoft's **App Installer** from the Microsoft Store, open a new Command Prompt and run `INSTALL.bat` again.

**"Move the existing .venv aside".** An environment from an older version uses a different Python version. Rename or delete the `.venv` folder in the Lipread folder, then run `INSTALL.bat` again.

**Package installation fails.** Copy the red error text and include it in an issue. The installer can be re-run safely after fixing the cause.

## Model download

**The download fails or stops.** Check that your network allows HTTPS access to `huggingface.co`, its download hosts and `raw.githubusercontent.com`, then run the installer again. Completed files are not downloaded again.

**Verification fails repeatedly.** Report the file name and the error message. Do not edit the checksums: they protect against damaged or replaced files.

**"Model files are missing".** Run `.venv\Scripts\python.exe -m lipread.download` from the Lipread folder.

## Camera

**No camera picture.** Close other apps that use the camera, check Windows **Settings → Privacy & security → Camera** and allow desktop apps, then try `START.bat --camera 1` for a second device.

**The status never says Ready.** Follow the orange message: add light in front of you, move closer, or raise or lower the camera to eye level.

## Recognition

**Readings are slow.** Try `START.bat --fast`, which is about 2.7 times quicker and slightly less accurate. Close other heavy programs. On very slow computers that drop camera frames, add `--no-live-faces`.

**Readings are often wrong.** See the [tips for good results](usage.md#tips-for-good-results). Use F10 to repeat a sentence and F8 to give first letters, and consider [personal tuning](personalization.md). To compare settings repeatably, read a consented, front-facing clip with `.venv\Scripts\python.exe -m lipread --file clip.mp4`.

**The text goes to the wrong window, or a menu opens.** Lipread types wherever the focus is. Click into the target window before pressing F9. Avoid `<alt>` as a hotkey: pressing Alt alone opens the menu bar in many Windows programs.

## Conversation context

**`--listen` reports missing packages.** Install them with `uv pip install --python .venv\Scripts\python.exe -r requirements-listen.txt`.

**`--listen` is slow or runs out of memory.** Add `--context-int8` to use 3.6 GB instead of 6.3 GB, or use `--listen-model tiny.en`.

## After upgrading

**The desktop shortcut no longer works.** Run `INSTALL.bat` again to recreate it for the current version.

**Learned phrases or daily clips are no longer used.** Both are opt-in. Add `--learn` or `--daily` to your command or shortcut. Your existing data was kept.
