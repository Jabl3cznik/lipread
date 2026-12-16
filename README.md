# Lipread

**Type English by mouthing words to a webcam.** Lipread runs visual speech recognition on your computer and types its best guess into the active window. It can help people who cannot use their voice or who prefer silent dictation.

Try a short sentence in a blank text editor. If the result is wrong, repeat it or give the first letter of each word. A personal phrasebook can help with recurring requests and names.

> **Research software.** Different words can look identical on the lips. Review the output before sending it. Avoid password fields, terminals and safety-critical communication. The supplied model download is restricted to non-commercial research.

## Start on Windows

Use a 64-bit Windows PC with a webcam, App Installer (winget) and internet access for setup. CPU inference works without a dedicated GPU. Allow several GB for dependencies and models.

1. Choose **Code → Download ZIP** on the branch containing the application. Extract it to a writable folder.
2. Run **INSTALL.bat**. It sets up Python 3.12 with uv, installs packages, downloads the models and creates a desktop launcher.
3. For a first try without enrollment, open Command Prompt in the extracted folder and run `START.bat --skip-setup`. The desktop launcher offers personal setup instead.
4. Face the camera in good light. Wait for **Ready**, click into Notepad, press **F9**, mouth “Can you help me please”, then press **F9** again. Keep the cursor in place until the text appears.

| Key | Action |
| --- | --- |
| F9 | Start or finish a take |
| F10 | Repeat the same sentence and replace the previous result |
| F8 | Start and finish a first-letter hint, such as `cyhmp` for the example above |
| F7 | Toggle spelling mode for one letter per take |
| Q | Quit with the camera window focused |

**Prefer to check each guess first?** Run `START.bat --review --skip-setup`. Record with F9. Use F4 to see another guess, F10 to retry, or F5 to discard. Focus the destination and press F6 to type. [Review controls and privacy](docs/guide.md#review-before-typing).

If setup fails, see [troubleshooting](docs/guide.md#troubleshooting). For personal training, microphone context, phrasebooks and all command options, open the [user guide](docs/guide.md).

## Privacy and upgrades

Ordinary dictation uses temporary clips and prints guesses in the console. The app types into whichever window has focus. Keep your console, screen and recordings private.

- **New defaults** — automatic phrase learning and clip retention are off. Use `START.bat --learn` to read and update learned phrases, `START.bat --daily` to keep selected clips with transcripts for tuning, or both flags together. Existing data stays on disk.
- **Personal setup** saves recordings and derived data under `data/profiles/<user>/`. Explicit `--record` saves training material under `data/my_recordings/`. Close the app before removing unwanted files. Back up profiles first if you need your tuned model.
- **Optional microphone** — `--listen` uses local speech recognition for conversational context. Get consent first. Optional `--cleanup` sends text to the configured Ollama endpoint. Check its address before enabling it.

## Accuracy and development

Historical testing reported **31.9% word error rate** for untuned free dictation on 238 webcam clips. Personal training, repeated takes and constrained vocabularies change the task and results. See [methods and limitations](docs/benchmarks.md).

[Contribute and run tests](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Changes](CHANGELOG.md) · [Security](SECURITY.md)

## Credits and terms

Built on [Chaplin](https://github.com/amanvirparhar/chaplin), [Auto-AVSR](https://github.com/mpc001/auto_avsr) and [ESPnet](https://github.com/espnet/espnet). Original Lipread contributions are unlicensed pending review. See [licensing and model restrictions](NOTICE.md) and [development history](docs/history.md).
