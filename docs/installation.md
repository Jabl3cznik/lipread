# Installation

Lipread runs from a folder on your computer: the application, its models and your personal data all live in that folder. Windows is the supported desktop platform. Linux works for development and testing.

## Requirements

| | |
| --- | --- |
| Operating system | 64-bit Windows (desktop use); Linux (development, CI) |
| Python | 3.12 (the Windows installer sets it up for you) |
| Hardware | A webcam and a 4-core CPU; no GPU required |
| Memory | About 2.5 GB for dictation; about 6 GB free while tuning a personal model; `--listen` needs 3.6–6.3 GB more |
| Disk | Several GB: packages plus about 1.2 GB of models |
| Network | Needed during installation, to reach PyPI, Hugging Face and raw.githubusercontent.com |

## Windows

1. Download the repository from GitHub (**Code → Download ZIP**) and extract it to a folder you can write to, for example `C:\Users\<you>\lipread`.
2. Double-click **`INSTALL.bat`**. Click **Yes** if Windows asks for permission.
3. When it says **Done**, start Lipread with the **Start Lipread** shortcut on your desktop, or with `START.bat` in the folder.

The installer can be run again safely: it skips the steps that are already done. In order, it:

1. installs [uv](https://github.com/astral-sh/uv) with winget, if it is missing;
2. creates a Python 3.12 environment in `.venv` and installs [`requirements.txt`](../requirements.txt);
3. downloads the model files with `python -m lipread.download` and checks their SHA-256 digests;
4. creates the **Start Lipread** shortcut on your desktop.

The installer script is [`scripts/install_windows.ps1`](../scripts/install_windows.ps1).

### Optional: conversation context

`--listen` needs extra packages (about 3.2 GB of downloads on first use):

```bat
uv pip install --python .venv\Scripts\python.exe -r requirements-listen.txt
```

### Optional: text cleanup

`--cleanup` passes the text through a model served by [Ollama](https://ollama.com), which you install separately. It did not improve accuracy in testing, so it is off by default.

## Linux and developer setup

Use Python 3.12 from the repository root. You also need a C compiler and the Linux input headers, which `pynput` needs to build `evdev`. If Python expects a compiler that is not installed, set `CC=gcc`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m lipread.download
python -m lipread --help
```

The editable install (`-e .`) adds a `lipread` command, which is the same as `python -m lipread`. Lipread always runs from the checkout: models are read from `benchmarks/`, and user data is written to `data/`.

To run the tests, see [CONTRIBUTING.md](../CONTRIBUTING.md#development-setup).

## Model files

`python -m lipread.download` fetches about 1.2 GB into `benchmarks/`:

| File | Source | Used for |
| --- | --- | --- |
| Visual speech model (`LRS3_V_WER19.1`) | [Hugging Face](https://huggingface.co/Amanvir/LRS3_V_WER19.1) | Recognition |
| Language model (`lm_en_subword`) | [Hugging Face](https://huggingface.co/Amanvir/lm_en_subword) | Recognition |
| Tokenizer (`unigram5000.model`) | [Auto-AVSR](https://github.com/mpc001/auto_avsr) | Personal tuning only |

The weights are documented upstream as **non-commercial research only**; see [NOTICE.md](../NOTICE.md). A file is replaced only after its download passes verification. Do not edit the checksums in `lipread/download.py`.

## Upgrading

1. Close Lipread.
2. Back up the `data` folder, which holds your profiles, tuned models, phrasebooks and recordings.
3. Extract the new version to a new folder and copy `data` into it. To skip the model download, you can also copy `benchmarks`.
4. Run `INSTALL.bat` again. It updates the packages and refreshes the desktop shortcut.

Existing profiles remain usable. Phrase learning and clip retention are opt-in: pass `--learn` or `--daily` if you used them before. Changes between versions are listed in the [changelog](../CHANGELOG.md).

## Uninstalling

Delete the Lipread folder and the **Start Lipread** shortcut on your desktop. This also deletes everything under `data` and the downloaded models. Optional `--listen` models are cached separately by Hugging Face, usually in `%USERPROFILE%\.cache\huggingface`.
