# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Lipread has no tagged releases yet.

## [Unreleased]

### Changed

- The application is now a Python package. Start it with `python -m lipread`, or `lipread` after `pip install -e .`. `START.bat` and the desktop shortcut use the new command. **Run `INSTALL.bat` again after upgrading** to refresh an existing shortcut.
- The model downloader is now `python -m lipread.download`, and the sound library builder is `python -m lipread.sound_library`.
- Example files moved to `examples/` (`phrases.txt`, `templates.txt`, `sentences.txt`), and the spelling list moved to `lipread/resources/spelling.txt`.
- The Windows installer moved to `scripts/install_windows.ps1`; `INSTALL.bat` is unchanged for users.
- The user guide is split into separate pages under `docs/`: installation, usage, personalization, option reference, privacy, troubleshooting and architecture.
- Daily clips and learned phrases are opt-in. Existing data stays in place. Pass `--learn --daily` to restore both behaviors.
- MediaPipe and OpenCV installation was updated, staged downloads are verified before they replace files, and checkpoint loading is restricted.

### Added

- The Windows dictation app, imported with its development history. See [Changes from Chaplin](docs/changes-from-chaplin.md).
- `--version` option.
- `pyproject.toml` with project metadata and a `lipread` console command.
- Lint checks with ruff, and CI on Linux and Windows.
- Grouped Dependabot updates for the PyTorch packages.

### Fixed

- F8 first-letter corrections.
- Cleanup of temporary recordings.
- Capitalization of "I" before punctuation.
