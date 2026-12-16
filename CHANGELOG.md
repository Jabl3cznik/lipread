# Changelog

## Unreleased

- Added optional `--review` for choosing, retrying or discarding a draft before typing.
- Preserved previous text on empty retries and added a five-second timeout for failed camera reads.
- Imported the Windows dictation app and its [development history](docs/history.md).
- Changed daily clips and learned phrases to opt-in. Existing data stays in place. Pass `--learn --daily` to restore both behaviors.
- Updated MediaPipe and OpenCV installation, verified staged downloads and restricted checkpoint loading.
- Fixed F8 corrections, temporary recording cleanup and capitalization of “I” before punctuation.
- Added Linux and Windows checks and a camera-free developer workflow.
