# Lipread development history

Historical comparison from the development branch. See [current behavior](../README.md) for retention defaults.

## Changes compared to Chaplin

| Problem in Chaplin | Fix here |
|---|---|
| Newest torch / torchvision / av / mediapipe break it | versions pinned in `requirements.txt` |
| Records at 213x160 pixels with heavy JPEG compression | records at full camera resolution |
| Records 16 fps, model expects 25 fps (speech looks 1.5x faster) | every clip is re-timed to exactly 25 fps |
| No help with lighting or camera position | live check: dark, too far, turned away, camera too low / high (angle judged before distance, over ~2 s) |
| Faces seen from the side read badly (simulated 45 deg: 56% words wrong) | the face is turned back to the front when the side turn is >= 25 deg: 35% |
| Needs Ollama + a 2.5 GB AI model for text cleanup | cleanup is optional; it did not improve accuracy in tests |
| Alt opens the menu bar in many Windows programs | default hotkey is F9 |
| One reading per utterance; a wrong reading can only be retyped | F10 reads another take of the same utterance together with the first and replaces the text |
| (this repo) `pipelines/data/` was missing from git because `.gitignore` had `data/` | restored; the ignore rule is now `/data/` |
| Tuning only on sentences; single words gained little (41% -> 51%) | `tools/word_prompts.py` + tuning on the list words: 41% -> 87% (letters 37% -> 66%, 78% with F10) |
| Setup recordings only made a text report | sound library: picture + fingerprint of every sound per person, look-alike words named in `--list`, visual-only tuning of the setup, 3 runs averaged, blended 70/30 with the original (through the app: two takes 5.5% -> 4.7%, list words 65% -> 69%) |
| A reading took ~6 s on a laptop CPU | 8-bit model + face found during recording: ~3.5 s; then a search that stops when its answer is settled, the clip decoded once and the face turn measured during recording: ~2.2 s, identical text; then the mouth cut out and the video network's first part run during recording, and a vectorized search with key/value caches: ~1.7 s |
| A wrong reading could only be fixed by mouthing it again or retyping it | F8 + the first letter of each word: read again with that hint (all clips 31.9% -> 11.1% words wrong; person A with F10 1.6%) |
| Commands could only be taught by recording each 20 times and tuning | own examples: record each list item ~3 times, list mode matches against them (through the app 73% -> 93% right) |
| No way to type a name or a single letter | F7 spelling: letter names (with their spellings: bee, see, you) or spelling words, read against your own recordings of the alphabet (single letters straight on 38% -> 60%, 76% with a spelling model tuned on your letters; 45 deg 25% -> 44% / 60%) |
| The model never improved after the setup | learn from daily use: well-read clips are kept and `personalize.py daily` tunes on them (person A one take 12.2% -> 10.2%) |
| A sentence said again could come out differently each time | learned phrases: what was typed before is typed again when it fits (said again: 14.2% -> 7.1% words wrong) |
| No hint when a reading is probably wrong | "Not sure - press F10" when the 40 best guesses disagree (3 in 4 flagged readings are wrong) |
| (this repo) `--file` read 30 fps phone/camera videos as 25 fps | re-timed to 25 fps in gray: 12.2% -> 11.0% words wrong |
| (this repo) tuning cached a 30 MB table per clip and needed ~11 GB of memory | only the needed part is kept: ~0.5 MB per clip, 5.5 GB peak |
| (this repo) every profile saved the whole model twice (2 GB per person) | only the tuned part is saved: ~340 MB per person, same readings (`personalize.py shrink` for older profiles) |
| Each sentence was read on its own, whatever had just been said to you | `--listen`: the other person's last line (local Whisper) re-ranks the 10 best guesses with a local text model (238 clips: 31.9% -> 26.7% words wrong when your sentence answers their line; tuned reader, their line heard by Whisper: 16.4% -> 11.6-12.7%; a wrong line does no harm) |
