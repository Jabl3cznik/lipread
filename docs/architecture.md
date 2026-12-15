# Architecture

This page describes how Lipread turns camera frames into typed text, and where each part lives in the code.

## Repository layout

```text
lipread/              application package (python -m lipread)
├── app.py            camera loop, hotkeys, live checks, recognition worker, typing
├── cli.py            command-line options
├── recognizer.py     clips → text: encoder, sentence search, phrasebook, list mode, spelling
├── ...               see the module table below
└── resources/        spelling list
pipelines/            Auto-AVSR / Chaplin inference pipeline (vendored, Apache 2.0)
espnet/               ESPnet model and search components (vendored, Apache 2.0)
configs/              model configuration
tools/                tuning (personalize.py), prompts and research benchmarks (bench/)
examples/             starter phrasebook, sentence patterns and recording script
scripts/              Windows installer
tests/                model-free unit tests
third_party/          upstream license texts and revisions
```

At run time, Lipread also creates `benchmarks/` for the downloaded models and `data/` for personal data. Git ignores both.

## Pipeline

```mermaid
flowchart TD
    subgraph Recording["While you record"]
        CAM[Camera frames<br>OpenCV] --> CHECK[Live check<br>light, distance, angle]
        CAM --> MESH[Face mesh<br>MediaPipe]
        MESH --> CROP[Mouth crop at 25 fps]
        CROP --> FRONT[Visual front-end<br>3D conv + ResNet]
    end
    subgraph Reading["After the key press"]
        FRONT --> ENC[Conformer encoder]
        ENC --> SEARCH[Beam search<br>decoder + CTC + language model]
        SEARCH --> RANK[Phrasebook, patterns,<br>learned phrases, contacts]
        RANK --> CTX[Conversation context<br>optional]
        CTX --> TIDY[Capitalization,<br>compound words]
    end
    TIDY --> TYPE[Typed at the cursor<br>pynput]
```

1. **Capture.** `app.App.run_session` reads camera frames. `FaceCheck` judges lighting, distance and head angle on every fifth frame, using the median over about two seconds so the message does not flicker.
2. **Live processing.** While you record, `app.LiveFaces` finds face landmarks, and `live_reader` picks the frames for the 25 fps clip, crops the mouth and runs the visual front-end in chunks. After the key press, only the last few frames, the conformer and the search remain.
3. **Re-timing.** `recording.retime_to_fps` resamples whatever the camera delivered to exactly 25 fps, the rate the model was trained on.
4. **Turning faces back.** When the head is turned 25 degrees or more, `face_turn` warps the face back to a frontal view using MediaPipe's 3D mesh.
5. **Recognition.** `recognizer.Recognizer` runs the [Auto-AVSR](https://github.com/mpc001/auto_avsr) visual model through `pipelines/`, then a 40-wide beam search that combines the decoder, CTC and a subword language model. Linear layers are quantized to 8 bits by default.
6. **Re-ranking.** The best hypotheses compete with phrasebook phrases, sentence patterns and learned phrases (`scoring`). A correction against the person's setup recordings (the "magnet" reference) keeps them from being over- or under-used. Several takes (F10) add up their evidence, and the F8 letters constrain the search through `scoring.InitialsScorer`.
7. **Context.** With `--listen`, `listen.Listener` transcribes the other person with faster-whisper, and `context.Scorer` re-ranks the ten best guesses with a local causal language model.
8. **Output.** `text_output.tidy` fixes capitalization, punctuation and split compound words, and the text is typed with pynput.

A worker thread runs recognition, so the camera window stays responsive. Jobs (a reading, another take, letters or a spelled letter) go through a queue in `App._worker`.

## Modules

| Module | Responsibility |
| --- | --- |
| `app` | Entry point, camera loop, hotkeys, live checks, recognition worker, typing |
| `cli` | Command-line options; [docs/configuration.md](configuration.md) mirrors it |
| `recording` | Frame re-timing to 25 fps and clip writing |
| `live_reader` | Mouth crop and visual front-end during recording |
| `face_turn` | 3D face mesh, head angle and frontalization |
| `recognizer` | Recognition, phrasebook, patterns, list mode, spelling, learned phrases, confidence |
| `scoring` | Shared scoring: CTC, decoder and language-model scores, templates, first-letter constraint |
| `fast_decoding`, `fast_search` | Faster search with identical 40-best lists: shared cross-attention, exact early stop, vectorized beam search, key/value caches |
| `reader_setup` | Builds a recognizer from a user's profile |
| `profile_weights` | Saves and loads only the tuned tensors of a personal model |
| `enrollment` | First-time setup and the per-sound report |
| `sound_library` | Per-person sound pictures, fingerprints and look-alike warnings |
| `daily` | Opt-in retention of well-read clips for later tuning |
| `listen`, `context` | Opt-in conversation context |
| `text_output` | Text tidying and the optional Ollama cleanup |
| `download` | Verified model download |

## Design constraints

- **Headless-safe imports.** Importing `lipread` or `lipread.app` must not import the camera, keyboard or model libraries. They are imported inside the functions that use them, so the unit tests run without a display, webcam or model files.
- **Opt-in retention.** Clip retention, phrase learning and the microphone stay off unless the user enables them, and upgrades never change that.
- **Identical results from optimizations.** Speed changes in the search are checked to produce the same 40-best lists, or the same word error rate where bit-identical results are not possible. See the notes in `fast_decoding.py` and `fast_search.py`.
- **Runs from a checkout.** Paths to `configs/`, `benchmarks/` and `data/` are resolved from the repository root (`lipread.ROOT`), because models and user data live next to the code.

## Vendored code

`pipelines/` and `espnet/` are adapted from [Chaplin](https://github.com/amanvirparhar/chaplin), [Auto-AVSR](https://github.com/mpc001/auto_avsr) and [ESPnet](https://github.com/espnet/espnet). They stay top-level packages because the model configuration refers to them by import path. Lipread changes them only where it has to, for checkpoint loading and error handling. Their original license notices are kept; see [NOTICE.md](../NOTICE.md).

## Tools

| Path | Purpose |
| --- | --- |
| `tools/personalize.py` | Prepare, tune, evaluate and shrink personal models |
| `tools/word_prompts.py` | Turn a word list into a shuffled recording script |
| `tools/tune_lm.py` | Tune the language model on a text corpus (research) |
| `tools/bench/` | Benchmark and experiment scripts behind [docs/benchmarks.md](benchmarks.md) |
