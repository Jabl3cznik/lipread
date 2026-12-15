import argparse


def build_parser(description, version=None):
    """Command-line options of the app. Keep docs/configuration.md in step with this list."""
    ap = argparse.ArgumentParser(prog="lipread", description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    if version:
        ap.add_argument("--version", action="version", version=f"%(prog)s {version}")
    ap.add_argument("--hotkey", default="<f9>", help="pynput hotkey, e.g. <f9>, <alt>, <ctrl>+<alt>+l")
    ap.add_argument("--again-key", default="<f10>",
                    help="record another take of the last utterance; all takes are read together and the "
                         "typed text is replaced (default F10; empty to turn off)")
    ap.add_argument("--camera", type=int, default=0, help="camera number if you have more than one")
    ap.add_argument("--cleanup", action="store_true",
                    help="let an Ollama AI model fix the text (off by default: in tests it did not improve accuracy)")
    ap.add_argument("--cleanup-model", default="qwen3:4b", help="Ollama model used by --cleanup")
    ap.add_argument("--enhance", action="store_true", help="contrast boost for dim rooms")
    ap.add_argument("--fast", action="store_true", help="about 2.7x quicker, slightly less accurate")
    ap.add_argument("--full-precision", action="store_true",
                    help="do not use the 8-bit model (1.6x slower, same accuracy in tests)")
    ap.add_argument("--no-live-faces", action="store_true",
                    help="find the face after recording instead of during it (slower reading; for weak computers "
                         "that drop camera frames)")
    ap.add_argument("--no-live-crop", action="store_true",
                    help="cut out the mouth after recording instead of during it (slower reading)")
    ap.add_argument("--no-turn-back", action="store_true",
                    help="do not turn a face seen from the side (camera 40+ degrees beside you) back to the front")
    ap.add_argument("--letters-key", default="<f8>",
                    help="key to type the first letters of the words as a hint for the last reading "
                         "(press it, type the letters, press it again); '' to turn off")
    ap.add_argument("--spell-key", default="<f7>",
                    help="spelling on/off: one letter per recording (its name, or alpha, bravo...), typed with "
                         "no space; '' to turn off")
    ap.add_argument("--topic", default=None,
                    help='with --listen: what the conversation is about, e.g. "at the doctor" (no measurable gain)')
    ap.add_argument("--listen", action="store_true",
                    help="write down what the other person says (microphone, local Whisper; never saved) "
                         "and use it to pick your words. Needs: pip install -r requirements-listen.txt")
    ap.add_argument("--listen-model", default="base.en",
                    help="Whisper model for --listen: tiny.en (fastest), base.en (default), small.en (best)")
    ap.add_argument("--no-context", action="store_true", help="turn --listen and --topic off")
    ap.add_argument("--context-model", default=None,
                    help="with --listen: the text model that judges which guess answers the other person "
                         "(default Qwen/Qwen2.5-1.5B)")
    ap.add_argument("--context-full-precision", action="store_true",
                    help="the --listen text model in 32-bit even with less than 16 GB of memory (6.3 GB)")
    ap.add_argument("--context-int8", action="store_true",
                    help="the --listen text model in 8 bits even with 16 GB or more (3.6 GB, 0.4 s quicker, "
                         "~0.5 points more words wrong)")
    ap.add_argument("--spell-weights", default=None,
                    help="a model tuned on your alphabet recordings, used only for spelling "
                         "(default: data/profiles/<name>/spell_model.pth if it exists)")
    ap.add_argument("--spell-case", choices=["name", "lower", "upper"], default="name",
                    help="spelled letters: name = first one capital (default), lower, upper")
    ap.add_argument("--learn", action=argparse.BooleanOptionalAction, default=False,
                    help="read and remember typed phrases in the profile (default off)")
    ap.add_argument("--daily", action=argparse.BooleanOptionalAction, default=False,
                    help="save dictation clips and text for later tuning (default off)")
    ap.add_argument("--mirror", action="store_true",
                    help="also read the mirrored video and average (no clear gain in tests)")
    ap.add_argument("--phrases", metavar="PHRASES.txt",
                    help="phrasebook: your own phrases, one per line, typed exactly when they match "
                         "(default: data/profiles/<user>/phrases.txt if it exists)")
    ap.add_argument("--templates", metavar="TEMPLATES.txt",
                    help="sentence patterns, one per line, e.g. {call|text} {Anna|Tom} {now|tonight}; "
                         "the best-fitting sentence is typed when it matches about as well as the free guess "
                         "(default: data/profiles/<user>/templates.txt if it exists)")
    ap.add_argument("--contacts", metavar="NAMES.txt",
                    help="names you use (one per line) - recognised more often inside sentences "
                         "(default: data/profiles/<user>/contacts.txt if it exists)")
    ap.add_argument("--list", metavar="WORDS.txt",
                    help="list mode: always answer with one item of this list (single words, commands, names)")
    ap.add_argument("--phrase-margin", type=float, default=10.0,
                    help="how readily a phrase is used: higher = more often (default 10; "
                         "try 15 if your phrases are almost always right, 6 if wrong phrases appear)")
    ap.add_argument("--user", default="default", help="whose profile to use (each person records their own setup)")
    ap.add_argument("--setup", action="store_true", help="run (or continue) the sound setup now")
    ap.add_argument("--skip-setup", action="store_true", help="do not show the first-time sound setup")
    ap.add_argument("--report", action="store_true", help="re-make the sound report for --user and exit")
    ap.add_argument("--weights", help="personal model made by tools/personalize.py "
                                      "(default: data/profiles/<user>/model.pth if it exists)")
    ap.add_argument("--record", metavar="SENTENCES.txt",
                    help="recording mode: show each sentence, save clips to data/my_recordings for tuning")
    ap.add_argument("--file", nargs="+", help="read video file(s) instead of the camera, print the text and exit; "
                                              "several files = several takes of the same utterance, read together")
    return ap
