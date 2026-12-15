import os

SPELLING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "spelling.txt")


def make_recognizer(args, phrases=True):
    """Lip reader for this user: their tuned model, phrasebook and contacts if they exist."""
    import glob
    from lipread import enrollment
    from lipread.recognizer import Recognizer
    prof = enrollment.profile_dir(args.user)
    personal = os.path.join(prof, "model.pth")
    # tools/personalize.py auto saves a blend with the original model (best for dictation) and the
    # full-strength tuned model; single words are read best by the full-strength one
    full = os.path.join(prof, "model_full.pth")
    if args.list and os.path.exists(full):
        personal = full
    book = args.phrases or os.path.join(prof, "phrases.txt")
    templates = args.templates or os.path.join(prof, "templates.txt")
    contacts = args.contacts or os.path.join(prof, "contacts.txt")
    # the person's own setup recordings are the reference for list mode
    refs = glob.glob(os.path.join(prof, "clips", "*.mp4")) + glob.glob(os.path.join("data", "my_recordings", "*.mp4"))
    # the person's own recordings of single words / commands, with their text: list items
    # are also matched against these (own examples)
    examples = {}
    if phrases:
        for tsv, pc, tc in ((os.path.join(prof, "clips.tsv"), 1, 4),
                            (os.path.join("data", "my_recordings", "manifest.tsv"), 1, 2)):
            if os.path.exists(tsv):
                for l in open(tsv, encoding="utf-8"):
                    f = l.rstrip("\n").split("\t")
                    if len(f) > max(pc, tc):
                        examples[os.path.abspath(f[pc])] = f[tc]
    rec = Recognizer(weights=args.weights or (personal if os.path.exists(personal) else None),
                     fast=args.fast, mirror=args.mirror, phrase_margin=args.phrase_margin,
                     phrases=book if phrases and os.path.exists(book) else None,
                     contacts=contacts if phrases and os.path.exists(contacts) else None,
                     word_list=args.list if phrases else None, reference_clips=refs,
                     templates=templates if phrases and os.path.exists(templates) else None,
                     frontalize=not getattr(args, "no_turn_back", False),
                     int8=not getattr(args, "full_precision", False),
                     examples=examples,
                     learned=os.path.join(prof, "learned.txt")
                     if phrases and not args.list and getattr(args, "learn", False) else None)
    if args.list and phrases:
        warn_look_alikes(prof, args.list)
    spell = getattr(args, "spelling", None) or SPELLING
    if phrases and not args.list and getattr(args, "spell_key", "") and os.path.exists(spell):
        os.makedirs(prof, exist_ok=True)
        # a model tuned on the person's own alphabet recordings, for spelling only (README,
        # "Single letters and spelling"): letters 62% -> 76% right; dictation keeps its model
        sw = getattr(args, "spell_weights", None) or os.path.join(prof, "spell_model.pth")
        if os.path.exists(sw):
            print(f"Spelling with its own model: {sw}")
            srec = Recognizer(weights=sw, fast=args.fast, mirror=args.mirror, reference_clips=refs,
                              frontalize=not getattr(args, "no_turn_back", False),
                              int8=not getattr(args, "full_precision", False))
            srec.load_spelling(spell, examples, cache_base=os.path.join(prof, "spelling_tuned"))
            rec.use_spell_reader(srec)
        else:
            rec.load_spelling(spell, examples, cache_base=os.path.join(prof, "spelling"))
    return rec


def warn_look_alikes(prof, list_path):
    """With a sound library from the setup: name the list words that look most alike for this person."""
    from lipread import sound_library
    lib = sound_library.load(prof)
    if lib is None:
        return
    words = [l.strip() for l in open(list_path, encoding="utf-8") if l.strip() and not l.startswith("#")]
    pairs = sound_library.list_warnings(lib, [w for w in words if " " not in w.strip()], limit=5)
    if pairs:
        print("Words in your list that look most alike when YOU say them (replace one of a pair if it gets mixed up):")
        for d, a, b in pairs:
            print(f"   {a} ~ {b}")


def build_library(user, rec):
    """The sound library: a picture and a fingerprint of every sound as this person makes it."""
    from lipread import enrollment
    from lipread import sound_library
    print("Building your sound library (how each sound looks when you speak)...")
    try:
        print("\n" + sound_library.build_for_profile(enrollment.profile_dir(user), rec) + "\n")
    except Exception as e:
        print(f"  could not build the sound library: {e}")
