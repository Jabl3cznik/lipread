"""Does what was said before help the lip reader guess? (docs/benchmarks.md, "Context: what was said before")

  python tools/bench/context_test.py contexts             # build every clip's contexts
  python tools/bench/context_test.py topics [--model M]   # a topic per sentence (zero-shot)
  python tools/bench/context_test.py partner_q ; python tools/bench/context_test.py partner_h   # their lines
  python tools/bench/context_test.py score --ctx NAME [--model M] [--int8]
  python tools/bench/context_test.py eval [--model M] [--int8] [--topn 10]
  python tools/bench/context_test.py fit --ctx NAME [--model M] [--int8] --topn 10   (the app's weights)
  python tools/bench/context_test.py eval2 --model M --topn 10   # two takes (F10), person A

Data: the 40 best guesses of the 238 webcam clips (data/bench/nbest_webcam_base.json; p1+p2 =
person A, p3 = person B). Each guess is scored by context.Scorer (the app's own code) as the
next line of a transcript, with these contexts (NAME):
  none           no context at all: the text model alone (the old llm_rescore test)
  own_typed      the person's 3 previous sentences as the app typed them (errors included)
  own_true       ... as they really were (upper bound)
  partner        what the other person said just before: the closest sentence in real
                 dialogues (DailyDialog, BlendedSkillTalk, EmpatheticDialogues; word overlap,
                 automatic) and the 2 turns before it. The matched turn itself is not shown.
                 Chosen knowing the sentence: a plausible conversation, not a recorded one.
  partner_wrong  the partner lines of another sentence (fixed shuffle): harm check
  topic          one of 12 topics: the one under which the larger text model (1.5B) finds the
                 sentence most likely, as a person would pick it
  topic_wrong    another sentence's topic (harm check)
  partner_q      what the other person might have said before: written for each sentence by a
                 text model (partner_q command) that may not use the sentence's words
  partner_q_wrong  another sentence's line (harm check)
  partner_q_own  own_typed, then partner_q (the transcript the app would have)
  partner_q_topic  topic + partner_q (--topic and --listen together)
  partner_h      a line written by hand for each sentence (tools/bench/partner_lines.tsv):
                 what someone would say just before it, never a reply, none of its words
  partner_h_wrong  another sentence's hand-written line (harm check)
  all            topic + own_typed + partner
eval: chosen = argmax(beam score + w * text model + c * words); w and c are fit on one
person and tested on the other. Paired bootstrap against the text model without context.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from lib import norm, edit_distance  # noqa: E402
from lipread import context as C  # noqa: E402

NBEST = "data/bench/nbest_webcam_base.json"
OUT = "data/bench/context"
CTX = os.path.join(OUT, "contexts.json")
TOPICS = ["health", "food and drink", "home", "family and friends", "travel", "weather", "shopping",
          "work", "school", "free time", "pets", "greetings"]
STOP = set("a an the i you he she it we they me my your our their his her its is are was were be been am "
           "to of in on at for with and or but so do does did not no yes this that these those there here "
           "have has had will would can could should please very just some any".split())
NAMES = ["none", "own_typed", "own_true", "partner", "partner_wrong", "partner_q", "partner_q_wrong",
         "partner_q_own", "partner_q_topic", "partner_h", "partner_h_wrong", "topic", "topic_wrong", "all"]


def words(t):
    return re.findall(r"[a-z']+", t.lower())


def clips():
    d = json.load(open(NBEST))
    return d, sorted(d)  # p1_001, p1_002, ... = recording order per session


# -- contexts -------------------------------------------------------------------------
def match_dialogues(sentences):
    """For each sentence: the dialogue turn whose sentence is closest (tf-idf cosine over
    content words), and the 2 turns before it."""
    dialogs = json.load(open("data/text/dialogs.json"))
    units = []  # (dialog, turn, sentence words)
    for di, d in enumerate(dialogs):
        for ti, turn in enumerate(d["turns"]):
            if ti == 0:
                continue  # needs something said before it
            for s in re.split(r"(?<=[.?!])\s+", turn):
                w = [x for x in words(s) if x not in STOP]
                if w:
                    units.append((di, ti, set(w), len(words(s))))
    df = Counter(x for _, _, w, _ in units for x in w)
    n = len(units)
    idf = {x: math.log(n / c) for x, c in df.items()}
    index = defaultdict(list)
    for k, (_, _, w, _) in enumerate(units):
        for x in w:
            index[x].append(k)
    res = {}
    for s in sentences:
        q = set(x for x in words(s) if x not in STOP)
        qn = math.sqrt(sum(idf.get(x, 0) ** 2 for x in q)) or 1.0
        best, bs = None, -1.0
        for k in set(k for x in q for k in index.get(x, [])):
            _, _, w, L = units[k]
            dot = sum(idf[x] ** 2 for x in q & w)
            sim = dot / (qn * math.sqrt(sum(idf[x] ** 2 for x in w)))
            sim -= 0.01 * abs(L - len(words(s)))  # tie-break: similar length
            if sim > bs:
                best, bs = k, sim
        if best is None:
            res[s] = {"lines": [], "sim": 0.0}
            continue
        di, ti, _, _ = units[best]
        turns = dialogs[di]["turns"]
        short = lambda t: " ".join(t.split()[-40:])
        lines = ([(C.OWN, short(turns[ti - 2]))] if ti >= 2 else []) + [(C.PARTNER, short(turns[ti - 1]))]
        res[s] = {"lines": lines, "sim": round(bs, 3), "src": dialogs[di]["src"], "matched": turns[ti]}
    return res


def cmd_contexts():
    d, ids = clips()
    sents = sorted({d[c]["ref"] for c in ids})
    t0 = time.time()
    m = match_dialogues(sents)
    print(f"{len(sents)} sentences matched to dialogue turns in {time.time() - t0:.0f} s; "
          f"median similarity {np.median([v['sim'] for v in m.values()]):.2f}")
    rng = random.Random(0)
    perm = sents[:]
    while any(a == b for a, b in zip(perm, sents)):
        rng.shuffle(perm)
    wrong = dict(zip(sents, perm))
    out = {}
    for c in ids:
        sess = c.split("_")[0]
        prev = [x for x in ids if x.split("_")[0] == sess and x < c][-3:]
        out[c] = {"ref": d[c]["ref"],
                  "own_typed": [d[x]["nbest"][0]["text"] for x in prev],
                  "own_true": [d[x]["ref"].upper() for x in prev],
                  "partner": m[d[c]["ref"]]["lines"], "partner_sim": m[d[c]["ref"]]["sim"],
                  "partner_matched": m[d[c]["ref"]].get("matched"),
                  "partner_wrong": m[wrong[d[c]["ref"]]]["lines"], "wrong_of": wrong[d[c]["ref"]]}
    if os.path.exists(CTX):  # keep topics
        old = json.load(open(CTX))
        for c in out:
            for k in ("topic", "topic_wrong"):
                if k in old.get(c, {}):
                    out[c][k] = old[c][k]
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(CTX, "w"), indent=1)
    for s in sents[:6]:
        print(f"  {s!r} <- {m[s]['lines']}  (sim {m[s]['sim']})")


def cmd_topics(model):
    """The topic a person would type for each sentence, picked by the text model."""
    ctx = json.load(open(CTX))
    sc = C.Scorer(model)
    import torch
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    topic = {}
    for s in sorted({v["ref"] for v in ctx.values()}):
        # the topic under which the sentence is most likely (what a person saying it would
        # pick from the 12); asking the model "what is this about?" gave poor labels
        lp = [sc.score(C.make_prompt([], t), [s.upper()])[0] for t in TOPICS]
        topic[s] = TOPICS[int(np.argmax(lp))]
    sents = sorted(topic)
    rng = random.Random(1)
    for c, v in ctx.items():
        v["topic"] = topic[v["ref"]]
        v["topic_wrong"] = rng.choice([t for t in TOPICS if t != v["topic"]])
    json.dump(ctx, open(CTX, "w"), indent=1)
    print(Counter(topic.values()).most_common())
    for s in sents[:8]:
        print(f"  {topic[s]:>18}: {s}")


def cmd_partner_q(model="Qwen/Qwen2.5-1.5B-Instruct"):
    """A second partner context: what the other person might have said just before, written by
    a text model for each sentence, but forbidden to use the sentence's words (content words,
    and their plural/-ing forms): it may prime the topic, not hand over the words."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float32).eval()
    ctx = json.load(open(CTX))
    stem = lambda w: re.sub(r"(ing|es|s|ed)$", "", w)
    out = {}
    for s in sorted({v["ref"] for v in ctx.values()}):
        content = sorted({w for w in words(s) if w not in STOP})
        msg = [{"role": "user", "content":
                f'In a conversation, someone replies: "{s}"\nWrite the one short sentence the OTHER person '
                f'said just before that reply. Do not use any of these words: {", ".join(content)}. '
                f'Answer with that sentence only.'}]
        x = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt")
        best = None
        for k in range(6):
            with torch.no_grad():
                y = lm.generate(x, max_new_tokens=32, do_sample=k > 0, temperature=0.9, top_p=0.95,
                                pad_token_id=tok.eos_token_id)
            q = tok.decode(y[0, x.shape[1]:], skip_special_tokens=True).strip().strip('"').split("\n")[0]
            shared = {stem(w) for w in words(q)} & {stem(w) for w in content}
            if q and not shared:
                best = q
                break
        out[s] = best  # None: every try reused a word of the sentence - no context then
        print(f"  {s!r} <- {best!r}", flush=True)
    sents = sorted(out)
    rng = random.Random(2)
    perm = sents[:]
    while any(a == b for a, b in zip(perm, sents)):
        rng.shuffle(perm)
    wrong = dict(zip(sents, perm))
    for v in ctx.values():
        v["partner_q"] = [[C.PARTNER, out[v["ref"]]]] if out[v["ref"]] else []
        v["partner_q_wrong"] = [[C.PARTNER, out[wrong[v["ref"]]]]] if out[wrong[v["ref"]]] else []
    json.dump(ctx, open(CTX + ".tmp", "w"), indent=1)
    os.replace(CTX + ".tmp", CTX)  # (scoring may be reading it)
    print(f"{sum(1 for q in out.values() if q)}/{len(out)} sentences got a line without their words")


def cmd_partner_h():
    """The hand-written lines (tools/bench/partner_lines.tsv) into every clip's contexts."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "partner_lines.tsv")
    lines = dict(l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#"))
    ctx = json.load(open(CTX))
    sents = sorted(lines)
    rng = random.Random(3)
    perm = sents[:]
    while any(lines[a] == lines[b] for a, b in zip(perm, sents)):  # a different line for each
        rng.shuffle(perm)
    wrong = dict(zip(sents, perm))
    for v in ctx.values():
        v["partner_h"] = [[C.PARTNER, lines[v["ref"]]]]
        v["partner_h_wrong"] = [[C.PARTNER, lines[wrong[v["ref"]]]]]
    json.dump(ctx, open(CTX + ".tmp", "w"), indent=1)
    os.replace(CTX + ".tmp", CTX)
    print(f"{len(lines)} hand-written lines added")


def lines_for(v, name):
    if name == "none":
        return [], None
    if name in ("own_typed", "own_true"):
        return [(C.OWN, t) for t in v[name]], None
    if name in ("partner", "partner_wrong", "partner_q", "partner_q_wrong", "partner_h", "partner_h_wrong"):
        return [tuple(x) for x in v[name]], None
    if name in ("topic", "topic_wrong"):
        return [], v[name]
    if name == "partner_q_own":  # as the app's transcript: your last sentences, then their line
        return [(C.OWN, t) for t in v["own_typed"]] + [tuple(x) for x in v["partner_q"]], None
    if name == "partner_q_topic":
        return [tuple(x) for x in v["partner_q"]], v["topic"]
    if name == "all":
        return [(C.OWN, t) for t in v["own_typed"]] + [tuple(x) for x in v["partner"]], v["topic"]
    raise SystemExit(f"unknown context {name}")


BF16 = "--bf16" in sys.argv  # the text model's weights in bfloat16 (tag _bf16)


def tag(model, int8):
    return model.split("/")[-1] + ("_int8" if int8 else "") + ("_bf16" if BF16 else "")


def cmd_score(name, model, int8, topn=40):
    import torch
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    d, ids = clips()
    ctx = json.load(open(CTX))
    path = os.path.join(OUT, f"{tag(model, int8)}_{name}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    sc = C.Scorer(model, int8=int8, bf16=BF16)
    t0, n = time.time(), 0
    for k, c in enumerate(ids):
        if c in res:
            continue
        lines, topic = lines_for(ctx[c], name)
        texts = list(dict.fromkeys(h["text"] for h in d[c]["nbest"][:topn]))
        t = time.time()
        res[c] = dict(zip(texts, sc.score(C.make_prompt(lines, topic), texts)))
        res[c]["_sec"] = time.time() - t
        n += 1
        if k % 40 == 0:
            print(f"  {name} [{k + 1}/{len(ids)}] {res[c]['_sec']:.2f} s/clip", flush=True)
            json.dump(res, open(path, "w"))
    json.dump(res, open(path, "w"))
    secs = [v["_sec"] for v in res.values()]
    print(f"{tag(model, int8)} {name}: done, {np.mean(secs):.2f} s per clip (median {np.median(secs):.2f})")


# -- eval -----------------------------------------------------------------------------
def load_rows(d, ids, scores, topn=40):
    rows = []
    for c in ids:
        hs = list({h["text"]: h for h in d[c]["nbest"][:topn]}.values())
        ref = norm(d[c]["ref"])
        F = np.array([[h["score"], scores[c][h["text"]] if scores else 0.0, len(h["text"].split())] for h in hs])
        E = np.array([edit_distance(ref, norm(h["text"])) for h in hs])
        rows.append((c, F, E, len(ref)))
    return rows


GRID = [np.array([1.0, w, cc]) for w in (0, .1, .2, .3, .5, .7, 1, 1.5, 2, 3) for cc in (-2, -1, 0, 1, 2, 3, 5)]


def picks(rows, w):
    return [int(np.argmax(F @ w)) for _, F, _, _ in rows]


def held_out(rows, grid=GRID):
    """Weights fit on the other person; returns the pick per clip and the weights."""
    spk = np.array([c[:2].replace("p2", "p1") for c, *_ in rows])
    pick, chosen = [0] * len(rows), {}

    def err(w, sel):
        return sum(r[2][i] for r, i, s in zip(rows, picks(rows, w), sel) if s)

    for p in ("p1", "p3"):
        train = spk != p
        w = min(grid, key=lambda w: err(w, train))
        chosen["A" if p == "p1" else "B"] = w[1:].tolist()
        for k, i in enumerate(picks(rows, w)):
            if spk[k] == p:
                pick[k] = i
    return pick, chosen


def wer_of(rows, pick, sel=None):
    e = sum(r[2][i] for k, (r, i) in enumerate(zip(rows, pick)) if sel is None or sel[k])
    n = sum(r[3] for k, r in enumerate(rows) if sel is None or sel[k])
    return 100 * e / n


def bootstrap(rows, a, b, n=2000):
    """95% interval of WER(b) - WER(a) over clips (paired)."""
    rng = np.random.default_rng(0)
    ea = np.array([r[2][i] for r, i in zip(rows, a)])
    eb = np.array([r[2][i] for r, i in zip(rows, b)])
    N = np.array([r[3] for r in rows])
    diffs = []
    for _ in range(n):
        k = rng.integers(0, len(rows), len(rows))
        diffs.append(100 * (eb[k].sum() - ea[k].sum()) / N[k].sum())
    return np.percentile(diffs, [2.5, 97.5])


def cmd_eval(model, int8, topn=40):
    d, ids = clips()
    base = load_rows(d, ids, None, topn)
    beam = [0] * len(base)
    spk = np.array([c[:2].replace("p2", "p1") for c in ids])
    print(f"{len(ids)} clips; oracle (best of the {topn}): {wer_of(base, [int(np.argmin(r[2])) for r in base]):.1f}% WER")
    print(f"{'beam (as the app reads today)':<34} WER {wer_of(base, beam):5.1f}%  (A {wer_of(base, beam, spk == 'p1'):.1f}, "
          f"B {wer_of(base, beam, spk == 'p3'):.1f})")
    ref_pick = None
    picks_of = {}
    for name in NAMES:
        path = os.path.join(OUT, f"{tag(model, int8)}_{name}.json")
        if not os.path.exists(path):
            continue
        sc = json.load(open(path))
        if any(c not in sc for c in ids):
            print(f"  {name}: incomplete ({len(sc)}/{len(ids)})")
            continue
        rows = load_rows(d, ids, sc, topn)
        pick, w = held_out(rows)
        picks_of[name] = (rows, pick)
        if name == "none":
            ref_pick = pick
        fixed = sum(r[2][i] < r[2][0] for r, i in zip(rows, pick))
        broke = sum(r[2][i] > r[2][0] for r, i in zip(rows, pick))
        lo, hi = bootstrap(rows, beam, pick)
        line = (f"{'+ text model, ' + name:<34} WER {wer_of(rows, pick):5.1f}%  (A {wer_of(rows, pick, spk == 'p1'):.1f}, "
                f"B {wer_of(rows, pick, spk == 'p3'):.1f})  vs beam [{lo:+.1f}, {hi:+.1f}]")
        if ref_pick is not None and name != "none":
            lo2, hi2 = bootstrap(rows, ref_pick, pick)
            line += f"  vs no context [{lo2:+.1f}, {hi2:+.1f}]"
        secs = np.median([v.get("_sec", 0) for v in sc.values()])
        print(line + f"  | {fixed} clips better / {broke} worse | w,c {w} | {secs:.2f} s/clip")
    for name in ("partner", "partner_q", "partner_h", "topic"):  # the right context against a wrong one
        if name in picks_of and name + "_wrong" in picks_of:
            rows, right = picks_of[name]
            lo, hi = bootstrap(rows, picks_of[name + "_wrong"][1], right)
            print(f"  {name} right vs wrong: {wer_of(rows, right):.1f}% vs {wer_of(rows, picks_of[name + '_wrong'][1]):.1f}%"
                  f"  difference [{lo:+.1f}, {hi:+.1f}]")


def cmd_fit(model, int8, name, topn=10):
    """The app's weights: fit on all clips (both people) for one context; the WER of nearby
    weights shows how sharp the best one is."""
    d, ids = clips()
    sc = json.load(open(os.path.join(OUT, f"{tag(model, int8)}_{name}.json")))
    rows = load_rows(d, ids, sc, topn)
    res = sorted((wer_of(rows, picks(rows, w)), w[1], w[2]) for w in GRID)
    print(f"{name} ({tag(model, int8)}, top {topn}): best weights on all clips")
    for e, w, c in res[:8]:
        print(f"  w {w:.1f}  c {c:+.0f}  WER {e:.1f}%")


def cmd_eval2(model, int8, names=("none", "partner_q", "partner_q_wrong", "partner_q_own"), topn=10):
    """Two takes (F10): person A said each of 23 sentences in both sessions (p1, p2). As the
    app: both takes read together (decoder + CTC on every take, the language model once), then
    the best `topn` re-ranked with + WEIGHT * text model + WORDS * words (context.py's values)."""
    import torch
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    from lib import Models
    m = Models(beam=1)
    d, ids = clips()
    ctx = json.load(open(CTX))
    groups = defaultdict(list)
    for c in ids:
        if c[:2] in ("p1", "p2"):
            groups[" ".join(norm(d[c]["ref"]))].append(c)
    groups = {k: v for k, v in groups.items() if len(v) == 2}
    sc = C.Scorer(model, int8=int8, bf16=BF16)
    w, cc = C.WEIGHT, C.WORDS
    res = {n: [0, 0] for n in ["beam"] + list(names)}
    for ref, (a, b) in sorted(groups.items()):
        encs = [torch.load(f"data/cache/base/{c}.pt")["enc"] for c in (a, b)]
        cands = list(dict.fromkeys(h["text"] for c in (a, b) for h in d[c]["nbest"][:40]))
        toks = [m.tok(t) or [1] for t in cands]
        vis = np.zeros(len(cands))
        for e in encs:
            s = m.score(e, toks, parts=("decoder", "ctc"))
            vis += 0.9 * np.array(s["decoder"]) + 0.1 * np.array(s["ctc"])
        lm = np.array(m.score(torch.zeros(1, 1, 768), toks, parts=("lm",))["lm"])
        base = vis + 0.3 * lm
        top = np.argsort(-base)[:topn]
        E = np.array([edit_distance(norm(d[a]["ref"]), norm(cands[i])) for i in top])
        nw = np.array([len(cands[i].split()) for i in top])
        N = len(norm(d[a]["ref"]))
        res["beam"][0] += E[0]
        res["beam"][1] += N
        for name in names:
            lines, topic = lines_for(ctx[b], name)
            llm = np.array(sc.score(C.make_prompt(lines, topic), [cands[i] for i in top]))
            res[name][0] += E[int(np.argmax(base[top] + w * llm + cc * nw))]
            res[name][1] += N
    print(f"two takes, person A, {len(groups)} sentences, best {topn} re-ranked with w {w}, c {cc}")
    for k, (e, n) in res.items():
        print(f"  {k:<16} WER {100 * e / n:5.1f}%  ({e}/{n})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["contexts", "topics", "partner_q", "score", "eval", "eval2", "fit", "partner_h"])
    ap.add_argument("--ctx", default="none")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--topn", type=int, default=40, help="eval: re-rank only the best N guesses")
    a = ap.parse_args()
    if a.cmd == "contexts":
        cmd_contexts()
    elif a.cmd == "topics":
        cmd_topics(a.model)
    elif a.cmd == "partner_q":
        cmd_partner_q()
    elif a.cmd == "partner_h":
        cmd_partner_h()
    elif a.cmd == "score":
        for name in a.ctx.split(","):
            cmd_score(name, a.model, a.int8, a.topn)
    elif a.cmd == "fit":
        cmd_fit(a.model, a.int8, a.ctx, a.topn)
    elif a.cmd == "eval2":
        cmd_eval2(a.model, a.int8, topn=a.topn)
    else:
        cmd_eval(a.model, a.int8, a.topn)
