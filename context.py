"""What has been said: your recent sentences, what the other person said and a topic, and a
local text model (LLM) that scores how well each of the lip reader's guesses fits them.

    ctx = Context(topic="at the doctor")
    ctx.add(PARTNER, "How are you feeling today?")
    scorer = Scorer("Qwen/Qwen2.5-0.5B")         # loads in the background
    scorer.score(ctx.prompt(), ["I AM NOT FEELING WELL", "I AM NOT FEELING VERY"])

The guesses are scored as the next line of a short transcript:

    The conversation is about at the doctor.
    Other person: How are you feeling today?
    Me: I am not feeling well.

(tools/bench/context_test.py measures this; README, "Context: what was said before".)
"""
import threading
import time

OWN, PARTNER = "Me", "Other person"
# the app's defaults (chosen with tools/bench/context_test.py; README, "Context: what was said before")
MODEL = "Qwen/Qwen2.5-1.5B"
INT8 = False                # 8-bit Linear layers (--context-int8)
WEIGHT, WORDS = 0.0, 0.0    # total = beam score + WEIGHT * log P(guess | prompt) + WORDS * words
TOP = 10                    # re-rank only the reader's best TOP guesses
USE_OWN, USE_TOPIC = True, True  # put your last sentences / --topic in the prompt


def sentence(t):
    """The lip reader's upper-case text as a sentence: 'I am not feeling well.'"""
    t = t.lower().strip()
    t = " ".join("I" if w == "i" else ("I" + w[1:] if w.startswith("i'") else w) for w in t.split())
    return (t[:1].upper() + t[1:] + ".") if t else "."


def line_text(who, text):
    """Own lines come from the lip reader (upper case); the other person's are kept as heard."""
    if who == OWN:
        return sentence(text)
    text = " ".join(text.split())
    return text if text[-1:] in ".?!" else text + "."


def make_prompt(lines, topic=None):
    """lines: [(who, text)], oldest first. The guess follows the final 'Me:'."""
    parts = [f"The conversation is about {topic.strip().rstrip('.')}."] if topic else []
    parts += [f"{who}: {line_text(who, text)}" for who, text in lines if text and text.strip()]
    parts.append(f"{OWN}:")
    return "\n".join(parts)


class Context:
    """Recent lines (yours and the other person's) and an optional topic; old lines expire."""

    def __init__(self, topic=None, max_lines=6, max_age=180.0, own=True):
        self.topic, self.max_lines, self.max_age, self.own = topic, max_lines, max_age, own
        self.lines = []  # [(who, text, time)]
        self.lock = threading.Lock()

    def add(self, who, text, now=None):
        if text and text.strip():
            with self.lock:
                self.lines.append((who, text.strip(), now or time.time()))
                del self.lines[:-self.max_lines]

    def replace_last_own(self, text, now=None):
        """F10 / F8 replaced the last typed sentence."""
        with self.lock:
            for i in range(len(self.lines) - 1, -1, -1):
                if self.lines[i][0] == OWN:
                    self.lines[i] = (OWN, text.strip(), self.lines[i][2])
                    return
        self.add(OWN, text, now)

    def recent(self, now=None):
        now = now or time.time()
        with self.lock:
            return [(w, t) for w, t, at in self.lines if now - at <= self.max_age]

    def empty(self, now=None):
        return not self.topic and not self.recent(now)

    def prompt(self, now=None):
        return make_prompt([(w, t) for w, t in self.recent(now) if self.own or w != OWN], self.topic)

    def last_partner(self, now=None):
        said = [t for w, t in self.recent(now) if w == PARTNER]
        return said[-1] if said else None


class Scorer:
    """log P(guess | prompt) under a local causal text model. The prompt is run once and its
    key/value cache shared by all guesses, so a list of 40 guesses costs ~40 x 12 tokens."""

    def __init__(self, model="Qwen/Qwen2.5-0.5B", int8=False, background=False):
        self.name, self.int8 = model, int8
        self.lm = self.tok = None
        self.error = None
        self.lock = threading.Lock()
        if background:
            threading.Thread(target=self._load_safely, daemon=True).start()
        else:
            self._load()

    def _load_safely(self):
        try:
            self._load()
        except Exception as e:  # the app carries on without context
            self.error = e
            print(f"  (context model {self.name} could not be loaded: {e})")

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(self.name)
        lm = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=torch.float32).eval()
        if self.int8:
            lm = torch.ao.quantization.quantize_dynamic(lm, {torch.nn.Linear}, dtype=torch.qint8)
        self.bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        self.tok, self.lm = tok, lm

    @property
    def ready(self):
        return self.lm is not None

    def score(self, prompt, guesses, batch=48):
        """Total log-probability of each guess (as a sentence) after the prompt; None while
        the model is still loading."""
        if not self.ready:
            return None
        import torch
        from transformers import DynamicCache
        with self.lock, torch.no_grad():
            p = [self.bos] + self.tok(prompt, add_special_tokens=False)["input_ids"]
            out = self.lm(input_ids=torch.tensor([p]), use_cache=True)
            first = out.logits[0, -1].float().log_softmax(-1)
            legacy = out.past_key_values.to_legacy_cache() if hasattr(out.past_key_values, "to_legacy_cache") \
                else out.past_key_values
            ids = [self.tok(" " + sentence(g), add_special_tokens=False)["input_ids"] for g in guesses]
            res = []
            for s in range(0, len(ids), batch):
                part = ids[s:s + batch]
                B, L = len(part), max(map(len, part))
                x = torch.full((B, L), self.bos)
                m = torch.zeros(B, L, dtype=torch.long)
                for i, c in enumerate(part):
                    x[i, :len(c)] = torch.tensor(c)
                    m[i, :len(c)] = 1
                cache = DynamicCache.from_legacy_cache(
                    tuple((k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in legacy))
                mask = torch.cat([torch.ones(B, len(p), dtype=torch.long), m], 1)
                lp = self.lm(input_ids=x, attention_mask=mask, past_key_values=cache).logits.float().log_softmax(-1)
                for i, c in enumerate(part):
                    t = torch.tensor(c)
                    rest = lp[i, :len(c) - 1].gather(-1, t[1:, None])[:, 0].sum() if len(c) > 1 else 0.0
                    res.append(float(first[c[0]] + rest))
            return res
