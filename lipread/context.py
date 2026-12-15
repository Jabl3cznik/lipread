"""What has been said (--listen: the other person's last line; --topic) and a local text
model (LLM) that scores how well each of the lip reader's guesses answers it.

    ctx = Context(topic="at the doctor")
    ctx.add(PARTNER, "How are you feeling today?")
    scorer = Scorer("Qwen/Qwen2.5-1.5B", background=True)   # loads in the background
    scorer.score(ctx.prompt(), ["I AM NOT FEELING WELL", "I AM NOT FEELING VERY"])

The guesses are scored as the next line of a short transcript:

    The conversation is about at the doctor.
    Other person: How are you feeling today?
    Me: I am not feeling well.

(tools/bench/context_test.py measures this; docs/benchmarks.md, "Context: what was said before".)
"""
import os
import threading
import time

OWN, PARTNER = "Me", "Other person"
# the app's defaults (chosen with tools/bench/context_test.py; docs/benchmarks.md, "Context: what was said before")
MODEL = "Qwen/Qwen2.5-1.5B"
INT8 = None                 # 8-bit Linear layers (3.6 instead of 6.3 GB, 0.8 instead of 1.2 s, ~0.5 points
                            # more words wrong); None: only on computers with less than BIG_RAM
BIG_RAM = 15.0              # GB (a "16 GB" laptop reports ~15.7)
INT8_KEEP = ("down_proj",)  # ... except these, kept 32-bit
WEIGHT, WORDS = 0.7, 2.0    # total = beam score + WEIGHT * log P(guess | prompt) + WORDS * words
TOP = 10                    # re-rank only the reader's best TOP guesses
PARTNER_LINES = 1           # the prompt: the other person's last line (as measured) ...
USE_OWN, USE_TOPIC = False, True  # ... with / without your last sentences and --topic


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

    def __init__(self, topic=None, max_lines=6, max_age=180.0, own=True, partner_lines=None):
        """own: your sentences go into the prompt; partner_lines: only the other person's last
        N lines do (None: all recent ones)."""
        self.topic, self.max_lines, self.max_age = topic, max_lines, max_age
        self.own, self.partner_lines = own, partner_lines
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
        lines = self.recent(now)
        if self.partner_lines is not None:
            keep = [i for i, (w, _) in enumerate(lines) if w == PARTNER][-self.partner_lines:] if self.partner_lines else []
            lines = [x for i, x in enumerate(lines) if x[0] != PARTNER or i in keep]
        return make_prompt([(w, t) for w, t in lines if self.own or w != OWN], self.topic)

    def last_partner(self, now=None):
        said = [t for w, t in self.recent(now) if w == PARTNER]
        return said[-1] if said else None


def total_ram_gb():
    """The computer's memory in GB (None if unknown)."""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                            ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong), ("aext", ctypes.c_ulonglong)]
            m = MS()
            m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (OSError, ValueError, AttributeError):
        return None


def use_int8(full=False, small=False):
    """--context-full-precision / --context-int8, else INT8, else by the computer's memory."""
    if full or small:
        return small and not full
    if INT8 is not None:
        return INT8
    ram = total_ram_gb()
    return ram is not None and ram < BIG_RAM


def _give_back_memory():
    """The float weights replaced by 8-bit ones are freed, but Linux's allocator may keep the
    pages; hand them back to the system (Windows does this by itself)."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class Scorer:
    """log P(guess | prompt) under a local causal text model. The prompt is run once and its
    key/value cache shared by all guesses, so a list of 40 guesses costs ~40 x 12 tokens."""

    def __init__(self, model=MODEL, int8=False, background=False, bf16=False):
        self.name, self.int8, self.bf16 = model, int8, bf16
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
        lm = AutoModelForCausalLM.from_pretrained(
            self.name, torch_dtype=torch.bfloat16 if self.bf16 else torch.float32).eval()
        if self.int8:  # in place; not the output layer (it shares the word table) nor the
            # MLP down-projections (their inputs have outliers: all 8-bit lost ~2 points of WER)
            out = lm.get_output_embeddings()
            names = {n for n, mod in lm.named_modules() if isinstance(mod, torch.nn.Linear) and mod is not out
                     and not n.endswith(INT8_KEEP)}
            lm = torch.ao.quantization.quantize_dynamic(lm, names, dtype=torch.qint8, inplace=True)
            _give_back_memory()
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
