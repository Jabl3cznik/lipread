CLEANUP_PROMPT = (
    "You fix the output of a lip-reading model. The input is in all caps and may "
    "contain words that were misread because they look similar on the lips "
    "(for example p/b/m, f/v, t/d/n). Change only words that clearly do not fit; "
    "keep the other words and the word order. Do not add new content. "
    "Return only the corrected sentence with normal capitalization and punctuation."
)


# The lip reader sometimes writes compound words as two words ("SOME ONE").
# Only unambiguous pairs are joined ("any one", "every one", "in to" can be correct).
COMPOUNDS = {
    "some one": "someone", "some body": "somebody", "some thing": "something", "some where": "somewhere",
    "any body": "anybody", "any thing": "anything", "any where": "anywhere",
    "every body": "everybody", "every thing": "everything", "every where": "everywhere",
    "no body": "nobody", "no where": "nowhere",
    "my self": "myself", "your self": "yourself", "him self": "himself", "her self": "herself",
    "it self": "itself", "our selves": "ourselves", "them selves": "themselves",
    "to day": "today", "to night": "tonight", "to morrow": "tomorrow",
    "with out": "without", "can not": "cannot", "week end": "weekend", "break fast": "breakfast",
}


def tidy(text):
    text = " " + " ".join(text.strip().lower().split()) + " "
    for split, joined in COMPOUNDS.items():
        text = text.replace(f" {split} ", f" {joined} ")
    text = text.strip()
    if not text:
        return ""
    text = " " + text + " "
    text = text.replace(" i ", " I ").replace(" i'", " I'").strip()
    text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        text += "."
    return text


class Cleanup:
    def __init__(self, model):
        self.model = model
        self.client = None
        if model:
            try:
                import ollama
                self.client = ollama.Client()
                self.client.list()  # fails fast if Ollama is not running
            except Exception:
                print("Ollama is not running - raw lip-reading text will be typed.")
                self.client = None

    def __call__(self, raw):
        if not raw.strip():
            return ""
        if self.client is None:
            return tidy(raw)
        try:
            r = self.client.chat(model=self.model, think=False, messages=[
                {"role": "system", "content": CLEANUP_PROMPT},
                {"role": "user", "content": raw}])
            text = r["message"]["content"].strip().strip('"')
            return tidy(text) if text else tidy(raw)
        except Exception as e:
            print(f"Cleanup failed ({e}); typing raw text.")
            return tidy(raw)
