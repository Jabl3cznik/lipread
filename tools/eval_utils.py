import re


def norm(s):
    s = s.lower().replace("'", "")
    return re.sub(r"[^a-z0-9 ]+", " ", s).split()


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def wer_counts(ref, hyp):
    r, h = norm(ref), norm(hyp)
    return edit_distance(r, h), len(r)
