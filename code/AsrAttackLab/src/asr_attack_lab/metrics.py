import re


def normalize(text):
    # LibriSpeech evaluation: case/punctuation insensitive; preserve internal apostrophes.
    return " ".join(re.sub(r"[^A-Z0-9' ]", " ", text.upper()).split())


def distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1]


def score(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    rw, hw = r.split(), h.split()
    rc, hc = r.replace(" ", ""), h.replace(" ", "")
    we, ce = distance(rw, hw), distance(rc, hc)
    return {"wer": we / max(1, len(rw)), "cer": ce / max(1, len(rc)),
            "word_errors": we, "reference_words": len(rw),
            "char_errors": ce, "reference_chars": len(rc), "exact": r == h}
