"""Closed-loop evaluation tasks: NIAH (single-token answers, ~10-token spans, decoy distractors) and Qasper (standard + padded-long).
All prompts are built as token ids; scoring is done on text the model GENERATED (never on router recall).
"""
import json, os, random, re, string, zipfile
from collections import Counter

FILLER = {}


def filler_ids(tok, need):
    """wikitext token stream used as haystack (cached parquet; wikitext-2 test is ~300k tokens)"""
    key = tok.name_or_path
    if key not in FILLER:
        from huggingface_hub import hf_hub_download
        import pandas as pd
        p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
        FILLER[key] = tok.encode("".join(pd.read_parquet(p)["text"].tolist()), add_special_tokens=False)
    ids = FILLER[key]
    while len(ids) < need:                                              # wrap around for very long haystacks
        ids = ids + ids
    return ids


def chat(tok, user, use_chat=True):
    if use_chat and getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
    return user + "\n"


# ----------------------------------------------------------------------------------------------------------- NIAH
WORDS = ["ZEPHYR", "KRYPTON", "OMEGA", "NEBULA", "QUASAR", "TUNDRA", "VORTEX", "HELIX"]
SINGLE = ["lighthouse", "volcano", "pelican", "harvest", "glacier", "compass", "lantern", "meadow", "anchor", "falcon", "marble",
          "orchid", "saddle", "thunder", "velvet", "canyon", "walnut", "cobalt", "ember", "tulip"]
ASKED = ["ALPHA", "BRAVO", "CHARLIE"]
DECOY = ["DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL", "INDIA", "JULIET", "KILO", "LIMA", "MIKE", "NOVEMBER", "OSCAR"]


def single_token_words(tok):
    return [w for w in SINGLE if len(tok.encode(" " + w, add_special_tokens=False)) == 1]


def make_answer(tok, variant, rng, pool):
    if variant == "short":
        w = rng.choice(pool); pool.remove(w); return w
    return f"{chr(65 + rng.randrange(26))}{chr(65 + rng.randrange(26))}-{rng.randrange(1000, 9999)}-{rng.choice(WORDS)}"


def build_niah(tok, T, variant, seed, depths=(0.2, 0.5, 0.8), use_chat=True):
    """variant: 'span' (~10-token codes) | 'short' (one-token answers) | 'decoy' (span + 12 decoy codes for other project names).
    Returns dict(ids, answers{name: str}, needle_idx{name: [token idx]}, depths, variant, T, prompt_len)."""
    rng = random.Random(seed * 7919 + T)
    pool = single_token_words(tok)
    assert variant != "short" or len(pool) >= 3, "tokenizer has too few single-token words"
    answers = {n: make_answer(tok, variant, rng, pool) for n in ASKED}
    kind = "word" if variant == "short" else "code"
    sent = lambda n, a: f"\n\nThe secret {kind} for Project {n} is {a}.\n\n"
    head = f"Below is a long document. {len(ASKED)} secret project {kind}s are hidden inside it. Remember them.\n\n"
    tail = f"\n\nNow list the secret {kind}s for {', '.join(ASKED)}, one per line, in the form 'ALPHA: <{kind}>'."
    fill = filler_ids(tok, T + 5000)
    off = rng.randrange(0, max(1, len(fill) - T - 10))
    F_total = T - 300
    for _ in range(10):
        bounds = [0.0] + list(depths) + [1.0]
        text, pos, marks = "", off, []
        decoys = []
        if variant == "decoy":                                          # decoys at random depths, distinct names
            decoys = [(rng.random(), n, make_answer(tok, "span", rng, pool)) for n in DECOY]
        segs = []
        for i in range(len(bounds) - 1):
            n = int(F_total * (bounds[i + 1] - bounds[i]))
            segs.append(("f", tok.decode(fill[pos:pos + n]), bounds[i], bounds[i + 1])); pos += n
            if i < len(ASKED):
                segs.append(("n", ASKED[i], None, None))
        # decoys are spliced into the filler segment covering their depth (never inside an asked needle)
        out = []
        for kind_, a, lo, hi in segs:
            if kind_ == "f" and decoys:
                mine = sorted(d for d in decoys if lo <= d[0] < hi or (hi == 1.0 and d[0] >= lo))
                if mine:
                    cuts = [0] + [int(len(a) * (d[0] - lo) / max(hi - lo, 1e-9)) for d in mine] + [len(a)]
                    parts = []
                    for j, d in enumerate(mine):
                        parts += [a[cuts[j]:cuts[j + 1]], sent(d[1], d[2])]
                    parts.append(a[cuts[len(mine)]:])
                    a = "".join(parts)
            out.append((kind_, a))
        body = "".join(a if k == "f" else sent(a, answers[a]) for k, a in out)
        user = head + body + tail
        prompt = chat(tok, user, use_chat)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc["input_ids"]) <= T:
            break
        F_total -= (len(enc["input_ids"]) - T) + 8
    offs = enc["offset_mapping"]
    needle_idx = {}
    for n in ASKED:
        s = prompt.find(sent(n, answers[n])) + len(f"\n\nThe secret {kind} for Project {n} is ")
        e = s + len(answers[n])
        needle_idx[n] = [i for i, (a, b) in enumerate(offs) if b > s and a < e]
    return dict(ids=enc["input_ids"], answers=answers, needle_idx=needle_idx, depths=list(depths), variant=variant, T=T,
                prompt_len=len(enc["input_ids"]), n_needle_tokens=[len(v) for v in needle_idx.values()])


def score_niah(text, answers):
    """exact retrieval of each asked code/word in the generated text (case-sensitive, whole string)"""
    return {n: (a in text) for n, a in answers.items()}


# --------------------------------------------------------------------------------------------------------- Qasper
QASPER_PROMPT = ("You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or "
                 "sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". "
                 "If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
                 "Article: {ctx}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence "
                 "if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the "
                 "question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {q}\n\nAnswer:")
PADDED_PROMPT = ("You are given several scientific articles, numbered 1..N, and a question about ONE of them. Answer the question as concisely "
                 "as you can, using a single phrase or sentence if possible. If the question cannot be answered based on that article, write "
                 "\"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any "
                 "explanation.\n\n{ctx}\n\nQuestion (about Article {k}): {q}\n\nAnswer:")
_QS = {}


def qasper_rows():
    if "rows" not in _QS:
        path = "/tmp/longbench/data/qasper.jsonl"
        if not os.path.exists(path):
            from huggingface_hub import hf_hub_download
            zipfile.ZipFile(hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")).extract("data/qasper.jsonl", "/tmp/longbench")
        _QS["rows"] = [json.loads(l) for l in open(path)]
    return _QS["rows"]


def build_qasper(tok, idx, padded_T=None, seed=0, use_chat=True):
    """standard: LongBench qasper item idx. padded: the item's article hidden among other articles until ~padded_T tokens."""
    rows = qasper_rows()
    r = rows[idx % len(rows)]
    if not padded_T:
        user = QASPER_PROMPT.format(ctx=r["context"], q=r["input"])
        ids = tok(chat(tok, user, use_chat), add_special_tokens=False)["input_ids"]
        return dict(ids=ids, answers=r["answers"], idx=idx, padded=False, prompt_len=len(ids))
    rng = random.Random(seed * 1009 + idx)
    own = len(tok.encode(r["context"], add_special_tokens=False))
    ratio = own / max(1, len(r["context"]))                              # tokens per character of this corpus
    seen, others = {r["context"][:200]}, []
    for j, x in enumerate(rows):                                          # one copy of every other article
        key = x["context"][:200]
        if key not in seen:
            seen.add(key); others.append(x)
    rng.shuffle(others)
    docs, tot = [], own
    for x in others:
        if tot >= padded_T - 600:
            break
        docs.append(x["context"]); tot += int(len(x["context"]) * ratio) + 8
    k = rng.randrange(len(docs) + 1)
    docs.insert(k, r["context"])
    while True:
        ctx = "\n\n".join(f"Article {i + 1}:\n{d}" for i, d in enumerate(docs))
        ids = tok(chat(tok, PADDED_PROMPT.format(ctx=ctx, k=k + 1, q=r["input"]), use_chat), add_special_tokens=False)["input_ids"]
        if len(ids) <= padded_T or len(docs) <= 2:
            break
        j = 0 if k != 0 else len(docs) - 1                              # drop a distractor to fit
        if j < k:
            k -= 1
        docs.pop(j)
    return dict(ids=ids, answers=r["answers"], idx=idx, padded=True, prompt_len=len(ids), article_pos=k + 1, n_articles=len(docs))


def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = _norm(pred).split(), _norm(gold).split()
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def score_qasper(pred, answers):
    pred = pred.strip().split("\n")[0]                                  # LongBench convention: first line
    return max(f1(pred, a) for a in answers)
