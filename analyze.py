"""Blue Ocean Attribute Extractor: analysis engine.

  python3 analyze.py terms   -> step 1: discover candidate terms from customer text (data/terms.json)
  python3 analyze.py score   -> steps 2-4: code sentences to attributes (codebook.json), score, find openings
                                (data/results.json, consumed by build.py)

Every number is traceable: a score is arithmetic over sentence-level sentiment values,
and every sentence is kept with its source URL.
"""
import json, re, sys, math, pathlib, collections

ROOT = pathlib.Path(__file__).parent
RAW = ROOT / "data" / "raw"

TOURS = {  # display name, sentence-assignment pattern
    "pga":  ("PGA TOUR",      r"\bpga\s*tour\b(?!\s*(superstore|2k|golf shorts|shorts?|shirts?|polo|apparel|edition))|\bpgat\b|\bpga\b(?!\s*(tour|championship|champ|of america|show|merchandise|national|west|professional|pro\b|teaching|member))"),
    "liv":  ("LIV Golf",      r"\bliv\b"),
    "dpwt": ("DP World Tour", r"\bdp\s*world\b|\bdpwt\b|\beuropean tour\b|\beuro tour\b"),
    "lpga": ("LPGA",          r"\blpga\b"),
}
TOUR_RX = {k: re.compile(p, re.I) for k, (_, p) in TOURS.items()}

STOP = set("""a about above after again against all also am an and any are aren't as at be because been before being
below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few
for from further get gets getting got had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself just let's like me more most
mustn't my myself no nor not now of off on once only or other ought our ours ourselves out over own really same shan't she
she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then there there's
these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're
we've were weren't what what's when when's where where's which while who who's whom why why's will with won't would
wouldn't you you'd you'll you're you've your yours yourself yourselves im dont doesnt didnt thats theyre youre ive isnt
cant wont even still much many one two three lot lol yeah yes guy guys think know thing things going go gonna want say
said see make made way well back actually though since every something anything nothing people get really pretty sure
probably maybe never always already ever every year years time times right good bad better best new old last first next
come comes came take took look looks looking need around enough far feel feels give whole kind sort point mean means
another tour tours golf golfer golfers pga liv lpga tgl dp world european euro dpwt https www com reddit amp gt""".split())

WORD = re.compile(r"[a-z][a-z'\-]+")


def load_corpus():
    """All r/golf comments (deduped across tour searches) and App Store reviews, split to sentences."""
    comments, seen = [], set()
    for k in TOURS:
        f = RAW / f"reddit_{k}.json"
        for c in json.loads(f.read_text()) if f.exists() else []:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            comments.append({**c, "src": "reddit"})
    apps = []
    for k in TOURS:
        f = RAW / f"appstore_{k}.json"
        for r in json.loads(f.read_text()) if f.exists() else []:
            apps.append({**r, "src": "appstore", "app_of": k, "text": f'{r["title"]}. {r["text"]}'})
    return comments, apps


def sentences(text):
    text = re.sub(r"https?://\S+|\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^&gt;.*$|^>.*$", "", text, flags=re.M)  # drop quoted replies: not the commenter's words
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def assign(doc):
    """Sentence -> tours. A sentence belongs to a tour if it names it. An unnamed sentence inherits a
    tour only from the sentence immediately before it, and only if that sentence named exactly one tour
    ('LIV is X. They also Y.'). Anything further away is usually the commenter's own golf, not the tour."""
    sents = sentences(doc["text"])
    if doc["src"] == "appstore":
        return [(s, [doc["app_of"]]) for s in sents]
    out, prev = [], []
    for s in sents:
        named = [k for k, rx in TOUR_RX.items() if rx.search(s)]
        if named:
            out.append((s, named)); prev = named
        else:
            out.append((s, list(prev) if len(prev) == 1 else [])); prev = []
    return out


# ---------- sentiment: VADER (Hutto & Gilbert 2014) lexicon with its core rules ----------
LEX = {}
for line in (ROOT / "data" / "vader_lexicon.txt").read_text(encoding="utf-8").splitlines():
    w, v = line.split("\t")[:2]
    LEX[w] = float(v)
DOMAIN_NEUTRAL = json.loads((ROOT / "domain_neutral.json").read_text())["words"]
for w in DOMAIN_NEUTRAL:
    LEX[w] = 0.0
ADDED = json.loads((ROOT / "domain_neutral.json").read_text()).get("added", {})
LEX.update(ADDED)
PRONOUN = set("i you we they he she fans people everyone nobody who".split())
NEGATE = set("not no never none nobody nothing neither nor without cannot isn't aren't wasn't weren't don't doesn't "
             "didn't won't wouldn't can't couldn't shouldn't hasn't haven't hadn't aint ain't nope dont doesnt didnt "
             "isnt wasnt cant wont wouldnt shouldnt".split())
BOOST = {w: 0.293 for w in "absolutely amazingly completely considerably decidedly deeply enormously entirely especially "
         "exceptionally extremely fabulously greatly highly hugely incredibly intensely majorly more most particularly "
         "purely quite really remarkably so substantially thoroughly totally tremendously truly unbelievably "
         "unusually utterly very super".split()}
BOOST.update({w: -0.293 for w in "almost barely hardly kinda less little marginally occasionally partly scarcely "
              "slightly somewhat sorta".split()})


def vader(sent):
    toks = re.findall(r"[a-z']+|!", sent.lower())
    vals = []
    for i, t in enumerate(toks):
        v = LEX.get(t, 0.0)
        if t in ("like", "likes", "liked") and any(x in PRONOUN for x in toks[max(0, i - 3):i]):
            v = 2.0  # verb use ('I don't like LIV'); filler 'like' stays 0
        if v == 0.0:
            continue
        for j, d in ((1, 0.95), (2, 0.9), (3, 0.85)):  # booster words and negation in the 3 preceding tokens
            if i - j < 0:
                break
            b = BOOST.get(toks[i - j], 0)
            v += math.copysign(b * d, v) if b else 0
            if toks[i - j] in NEGATE:
                v *= -0.74
        vals.append((i, v))
    if "but" in toks:  # clause after "but" carries more weight
        k = toks.index("but")
        vals = [(i, v * (0.5 if i < k else 1.5)) for i, v in vals]
    s = sum(v for _, v in vals)
    if s:
        s += math.copysign(min(toks.count("!"), 4) * 0.292, s)
    return round(s / math.sqrt(s * s + 15), 4)


# ---------- step 1: term discovery ----------
def terms():
    comments, apps = load_corpus()
    df = collections.defaultdict(collections.Counter)   # term -> tour -> #sentences
    caps = collections.Counter(); lower = collections.Counter()
    nsent = collections.Counter()
    for doc in comments:
        for s, tours in assign(doc):
            if not tours:
                continue
            for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Za-z][a-z']+)\b", s):  # mid-sentence casing
                w = m.group(1)
                (caps if w[0].isupper() else lower)[w.lower()] += 1
            toks = [t.strip("'-") for t in WORD.findall(s.lower())]
            toks = [t for t in toks if len(t) > 2 and t not in STOP]
            grams = set(toks) | {f"{a} {b}" for a, b in zip(toks, toks[1:])}
            for t in tours:
                nsent[t] += 1
                for g in grams:
                    df[g][t] += 1
    rows = []
    for g, c in df.items():
        tot = sum(c.values())
        if tot < 15:
            continue
        w = g.split()[0]
        proper = caps[w] >= 3 * max(lower[w], 1) and caps[w] >= 5  # mostly capitalised mid-sentence = a name
        rows.append({"term": g, "total": tot, "tours_present": sum(1 for t in TOURS if c[t] >= 2),
                     "by_tour": {t: c[t] for t in TOURS}, "proper_noun": proper})
    rows.sort(key=lambda r: -r["total"])
    (ROOT / "data" / "terms.json").write_text(json.dumps({"sentences_per_tour": nsent, "terms": rows}, indent=1))
    print("sentences per tour:", dict(nsent))
    print("candidate terms:", len(rows))
    for r in [r for r in rows if not r["proper_noun"]][:250]:
        print(f'{r["total"]:5d} {r["tours_present"]} {r["term"]}')


# ---------- steps 2-4: code, score, find openings ----------
MASK = re.compile("|".join(p for _, p in TOURS.values()), re.I)
CLAUSE = re.compile(r"[;]|\b(?:but|whereas|although|though|however)\b", re.I)


def clause_at(s, pos):
    """The clause containing character position pos (split on punctuation and contrast words)."""
    start = 0
    for m in CLAUSE.finditer(s):
        if m.start() >= pos:
            return s[start:m.start()]
        start = m.end()
    return s[start:]


def score():
    cb = json.loads((ROOT / "codebook.json").read_text())
    attrs = cb["attributes"]
    rx = {a["key"]: re.compile(r"\b(" + "|".join(a["patterns"]) + r")", re.I) for a in attrs}
    EVAL = {a["key"]: a.get("evaluative_keywords", False) for a in attrs}
    comments, apps = load_corpus()
    out = []
    for doc in comments + apps:
        for s, tours in assign(doc):
            if not tours:
                continue
            masked = MASK.sub(" TOURNAME ", s)
            hits = {}
            for a, r in rx.items():
                ms = list(r.finditer(masked))
                if ms:  # sentiment of the clause(s) that carry the attribute, not the whole sentence
                    cl = " . ".join(dict.fromkeys(clause_at(masked, m.start()) for m in ms))
                    hits[a] = vader(cl if EVAL[a] else r.sub(" ", cl))  # descriptive keywords never score themselves
            if doc["src"] == "reddit" and not hits:
                # keep a count only: needed for share-of-voice denominators
                out.append({"t": tours, "a": {}, "src": "reddit"})
                continue
            out.append({"t": tours, "a": hits, "s": vader(s), "q": s[:400], "d": doc["date"],
                        "u": doc["url"], "src": doc["src"], "stars": doc.get("stars")})
    (ROOT / "data" / "sentences.json").write_text(json.dumps(out))
    print("sentences kept:", len(out), "coded:", sum(1 for o in out if o["a"]))
    # summary print (the authoritative scoring runs in the page; see score_table for the same arithmetic)
    tbl = score_table(out, attrs, cb["params"])
    for a in attrs:
        k = a["key"]
        print(f'{a["name"][:28]:28s}', "  ".join(f'{t}:{tbl[k][t]["score"]:.2f}({tbl[k][t]["n"]})' for t in TOURS))
    (ROOT / "data" / "results_check.json").write_text(json.dumps(tbl, indent=1))


def score_table(sents, attrs, p):
    """Score = 1 + 4 * shrunk positive share of polar mentions (Reddit only).
    pos/neg: VADER compound >= +thr / <= -thr. Shrinkage: m pseudo-mentions at the attribute's
    pooled positive share, so a cell with few mentions is pulled toward the industry average for
    that attribute instead of swinging to 1 or 5 on a handful of comments."""
    thr, m = p["polarity_threshold"], p["prior_weight"]
    red = [s for s in sents if s["src"] == "reddit"]
    total = collections.Counter(t for s in red for t in s["t"])
    tbl = {}
    for a in attrs:
        k = a["key"]
        cell = {t: {"pos": 0, "neg": 0, "neu": 0} for t in TOURS}
        for s in red:
            if k in s["a"]:
                for t in s["t"]:
                    c = cell[t]
                    v = s["a"][k]
                    c["pos" if v >= thr else "neg" if v <= -thr else "neu"] += 1
        P = sum(c["pos"] for c in cell.values()); N = sum(c["neg"] for c in cell.values())
        p0 = P / (P + N) if P + N else 0.5
        tbl[k] = {}
        for t, c in cell.items():
            n = c["pos"] + c["neg"] + c["neu"]
            share = (c["pos"] + m * p0) / ((c["pos"] + c["neg"] + m) or 1)
            tbl[k][t] = {**c, "n": n, "p0": p0, "score": 1 + 4 * share, "sov": n / total[t] if total[t] else 0}
    return tbl


if __name__ == "__main__":
    {"terms": terms, "score": score}[sys.argv[1]]()
