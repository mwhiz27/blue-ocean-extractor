"""Bundle analysis output into one self-contained page: dist/index.html.
Run after: python3 fetch.py && python3 analyze.py terms && python3 analyze.py score
"""
import json, re, pathlib, collections, datetime
import analyze as A

ROOT = pathlib.Path(__file__).parent
cb = json.loads((ROOT / "codebook.json").read_text())
sents = json.loads((ROOT / "data" / "sentences.json").read_text())
terms = json.loads((ROOT / "data" / "terms.json").read_text())
meta = json.loads((ROOT / "data" / "raw" / "meta.json").read_text())
val = json.loads((ROOT / "data" / "validation_sample.json").read_text())
dn = json.loads((ROOT / "domain_neutral.json").read_text())

# share-of-voice denominators and corpus sizes
red_total = collections.Counter(t for s in sents if s["src"] == "reddit" for t in s["t"])
comments, apps = A.load_corpus()
n_comments = collections.Counter()
for d in comments:
    for k, rx in A.TOUR_RX.items():
        if rx.search(d["text"]):
            n_comments[k] += 1
app_stats = {}
for k in A.TOURS:
    rs = [a for a in apps if a["app_of"] == k]
    if rs:
        app_stats[k] = {"n": len(rs), "mean": sum(r["stars"] for r in rs) / len(rs),
                        "first": min(r["date"] for r in rs), "last": max(r["date"] for r in rs),
                        "dist": [sum(1 for r in rs if r["stars"] == i) for i in range(1, 6)]}

# step-1 term table: which attribute (if any) each discovered term maps to
rx = {a["key"]: re.compile(r"\b(" + "|".join(a["patterns"]) + r")", re.I) for a in cb["attributes"]}
term_rows = []
for r in terms["terms"]:
    if r["proper_noun"]:
        continue
    hit = [k for k, x in rx.items() if x.fullmatch(r["term"]) or x.match(r["term"])]
    term_rows.append([r["term"], r["total"], [r["by_tour"][t] for t in A.TOURS], hit[0] if hit else ""])
term_rows = term_rows[:300]
names = [[r["term"], r["total"]] for r in terms["terms"] if r["proper_noun"]][:40]

rows = [[s["t"], s["a"], s["q"], s["d"], s["u"], 1 if s["src"] == "appstore" else 0, s.get("stars")]
        for s in sents if s["a"]]

# sensitivity: openings under 4 polarity cuts x 5 shrinkage weights (same rules as the page)
import math
def openings_at(thr, m):
    p = dict(cb["params"], polarity_threshold=thr, prior_weight=m)
    T = A.score_table(sents, cb["attributes"], p)
    com, gap = [], []
    for a in cb["attributes"]:
        k = a["key"]; c = T[k]
        if not (sum(x["n"] for x in c.values()) >= p["min_mentions"] and sum(1 for x in c.values() if x["n"] >= 3) >= p["min_tours"]):
            continue
        ok = {t: x for t, x in c.items() if x["n"] >= p["low_evidence_n"]}
        if len(ok) < 2:
            continue
        def se(x):
            q = (x["score"] - 1) / 4
            return 4 * math.sqrt(max(q * (1 - q), 1e-9) / max(1, x["pos"] + x["neg"] + m))
        hi = max(ok, key=lambda t: ok[t]["score"]); lo = min(ok, key=lambda t: ok[t]["score"])
        d = ok[hi]["score"] - ok[lo]["score"]; z = d / math.sqrt(se(ok[hi]) ** 2 + se(ok[lo]) ** 2)
        if ok[hi]["score"] <= p["gap_ceiling"]:
            gap.append(k)
        elif len(ok) >= 3 and d <= p["commoditized_range"] and z < 1.645:
            com.append(k)
    return com, gap
grid = [(t, m) for t in (0.05, 0.1, 0.2, 0.3) for m in (0, 5, 10, 20, 30)]
sens = {"settings": len(grid), "com": collections.Counter(), "gap": collections.Counter()}
for t, m in grid:
    c, g = openings_at(t, m); sens["com"].update(c); sens["gap"].update(g)

DATA = {
    "sensitivity": sens,
    "tours": [[k, v[0]] for k, v in A.TOURS.items()],
    "attributes": cb["attributes"], "params": cb["params"], "how_built": cb["how_built"],
    "rows": rows, "reddit_sentences": red_total, "reddit_comments": n_comments,
    "app": app_stats, "terms": term_rows, "names": names,
    "validation": [{"attr": v["attr"], "human": v["human"], "model": v["vader_label"], "v": v["vader"],
                    "q": v["q"], "t": v["tours"]} for v in val],
    "neutral": dn, "window": meta["window"], "fetched": meta["fetched"],
    "built": datetime.date.today().isoformat(),
}
html = (ROOT / "template.html").read_text().replace("/*__DATA__*/null", json.dumps(DATA, separators=(",", ":")))
(ROOT / "dist").mkdir(exist_ok=True)
(ROOT / "dist" / "index.html").write_text(html)
print("dist/index.html", len(html) // 1024, "KB;", len(rows), "coded sentences")
