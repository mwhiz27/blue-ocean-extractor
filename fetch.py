"""Collect raw customer text for the Blue Ocean Attribute Extractor.

Sources (all public, no login):
  1. Apple App Store customer-review RSS feed (up to 10 pages x 50 reviews per app).
  2. r/golf comments via the Arctic Shift Reddit archive, full-text search per tour,
     one fixed 12-month window so every tour is drawn from the same community/time.

Output: data/raw/appstore_<key>.json, data/raw/reddit_<key>.json
Run: python3 fetch.py
"""
import json, time, urllib.request, urllib.parse, pathlib, datetime

RAW = pathlib.Path(__file__).parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "blue-ocean-extractor/1.0 (student research script)"}

TOURS = {
    "pga":  {"app": 489689106,  "reddit": ["PGA Tour"]},
    "liv":  {"app": None,       "reddit": ["LIV"]},           # LIV's fan app is no longer listed in the US App Store
    "dpwt": {"app": 573521629,  "reddit": ["DP World", "European Tour"]},
    "lpga": {"app": 444278124,  "reddit": ["LPGA"]},
    # TGL was dropped: the archive's full-text search for "TGL" timed out repeatedly (see README).
}
WINDOW = ("2025-12-01", "2026-12-01")
MONTH_CAP = 100  # comments per search term per month (keeps the year evenly covered)


def get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            print("   retry", i + 1, e)
            time.sleep(4 * (i + 1))
    return None


def appstore(key, app_id):
    out = []
    for page in range(1, 11):
        d = get(f"https://itunes.apple.com/us/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json")
        entries = (d or {}).get("feed", {}).get("entry", [])
        if isinstance(entries, dict):
            entries = [entries]
        entries = [e for e in entries if "im:rating" in e]
        if not entries:
            break
        for e in entries:
            out.append({
                "id": e["id"]["label"],
                "date": e["updated"]["label"][:10],
                "stars": int(e["im:rating"]["label"]),
                "title": e["title"]["label"],
                "text": e["content"]["label"],
                "version": e.get("im:version", {}).get("label"),
                "url": f"https://apps.apple.com/us/app/id{app_id}?see-all=reviews",
            })
        time.sleep(1)
    (RAW / f"appstore_{key}.json").write_text(json.dumps(out, indent=1))
    print(f"appstore {key}: {len(out)} reviews")


def months(a, b):
    d = datetime.date.fromisoformat(a); end = datetime.date.fromisoformat(b)
    while d < end:
        n = (d.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
        yield d.isoformat(), min(n, end).isoformat()
        d = n


def search(params):
    """Arctic Shift search with backoff; shrinks the page size when the server times out."""
    limit = 50
    for i in range(8):
        q = urllib.parse.urlencode({**params, "limit": limit})
        d = get(f"https://arctic-shift.photon-reddit.com/api/comments/search?{q}", tries=2)
        if d and d.get("data") is not None:
            return d["data"]
        limit = max(10, limit // 2)
        time.sleep(5 * (i + 1))
    print("   gave up on", params)
    return []


def reddit(key, terms):
    seen, out = set(), []
    for term in terms:
        for a, b in months(*WINDOW):
            after, got = a, 0
            while got < MONTH_CAP:
                rows = search({"subreddit": "golf", "body": term, "after": after, "before": b, "sort": "asc"})
                if not rows:
                    break
                for c in rows:
                    if c["id"] in seen or c.get("body") in ("[deleted]", "[removed]"):
                        continue
                    seen.add(c["id"]); got += 1
                    out.append({
                        "id": c["id"], "term": term,
                        "date": datetime.datetime.utcfromtimestamp(c["created_utc"]).strftime("%Y-%m-%d"),
                        "score": c.get("score"), "text": c["body"],
                        "url": f"https://www.reddit.com{c.get('permalink', '')}",
                    })
                after = int(rows[-1]["created_utc"]) + 1
                time.sleep(2)
            print(f"   {key}/{term} {a}: {got}")
    (RAW / f"reddit_{key}.json").write_text(json.dumps(out, indent=1))
    print(f"reddit {key}: {len(out)} comments")


if __name__ == "__main__":
    import sys
    only = sys.argv[1:]
    for k, t in TOURS.items():
        if t["app"] and not only:
            appstore(k, t["app"])
    for k, t in TOURS.items():
        if not only or k in only:
            reddit(k, t["reddit"])
    (RAW / "meta.json").write_text(json.dumps({"fetched": datetime.date.today().isoformat(),
                                                "window": WINDOW, "tours": TOURS}, indent=1))
