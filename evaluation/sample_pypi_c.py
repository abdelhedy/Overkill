import json, random, re, tarfile, io, urllib.request, concurrent.futures as cf, collections
from pathlib import Path
random.seed(7)
names = [p["name"] for p in json.load(open("simple.json"))["projects"]]; random.shuffle(names)
done = set(json.load(open("pypi/labels.json")))
VIS = re.compile(r"^Topic :: (Scientific/Engineering :: (Image Recognition|Image Processing)|Multimedia :: (Graphics|Video))")
MATH = re.compile(r"^Topic :: Scientific/Engineering :: Mathematics")
SCI = re.compile(r"^Topic :: Scientific/Engineering :: (Chemistry|Physics|Bio-Informatics|Astronomy|Atmospheric Science|Medical Science Apps)")
def info(n):
    if n in done: return None
    try: d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{n}/json", timeout=15))
    except Exception: return None
    i = d["info"]; cl = i.get("classifiers") or []
    if not any(c.startswith("Topic ::") for c in cl): return None
    sd = [u for u in d.get("urls", []) if u["packagetype"] == "sdist" and u["filename"].endswith(".tar.gz") and u["size"] < 20e6]
    if not sd: return None
    links = [i.get("home_page") or ""] + list((i.get("project_urls") or {}).values())
    gh = next((l for l in links if l and "github.com" in l), "")
    lab = ["coding"] + [k for k, r in [("visual", VIS), ("math", MATH), ("science_reasoning", SCI)] if any(r.match(c) for c in cl)]
    return dict(name=n, url=sd[0]["url"], labels=lab, tags=[c for c in cl if c.startswith("Topic ::")], github=gh, pypi=f"https://pypi.org/project/{n}/")
out, cnt = [], collections.Counter()
with cf.ThreadPoolExecutor(48) as ex:
    for i in range(0, 300000, 2000):
        for r in ex.map(info, names[i:i+2000]):
            if not r: continue
            if len(out) < 400: out.append(r | {"stage": "random"}); cnt.update(r["labels"][1:])
            elif len(r["labels"]) > 1 and any(cnt[c] < 50 for c in r["labels"][1:]): out.append(r | {"stage": "enriched"}); cnt.update(r["labels"][1:])
        print(i + 2000, len(out), dict(cnt), flush=True)
        if len(out) >= 400 and all(cnt[c] >= 50 for c in ["visual", "math", "science_reasoning"]): break
root = Path("pypi_c"); root.mkdir(exist_ok=True)
def dl(r):
    try:
        data = urllib.request.urlopen(r["url"], timeout=90).read()
        with tarfile.open(fileobj=io.BytesIO(data)) as t: t.extractall(root / r["name"], filter="data")
        return r
    except Exception: return None
with cf.ThreadPoolExecutor(16) as ex: got = [r for r in ex.map(dl, out) if r]
json.dump({r["name"]: r["labels"] for r in got}, open(root / "labels.json", "w"), indent=1)
json.dump({r["name"]: r for r in got}, open(root / "meta.json", "w"), indent=1)
print(len(got), collections.Counter(c for r in got for c in r["labels"]), collections.Counter(r["stage"] for r in got))
