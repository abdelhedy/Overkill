import json, random, re, sys, tarfile, io, urllib.request, concurrent.futures as cf
from pathlib import Path
random.seed(42)
names = [p["name"] for p in json.load(open("simple.json"))["projects"]]
random.shuffle(names)
VIS = re.compile(r"^Topic :: (Scientific/Engineering :: (Image Recognition|Image Processing)|Multimedia :: (Graphics|Video))")
MATH = re.compile(r"^Topic :: Scientific/Engineering :: Mathematics")
SCI = re.compile(r"^Topic :: Scientific/Engineering :: (Chemistry|Physics|Bio-Informatics|Astronomy|Atmospheric Science|Medical Science Apps)")
def info(n):
    try:
        d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{n}/json", timeout=15))
    except Exception:
        return None
    cl = d["info"].get("classifiers") or []
    if not any(c.startswith("Topic ::") for c in cl): return None
    sd = [u for u in d.get("urls", []) if u["packagetype"] == "sdist" and u["filename"].endswith(".tar.gz") and u["size"] < 20e6]
    if not sd: return None
    lab = ["coding"] + [k for k, r in [("visual", VIS), ("math", MATH), ("science_reasoning", SCI)] if any(r.match(c) for c in cl)]
    return n, sd[0]["url"], lab, [c for c in cl if c.startswith("Topic ::")]
out = []
with cf.ThreadPoolExecutor(32) as ex:
    for i in range(0, len(names), 800):
        for r in ex.map(info, names[i:i+800]):
            if r: out.append(r)
        print(i + 800, len(out), flush=True)
        if len(out) >= 60: break
out = out[:60]
root = Path(sys.argv[1]); root.mkdir(exist_ok=True)
labels, meta = {}, {}
for n, url, lab, cl in out:
    try:
        data = urllib.request.urlopen(url, timeout=60).read()
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            t.extractall(root / n, filter="data")
        labels[n] = lab; meta[n] = cl
    except Exception as e:
        print("skip", n, e)
json.dump(labels, open(root / "labels.json", "w"), indent=1)
json.dump(meta, open("classifiers.json", "w"), indent=1)
print(len(labels), "projects")
