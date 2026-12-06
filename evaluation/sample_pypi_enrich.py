import json, random, sys, tarfile, io, urllib.request, concurrent.futures as cf, collections
from pathlib import Path
sys.argv += []
exec(open("sample.py").read().split("out = []")[0])  # same names order + info()
done = set(json.load(open("pypi/labels.json")))
cnt = collections.Counter(); out = []
with cf.ThreadPoolExecutor(48) as ex:
    for i in range(0, len(names), 1600):
        for r in ex.map(info, names[i:i+1600]):
            if r and r[0] not in done and len(r[2]) > 1 and any(cnt[c] < 12 for c in r[2][1:]):
                out.append(r); cnt.update(r[2][1:])
        print(i + 1600, dict(cnt), flush=True)
        if all(cnt[c] >= 12 for c in ["visual", "math", "science_reasoning"]) or i > 120000: break
root = Path("pypi"); labels = json.load(open(root / "labels.json")); meta = json.load(open("classifiers.json"))
for n, url, lab, cl in out:
    try:
        data = urllib.request.urlopen(url, timeout=60).read()
        with tarfile.open(fileobj=io.BytesIO(data)) as t: t.extractall(root / n, filter="data")
        labels[n] = lab; meta[n] = cl
    except Exception as e: print("skip", n, e)
json.dump(labels, open(root / "labels.json", "w"), indent=1); json.dump(meta, open("classifiers.json", "w"), indent=1)
print(len(labels), collections.Counter(c for v in labels.values() for c in v))
