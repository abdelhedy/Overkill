"""Project profiler: turn a project folder (and optionally a prompt) into a capability-needs profile.

Rules are deliberately transparent: every weight comes with the evidence that produced it, so a user (or a jury)
can see *why* a capability was judged necessary. Precision/recall are measured in evaluate_profiler.py.
"""
from __future__ import annotations
import os, re
from collections import Counter, defaultdict
from pathlib import Path

CAPS = ["coding", "math", "science_reasoning", "knowledge_qa", "instruction_following",
        "long_context", "agentic_tool_use", "visual"]

SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "env", "__pycache__", ".idea", ".vscode", "dist", "build",
             ".mypy_cache", ".pytest_cache", "site-packages", ".ipynb_checkpoints", ".next", "target"}
CODE_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php",
            ".kt", ".swift", ".scala", ".sh", ".ps1", ".sql", ".r", ".m", ".jl", ".dart", ".vue", ".html", ".css", ".ipynb"}
DATA_EXT = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".feather", ".h5", ".npy"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".dcm"}
DOC_EXT = {".pdf", ".docx", ".doc", ".odt", ".rtf", ".pptx", ".epub"}
PROSE_EXT = {".md", ".txt", ".rst", ".tex"}
AUTHORED_EXT = {".md", ".txt", ".rst", ".docx", ".doc", ".odt", ".rtf"}
# a library import is a strong signal: the project cannot work without that capability
STRONG = {"agentic_tool_use": r"\b(langchain|langgraph|autogen|crewai|llama_index|smolagents|semantic_kernel|playwright|selenium|pyautogui)\b",
          "visual": r"\b(cv2|torchvision|ultralytics|skimage|PIL)\b"}
MIN_STRONG = 0.15

# import / keyword cues found inside text files -> capability, weight per hit (capped)
CUES = {
    "math": [r"\bimport (numpy|scipy|sympy|statsmodels)\b", r"\bfrom (scipy|sympy|statsmodels)\b", r"\bimport pandas\b",
             r"\\begin\{(equation|align)", r"\bsklearn\b", r"\bxgboost|lightgbm\b"],
    "science_reasoning": [r"\b(biopython|astropy|rdkit|pymatgen|ase|qiskit|openmm|mdanalysis)\b", r"\bfrom Bio\b",
                          r"\b(hypothesis|experiment|molecule|protein|quantum|thermodynamic)\b"],
    "visual": [r"\bimport (cv2|torchvision|ultralytics|skimage)\b", r"\bfrom (PIL|torchvision|ultralytics|skimage)\b",
               r"\b(image|vision|segmentation|object detection|ocr|yolo)\b"],
    "agentic_tool_use": [r"\b(langchain|langgraph|autogen|crewai|llama_index|semantic_kernel|smolagents)\b",
                         r"\b(function_call|tool_calls|tools\s*=|mcpServers|@tool)\b", r"\b(selenium|playwright|pyautogui)\b"],
    "long_context": [r"\b(rag|retrieval|vector ?store|embedding|chunk(ing)?)\b"],
}
TEXT_READ_EXT = CODE_EXT | PROSE_EXT | {".json", ".toml", ".yaml", ".yml", ".cfg", ".txt"}
MAX_FILES, MAX_READ = 5000, 200_000


def scan(folder: str) -> dict:
    """Collect raw evidence from a folder."""
    ext_count, ext_bytes, cue_hits = Counter(), Counter(), Counter()
    cue_examples = defaultdict(set)
    strong = set()
    n = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for f in files:
            n += 1
            if n > MAX_FILES:
                break
            p = Path(root) / f
            ext = p.suffix.lower()
            try:
                size = p.stat().st_size
            except OSError:
                continue
            ext_count[ext] += 1
            ext_bytes[ext] += size
            if ext in TEXT_READ_EXT and size < 5_000_000:
                try:
                    txt = p.open("r", encoding="utf-8", errors="ignore").read(MAX_READ)
                except OSError:
                    continue
                for cap, pat in STRONG.items():
                    if re.search(r"(import|from)\s+[\w.]*" + pat[2:], txt):
                        strong.add(cap)
                for cap, pats in CUES.items():
                    for pat in pats:
                        found = re.findall(pat, txt, flags=re.I)
                        if found:
                            cue_hits[cap] += min(len(found), 20)
                            m = re.search(pat, txt, flags=re.I)
                            cue_examples[cap].add(f"{p.name}: '{m.group(0).strip()}'")
    return {"ext_count": ext_count, "ext_bytes": ext_bytes, "cue_hits": cue_hits,
            "cue_examples": {k: sorted(v)[:4] for k, v in cue_examples.items()}, "files": min(n, MAX_FILES),
            "strong": strong}


def profile_from_scan(s: dict) -> tuple[dict, dict]:
    """Return (needs: cap -> weight in [0,1] summing to 1, evidence: cap -> list of reasons)."""
    c, b, h = s["ext_count"], s["ext_bytes"], s["cue_hits"]
    raw, ev = Counter(), defaultdict(list)
    n_code = sum(c[e] for e in CODE_EXT)
    if n_code:
        raw["coding"] += 2 + min(n_code, 50) / 5
        ev["coding"].append(f"{n_code} code files ({', '.join(e for e, _ in Counter({e: c[e] for e in CODE_EXT if c[e]}).most_common(3))})")
    n_data = sum(c[e] for e in DATA_EXT if e != ".json")
    if n_data:
        raw["math"] += 1 + min(n_data, 20) / 5
        ev["math"].append(f"{n_data} data files (csv/xlsx/parquet...)")
    n_img = sum(c[e] for e in IMG_EXT)
    if n_img >= 5:
        raw["visual"] += 1 + min(n_img, 200) / 20
        ev["visual"].append(f"{n_img} image files")
    doc_mb = sum(b[e] for e in DOC_EXT) / 1e6
    prose_kb = sum(b[e] for e in PROSE_EXT) / 1e3
    # ~ 1 MB of PDF ≈ 50k–150k tokens; > 100 KB of prose ≈ 25k tokens: beyond a short context
    if doc_mb > 0.5 or prose_kb > 100:
        raw["long_context"] += 2 + min(doc_mb, 50) / 5 + min(prose_kb, 2000) / 400
        ev["long_context"].append(f"{sum(c[e] for e in DOC_EXT)} documents ({doc_mb:.1f} MB) and {prose_kb:.0f} KB of text")
    # writing = documents the user *authors* (md/txt/docx...), not PDFs they read
    n_docs = sum(c[e] for e in AUTHORED_EXT)
    if n_docs and n_docs >= max(3, n_code):
        raw["instruction_following"] += 1 + min(n_docs, 30) / 10
        ev["instruction_following"].append(f"mostly prose: {n_docs} documents vs {n_code} code files")
    if c[".tex"]:
        raw["science_reasoning"] += 1
        raw["math"] += 1
        ev["math"].append(f"{c['.tex']} LaTeX files")
    for cap, k in h.items():
        raw[cap] += min(k, 40) / 8
        ev[cap].append(f"{k} cues in files, e.g. " + "; ".join(s["cue_examples"].get(cap, [])[:2]))
    tot = sum(raw.values())
    needs = {k: raw[k] / tot for k in CAPS} if tot else {k: 0.0 for k in CAPS}
    for cap in s.get("strong", set()):
        if needs[cap] < MIN_STRONG:
            rest = 1 - needs[cap]
            needs = {k: (MIN_STRONG if k == cap else v * (1 - MIN_STRONG) / rest) for k, v in needs.items()}
            ev[cap].append("library import found: the project depends on this capability")
    return needs, dict(ev)


def combine(project: dict | None, prompt: dict | None, w_prompt: float = 0.4) -> dict:
    """Blend project and prompt profiles (each cap -> weight). Missing side -> the other one alone."""
    if not project or not sum(project.values()):
        return prompt or {k: 0.0 for k in CAPS}
    if not prompt or not sum(prompt.values()):
        return project
    out = {k: (1 - w_prompt) * project.get(k, 0) + w_prompt * prompt.get(k, 0) for k in CAPS}
    t = sum(out.values())
    return {k: v / t for k, v in out.items()}


def required(needs: dict, threshold: float = 0.12) -> list[str]:
    """Capabilities that must be covered (weight >= threshold). Always at least the top one."""
    req = [k for k, v in sorted(needs.items(), key=lambda x: -x[1]) if v >= threshold]
    return req or [max(needs, key=needs.get)]


def profile_folder(folder: str) -> tuple[dict, dict, dict]:
    s = scan(folder)
    needs, ev = profile_from_scan(s)
    return needs, ev, s
