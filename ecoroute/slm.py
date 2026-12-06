"""Local small language model (SLM) that judges what a task needs and how hard it is.

Rules can count files and imports but cannot tell "plot this CSV" from "derive a custom optimiser": both import numpy.
The SLM reads the prompt, attachment excerpts and a short project summary and returns
    {"skills": {"coding": 0-3, ...}, "complexity": 1-5, "answer_length": "Short|Medium|Long", "reason": "..."}.
Skill levels: 0 not needed, 1 minor, 2 important, 3 core. Levels become shares (coding 3 + maths 1 -> 75% / 25%).
Complexity sets the quality floor (easy tasks do not need the strongest model).

Runs fully offline through Ollama (https://ollama.com):  ollama pull qwen2.5:1.5b
The same SYSTEM prompt is used by colab/slm_evaluation.ipynb, so what we evaluate is what the app runs.
"""
from __future__ import annotations
import json, os, re, urllib.request
from collections import Counter
from pathlib import Path

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("ECOROUTE_SLM", "qwen2.5:1.5b")
SKILLS = {"coding": "coding", "maths": "math", "science": "science_reasoning", "knowledge": "knowledge_qa",
          "writing": "instruction_following", "long_documents": "long_context", "agents": "agentic_tool_use",
          "visual": "visual"}

# Complexity -> share of the baseline's benchmark score that must be kept on every needed skill.
# Benchmarks are hard tests; on easy tasks small models are already near their ceiling, so a lower floor
# costs little real quality. This mapping is a policy choice, shown to the user and editable in the app.
FLOOR_BY_COMPLEXITY = {1: 0.85, 2: 0.85, 3: 0.95, 4: 1.00, 5: 1.00}

SYSTEM = """You help choose an AI model for a task. Read the task and answer with JSON only:
{"skills": {"coding": L, "maths": L, "science": L, "knowledge": L, "writing": L, "long_documents": L, "agents": L, "visual": L},
 "complexity": N, "answer_length": "...", "reason": "..."}
skills: how much the AI model itself needs each ability, as a level L:
  0 = not needed, 1 = minor, 2 = important, 3 = core (the task is mainly about this).
  visual = the model must look at images. long_documents = the model must read a very long text.
  agents = the model must call tools or act in several steps. Most tasks have only one or two skills above 0.
complexity: 1 = trivial (formatting, a one-line fix, a simple plot), 2 = easy routine task,
  3 = standard task needing some reasoning, 4 = hard (multi-step reasoning, non-trivial algorithm or proof),
  5 = expert level (research problem, competition maths, complex system design).
answer_length: Short (a few lines), Medium (about a page), Long (several pages or a lot of code).
reason: one short sentence."""


def project_summary(scan: dict | None, folder: str | None, max_chars: int = 1500) -> str:
    """Compact, privacy-light description of a project: file types, main imports, README start."""
    if not scan:
        return ""
    ext = ", ".join(f"{n} {e or 'no-ext'}" for e, n in Counter(scan["ext_count"]).most_common(8))
    out = [f"Project files: {ext}."]
    if folder:
        imports = Counter()
        for p in list(Path(folder).rglob("*.py"))[:200]:
            try:
                for m in re.findall(r"^\s*(?:import|from)\s+([\w]+)", p.read_text(errors="ignore")[:20000], flags=re.M):
                    imports[m] += 1
            except OSError:
                pass
        if imports:
            out.append("Main imports: " + ", ".join(k for k, _ in imports.most_common(12)) + ".")
        for name in ["README.md", "README.rst", "README.txt", "readme.md"]:
            p = Path(folder) / name
            if p.exists():
                out.append("README: " + p.read_text(errors="ignore")[:max_chars].replace("\n", " "))
                break
    return " ".join(out)


def build_user_message(prompt: str, project: str = "", attachments: str = "") -> str:
    parts = []
    if project:
        parts.append(f"PROJECT: {project}")
    if attachments:
        parts.append(f"ATTACHED DOCUMENTS (excerpt): {attachments[:2000]}")
    parts.append(f"TASK: {prompt.strip() or '(no prompt: judge the typical task for this project)'}")
    return "\n\n".join(parts)


def parse(text: str) -> dict | None:
    """Parse the model's JSON answer; tolerate extra text around it."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    raw = d.get("skills", {})
    if isinstance(raw, list):  # tolerate a plain list: treat as "important"
        raw = {k: 2 for k in raw if isinstance(k, str)}
    levels = {}
    for k, v in (raw.items() if isinstance(raw, dict) else []):
        key = str(k).strip().lower().replace(" ", "_")
        try:
            lv = min(3, max(0, int(round(float(v)))))
        except (TypeError, ValueError):
            continue
        if key in SKILLS and lv > 0:
            levels[SKILLS[key]] = lv
    skills = sorted(levels, key=lambda k: -levels[k])
    try:
        cx = min(5, max(1, int(d.get("complexity", 3))))
    except (TypeError, ValueError):
        cx = 3
    length = str(d.get("answer_length", "Medium")).title()
    length = length if length in ("Short", "Medium", "Long") else "Medium"
    return {"skills": skills, "levels": levels, "complexity": cx, "answer_length": length, "reason": str(d.get("reason", ""))[:300]}


def available(model: str = DEFAULT_MODEL, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
        return any(n == model or n.startswith(model + ":") or n.split(":")[0] == model.split(":")[0] for n in names)
    except Exception:
        return False


def judge(prompt: str, project: str = "", attachments: str = "", model: str = DEFAULT_MODEL, timeout: float = 120) -> dict | None:
    """Ask the local SLM. Returns the parsed answer (+ seconds taken) or None if Ollama is not running."""
    import time
    body = json.dumps({"model": model, "stream": False, "format": "json", "options": {"temperature": 0, "seed": 0},
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": build_user_message(prompt, project, attachments)}]}).encode()
    t = time.time()
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = json.load(r)["message"]["content"]
    except Exception:
        return None
    out = parse(text)
    if out:
        out["seconds"] = round(time.time() - t, 1)
        out["model"] = model
    return out


def to_profile(levels: dict) -> dict:
    """SLM skill levels (1-3) -> shares summing to 1, usable by profiler.combine(). coding 3 + maths 1 -> 0.75 / 0.25."""
    from .profiler import CAPS
    tot = sum(levels.values())
    if not tot:
        return {}
    return {k: levels.get(k, 0) / tot for k in CAPS}
