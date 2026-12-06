"""Create small, labelled sample projects to test the profiler. Labels = capabilities a human judged necessary.
Usage: python evaluation/make_sample_projects.py evaluation/sample_projects"""
import json, os, sys, random
random.seed(0)
root = sys.argv[1] if len(sys.argv) > 1 else "evaluation/sample_projects"

def w(path, text="", size=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if size:
        with open(path, "wb") as f: f.write(os.urandom(size))
    else:
        with open(path, "w") as f: f.write(text)

PY = lambda imports, body="def main():\n    pass\n": "\n".join(f"import {i}" for i in imports) + "\n\n" + body
NB = lambda imports: json.dumps({"cells": [{"cell_type": "code", "source": [f"import {i}\n" for i in imports]}]})
P = {
 "flask_webapp": (["coding"], lambda d: [w(f"{d}/app.py", PY(["flask"], "app = flask.Flask(__name__)\n")), w(f"{d}/templates/index.html", "<html></html>"),
                   w(f"{d}/static/style.css", "body{}"), w(f"{d}/static/main.js", "console.log(1)"), w(f"{d}/models.py", PY(["sqlalchemy"])), w(f"{d}/README.md", "# Shop app")]),
 "react_frontend": (["coding"], lambda d: [w(f"{d}/src/App.tsx", "export default function App(){}"), w(f"{d}/src/Cart.jsx", "x"), w(f"{d}/src/index.css", "x"),
                     w(f"{d}/package.json", '{"name":"shop"}')] + [w(f"{d}/src/components/C{i}.tsx", "x") for i in range(8)]),
 "data_analysis": (["coding", "math"], lambda d: [w(f"{d}/analysis.ipynb", NB(["pandas", "numpy", "matplotlib.pyplot as plt"])),
                   w(f"{d}/sales_2024.csv", "a,b\n1,2\n" * 2000), w(f"{d}/sales_2025.csv", "a,b\n1,2\n" * 2000), w(f"{d}/regions.xlsx", size=40000)]),
 "ml_training": (["coding", "math"], lambda d: [w(f"{d}/train.py", PY(["torch", "numpy", "pandas"], "from sklearn.model_selection import train_test_split\n")),
                 w(f"{d}/features.py", PY(["numpy", "scipy"])), w(f"{d}/data/train.csv", "x\n" * 5000), w(f"{d}/data/test.csv", "x\n" * 1000)]),
 "cv_detection": (["coding", "visual"], lambda d: [w(f"{d}/detect.py", PY(["cv2", "numpy"], "from ultralytics import YOLO\n# object detection\n")),
                  w(f"{d}/utils.py", "from PIL import Image\n")] + [w(f"{d}/images/img_{i}.jpg", size=20000) for i in range(40)]),
 "photo_archive": (["visual"], lambda d: [w(f"{d}/2024/IMG_{i}.jpg", size=30000) for i in range(60)] + [w(f"{d}/notes.txt", "holiday pictures to caption")]),
 "thesis_writing": (["long_context", "instruction_following"], lambda d: [w(f"{d}/thesis_draft.docx", size=900000)]
                    + [w(f"{d}/references/paper_{i}.pdf", size=1200000) for i in range(6)] + [w(f"{d}/chapters/ch{i}.md", "Lorem ipsum " * 3000) for i in range(5)]),
 "legal_contracts": (["long_context"], lambda d: [w(f"{d}/contract_{i}.pdf", size=1000000) for i in range(10)]),
 "blog_writing": (["instruction_following"], lambda d: [w(f"{d}/posts/post_{i}.md", "My thoughts on remote work. " * 40) for i in range(12)]),
 "langchain_agent": (["coding", "agentic_tool_use"], lambda d: [w(f"{d}/agent.py", PY(["langchain"], "from langchain.agents import AgentExecutor\ntools = [search, calendar]\n")),
                     w(f"{d}/tools.py", "from langchain.tools import tool\n@tool\ndef search(q): ...\n@tool\ndef calendar(x): ...\n"), w(f"{d}/requirements.txt", "langchain\nopenai\n")]),
 "scraper_bot": (["coding", "agentic_tool_use"], lambda d: [w(f"{d}/bot.py", PY(["asyncio"], "from playwright.async_api import async_playwright\n")), w(f"{d}/config.yaml", "sites: []")]),
 "physics_sim": (["coding", "math", "science_reasoning"], lambda d: [w(f"{d}/sim.py", PY(["numpy", "scipy"], "# thermodynamic simulation of a quantum gas experiment\n")),
                 w(f"{d}/paper/main.tex", "\\begin{equation} E=mc^2 \\end{equation} hypothesis experiment " * 20)]),
 "bioinformatics": (["coding", "science_reasoning"], lambda d: [w(f"{d}/align.py", "from Bio import SeqIO\nimport numpy\n# protein alignment\n"),
                    w(f"{d}/data/seqs.fasta", ">a\nACGT\n" * 500), w(f"{d}/README.md", "protein molecule analysis")]),
 "rag_chatbot": (["coding", "agentic_tool_use", "long_context"], lambda d: [w(f"{d}/app.py", "from langchain.vectorstores import FAISS\nfrom langchain.agents import tool\n# retrieval chunking embedding\n"),
                 w(f"{d}/ingest.py", "import llama_index\n# chunking documents\n")] + [w(f"{d}/docs/manual_{i}.pdf", size=800000) for i in range(5)]),
 "finance_excel": (["math"], lambda d: [w(f"{d}/budget_{y}.xlsx", size=60000) for y in range(2019, 2026)]),
 "course_notes": (["math", "long_context"], lambda d: [w(f"{d}/notes/lecture_{i}.tex", "\\begin{align} \\int f \\end{align} " * 400) for i in range(12)]
                  + [w(f"{d}/slides_{i}.pdf", size=700000) for i in range(4)]),
}
labels = {}
for name, (caps, make) in P.items():
    make(f"{root}/{name}"); labels[name] = caps
json.dump(labels, open(f"{root}/labels.json", "w"), indent=1)
print(len(labels), "projects in", root)
