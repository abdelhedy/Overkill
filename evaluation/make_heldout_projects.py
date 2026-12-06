"""Held-out sample projects, written AFTER the profiler rules were fixed and never used to tune them.
Labels were set before running the profiler. Usage: python evaluation/make_heldout_projects.py evaluation/heldout_projects"""
import json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "evaluation/heldout_projects"
def w(path, text="", size=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if size else "w") as f:
        f.write(os.urandom(size) if size else text)
NB = lambda src: json.dumps({"cells": [{"cell_type": "code", "source": src}]})
P = {
 "django_api": (["coding"], lambda d: [w(f"{d}/api/views.py", "from rest_framework import viewsets\nimport django\n"), w(f"{d}/api/models.py", "from django.db import models\n"),
                w(f"{d}/api/migrations/0001.sql", "CREATE TABLE x();"), w(f"{d}/manage.py", "import os\n"), w(f"{d}/requirements.txt", "django\n")]),
 "kaggle_competition": (["coding", "math"], lambda d: [w(f"{d}/eda.ipynb", NB(["import pandas as pd\n", "import xgboost\n", "import matplotlib.pyplot as plt\n"])),
                        w(f"{d}/train.csv", "a,b\n" * 8000), w(f"{d}/test.csv", "a,b\n" * 3000)] + [w(f"{d}/plots/fig_{i}.png", size=30000) for i in range(8)]),
 "medical_imaging": (["coding", "visual"], lambda d: [w(f"{d}/model.py", "import torch\nimport torchvision\n# segmentation of scans\n")] + [w(f"{d}/scans/s{i}.dcm", size=50000) for i in range(50)]),
 "marketing_docs": (["instruction_following"], lambda d: [w(f"{d}/campaign_{i}.docx", size=40000) for i in range(6)] + [w(f"{d}/deck_{i}.pptx", size=200000) for i in range(3)] + [w(f"{d}/ideas.md", "slogan ideas " * 50)]),
 "research_lit_review": (["long_context", "instruction_following"], lambda d: [w(f"{d}/papers/p{i}.pdf", size=900000) for i in range(25)] + [w(f"{d}/review_draft.md", "In this review " * 800), w(f"{d}/notes.txt", "key ideas " * 300), w(f"{d}/outline.md", "1. intro")]),
 "discord_bot_tools": (["coding", "agentic_tool_use"], lambda d: [w(f"{d}/bot.py", "import discord\nimport openai\nresp = client.chat.completions.create(model=m, messages=msgs, tools=TOOLS)\n# handle tool_calls\n"), w(f"{d}/tools.json", '[{"type":"function"}]')]),
 "stats_homework": (["coding", "math"], lambda d: [w(f"{d}/hw{i}.R", "library(ggplot2)\nlm(y ~ x)\n") for i in range(4)] + [w(f"{d}/data.csv", "x,y\n" * 500)]),
 "novel_manuscript": (["instruction_following", "long_context"], lambda d: [w(f"{d}/chapters/chapter_{i}.docx", size=110000) for i in range(20)] + [w(f"{d}/characters.md", "Amira, 32, " * 100)]),
 "mobile_app": (["coding"], lambda d: [w(f"{d}/lib/main.dart", "void main(){}"), w(f"{d}/lib/home.dart", "x"), w(f"{d}/android/MainActivity.kt", "x")] + [w(f"{d}/assets/icons/ic_{i}.png", size=2000) for i in range(30)]),
    "chem_lab": (["coding", "science_reasoning", "math"], lambda d: [w(f"{d}/descriptors.py", "from rdkit import Chem\nimport numpy as np\n# molecule descriptors\n"), w(f"{d}/results.xlsx", size=50000)] + [w(f"{d}/reports/lab_{i}.docx", size=60000) for i in range(4)]),
}
labels = {}
for name, (caps, make) in P.items():
    make(f"{root}/{name}"); labels[name] = caps
json.dump(labels, open(f"{root}/labels.json", "w"), indent=1)
print(len(labels), "held-out projects in", root)
