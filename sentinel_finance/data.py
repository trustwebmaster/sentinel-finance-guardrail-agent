"""Extracts the private analyst-report PDFs that back the RAG tool."""

import os
import zipfile
from . import config  # noqa: F401  (loads API keys and runtime setup)


# =============================================================================
# =============================================================================
# Upload Project_2_dataset.zip (the 5 company AI-initiative PDFs) to your
#   1. Extract all files from "Project_2_dataset.zip" into os.getcwd()
#   2. Build DATA_DIR = path to the "Companies-AI-Initiatives" folder
#   3. Print the list of PDFs to confirm all 5 reports are present

EXTRACT_DIR = os.getcwd()

with zipfile.ZipFile("Project_2_dataset.zip") as z:
    z.extractall(EXTRACT_DIR)

DATA_DIR = os.path.join(EXTRACT_DIR, "Companies-AI-Initiatives")

pdf_files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))
print(f"Extracted {len(pdf_files)} analyst reports: {pdf_files}")
# ────────────
print("Dataset ready:", os.listdir(DATA_DIR))
