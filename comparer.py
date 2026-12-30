import glob
import json
import os
import pandas as pd
from prompts_b import call_gemini


def format_list_field(value) -> str:
    """Turns a JSON list like ['A', 'B'] into readable text for the table."""
    if isinstance(value, list):
        clean_items = [str(item).strip() for item in value if str(item).strip()]
        return "; ".join(clean_items) if clean_items else "Not mentioned"
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "Not mentioned"


def format_text_field(value) -> str:
    """Returns clean text or 'Not mentioned' if missing."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "Not mentioned"


def load_paper_jsons(folder_path: str) -> list:
    """Reads all .json files from a folder and returns them as a list."""
    pattern = os.path.join(folder_path, "*.json")
    file_paths = sorted(glob.glob(pattern))

    papers = []
    for path in file_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            papers.append(data)
    return papers


def build_comparison_table(papers: list) -> pd.DataFrame:
    """Joins paper JSON data into one side-by-side pandas comparison table."""
    if not papers:
        return pd.DataFrame()

    table_data = {}
    fields = ["Title", "Year", "Methodology", "Datasets", "Results", "Limitations"]

    for idx, paper in enumerate(papers, start=1):
        col_name = f"Paper {idx}"
        table_data[col_name] = [
            format_text_field(paper.get("title")),
            format_text_field(paper.get("year")),
            format_text_field(paper.get("methodology")),
            format_list_field(paper.get("datasets")),
            format_text_field(paper.get("results")),
            format_list_field(paper.get("limitations")),
        ]

    df = pd.DataFrame(table_data, index=fields)
    df.index.name = "Field"
    return df


def generate_comparison_summary(papers: list) -> str:
    """Asks Gemini to write a short comparison summary from the paper JSONs."""
    if not papers:
        return "No papers found to summarize."

    papers_json_text = json.dumps(papers, indent=2)

    prompt = f"""
You are an AI research paper analyst. Below is structured JSON data extracted from multiple research papers.
Write a short, clear comparison summary in Markdown with these exact 3 sections:

### 1. Strengths of Each Paper
- Briefly mention the main strength of each paper based ONLY on its methodology, datasets, or results.

### 2. Key Differences
- Briefly compare how the papers differ in methods, datasets, or results.

### 3. Common Gaps & Limitations
- List shared limitations or missing information across the papers.

STRICT RULES:
- Use ONLY the facts written in the JSON below.
- Do NOT invent any numbers, metrics, datasets, or claims.
- If a paper has "Not mentioned" for results or limitations, mention that the paper did not state them.
- Keep the total summary concise (around 150-220 words).

PAPERS DATA (JSON):
{papers_json_text}
"""

    return call_gemini(prompt, json_mode=False)


if __name__ == "__main__":
    loaded_papers = load_paper_jsons("sample_jsons")

    table = build_comparison_table(loaded_papers)
    print("Side-by-Side Comparison Table:")
    print(table.to_string())

    print("\nGenerating AI Comparison Summary... please wait 5-20 seconds...\n")
    summary = generate_comparison_summary(loaded_papers)
    print(summary)