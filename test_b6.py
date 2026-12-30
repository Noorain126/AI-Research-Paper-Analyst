import glob
import json
import os
import time
import pymupdf
from prompts_b import extract_results_and_limitations


def read_pdf_text(pdf_path: str, max_chars: int = 22000) -> str:
    """Reads PDF text, drops trailing References, and keeps beginning + end of the paper."""
    doc = pymupdf.open(pdf_path)
    pages = [page.get_text() for page in doc]
    doc.close()
    combined = "\n".join(pages)

    ref_pos = combined.rfind("\nReferences\n")
    if ref_pos == -1:
        ref_pos = combined.rfind("\nREFERENCES\n")
    if ref_pos > 5000:
        combined = combined[:ref_pos]

    if len(combined) <= max_chars:
        return combined

    return combined[:9000] + "\n\n[...middle section skipped...]\n\n" + combined[-(max_chars - 9000):]


if __name__ == "__main__":
    pdf_files = sorted(glob.glob(os.path.join("test_papers", "*.pdf")))

    if not pdf_files:
        print("No PDF files found in test_papers/ folder. Please add 5 PDFs first.")
    else:
        # Load already-successful results from b6_results.json
        existing_by_file = {}
        if os.path.exists("b6_results.json"):
            with open("b6_results.json", "r", encoding="utf-8") as f:
                for item in json.load(f):
                    if "error" not in item:
                        existing_by_file[item["file"]] = item

        print(f"Found {len(pdf_files)} PDF(s). Testing Results and Limitations...\n")
        all_outputs = []

        for idx, pdf_path in enumerate(pdf_files, start=1):
            filename = os.path.basename(pdf_path)

            if filename in existing_by_file:
                print(f"[{idx}/{len(pdf_files)}] Skipping (already succeeded): {filename}")
                all_outputs.append(existing_by_file[filename])
                continue

            print(f"[{idx}/{len(pdf_files)}] Reading: {filename}")
            text = read_pdf_text(pdf_path)

            if len(text.strip()) < 100:
                record = {
                    "file": filename,
                    "error": "No readable text found (scanned image PDF).",
                }
            else:
                try:
                    extracted = extract_results_and_limitations(text)
                    record = {
                        "file": filename,
                        "characters_read": len(text),
                        "results": extracted["results"],
                        "limitations": extracted["limitations"],
                    }
                except Exception as err:
                    record = {
                        "file": filename,
                        "error": str(err),
                    }

            all_outputs.append(record)
            print(json.dumps(record, indent=2))
            print("-" * 50)

            if idx < len(pdf_files):
                time.sleep(4)

        with open("b6_results.json", "w", encoding="utf-8") as f:
            json.dump(all_outputs, f, indent=2)

        print("Saved all outputs to b6_results.json!")