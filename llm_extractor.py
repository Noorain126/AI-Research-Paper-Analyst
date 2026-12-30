
import json
from google import genai
from dotenv import load_dotenv
import os

# Load Gemini API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)


def extract_methodology_and_datasets(chunks):
    """
    Extract methodology and datasets from research paper text using Gemini.
    """

    all_extractions = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"Analysing chunk {i}/{len(chunks)}...")

        prompt = f"""
You are a research paper analysis assistant.

Read the research paper text carefully.

Extract only these two details:

1. Methodology:
Explain the research methods, techniques, models or algorithms
explicitly mentioned in the text.

2. Datasets:
List the datasets explicitly mentioned in the text.

IMPORTANT RULES:
- Use only information present in the given text.
- Do not guess or invent information.
- If methodology is not mentioned, write "Not mentioned".
- If no dataset is mentioned, return an empty list.
- Return only valid JSON.
- Do not include explanations outside the JSON.

Required JSON format:
{{
    "methodology": "...",
    "datasets": ["...", "..."]
}}

Research paper text:
{chunk}
"""

        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            result_text = response.text.strip()

            # Remove JSON code formatting if Gemini adds it
            result_text = result_text.replace("```json", "").replace("```", "").strip()

            extracted_data = json.loads(result_text)
            all_extractions.append(extracted_data)

        except Exception as e:
            print(f"Error analysing chunk {i}: {e}")

    return all_extractions


if __name__ == "__main__":
    from pdf_reader import pdf_to_text
    from text_processor import clean_text, make_chunks

    pdf_path = "sample_papers/sample.pdf"

    print("Reading research paper...")
    text = pdf_to_text(pdf_path)

    print("Cleaning text...")
    cleaned_text = clean_text(text)

    print("Creating chunks...")
    chunks = make_chunks(cleaned_text)

    print("\nSending text to Gemini AI...")
    results = extract_methodology_and_datasets(chunks)

    print("\nExtraction completed!")
    print("\nExtracted information:\n")
    print(json.dumps(results, indent=4))

    with open("extraction_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\nResults saved to extraction_results.json")
