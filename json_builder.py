
import json


def build_final_json(extractions, title, year):
    """
    Combine chunk-wise Gemini results into the shared JSON format.
    """

    methodologies = []
    datasets = []

    for item in extractions:

        methodology = item.get("methodology", "Not mentioned")

        if methodology != "Not mentioned" and methodology not in methodologies:
            methodologies.append(methodology)

        for dataset in item.get("datasets", []):
            if dataset not in datasets:
                datasets.append(dataset)

    final_data = {
        "title": title,
        "year": year,
        "methodology": " ".join(methodologies) if methodologies else "Not mentioned",
        "datasets": datasets,
        "results": "Not mentioned",
        "limitations": []
    }

    return final_data


def validate_json(data):
    """
    Check whether all required JSON fields are present.
    """

    required_fields = [
        "title",
        "year",
        "methodology",
        "datasets",
        "results",
        "limitations"
    ]

    for field in required_fields:
        if field not in data:
            return False

    if not isinstance(data["datasets"], list):
        return False

    if not isinstance(data["limitations"], list):
        return False

    return True


if __name__ == "__main__":

    print("Loading Gemini extraction results...")

    with open("extraction_results.json", "r", encoding="utf-8") as file:
        extractions = json.load(file)

    title = "A Review of Generative AI in Computer Science Education: Challenges and Opportunities in Accuracy, Authenticity, and Assessment"

    year = "Not mentioned"

    print("Combining extracted information...")

    final_data = build_final_json(extractions, title, year)

    print("Validating JSON...")

    if validate_json(final_data):

        with open("final_paper.json", "w", encoding="utf-8") as file:
            json.dump(final_data, file, indent=4, ensure_ascii=False)

        print("\nJSON validation successful!")
        print("Final JSON saved as final_paper.json")

        print("\nFinal JSON:\n")
        print(json.dumps(final_data, indent=4, ensure_ascii=False))

    else:
        print("\nJSON validation failed!")
