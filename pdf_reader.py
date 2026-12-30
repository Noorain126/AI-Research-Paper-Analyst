
import pymupdf


def pdf_to_text(pdf_path):
    """
    Extract readable text from a PDF.
    """

    extracted_text = ""

    try:
        document = pymupdf.open(pdf_path)

        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text()

            extracted_text += f"\n--- Page {page_number} ---\n"
            extracted_text += page_text

        document.close()

        return extracted_text

    except Exception as e:
        print("Error while reading PDF:", e)
        return ""


if __name__ == "__main__":

    pdf_path = "sample_papers/sample.pdf"

    print("Reading research paper PDF...")

    text = pdf_to_text(pdf_path)

    if text:
        print("\nPDF text extracted successfully!")
        print("\nFirst 1500 characters:\n")
        print(text[:1500])
        print("\nTotal characters extracted:", len(text))
    else:
        print("\nNo text extracted.")
