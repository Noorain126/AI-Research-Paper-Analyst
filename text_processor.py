
import re


def clean_text(text):
    """
    Remove unnecessary spaces and blank lines.
    """

    # Replace multiple spaces with a single space
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove excessive blank lines
    text = re.sub(r'\n+', '\n', text)

    # Remove unnecessary spaces at the beginning and end
    text = text.strip()

    return text


def make_chunks(text, chunk_size=3000, overlap=300):
    """
    Divide text into smaller overlapping chunks.
    """

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Test the functions
if __name__ == "__main__":

    from pdf_reader import pdf_to_text

    pdf_path = "sample_papers/sample.pdf"

    print("Extracting PDF text...")

    text = pdf_to_text(pdf_path)

    print("Cleaning text...")

    cleaned_text = clean_text(text)

    print("Creating chunks...")

    chunks = make_chunks(cleaned_text)

    print("\nText processing successful!")

    print("Original characters:", len(text))
    print("Cleaned characters:", len(cleaned_text))
    print("Total chunks:", len(chunks))

    print("\nFirst chunk preview:\n")
    print(chunks[0][:500])
