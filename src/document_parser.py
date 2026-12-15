from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_FORMATS = {".pdf", ".docx", ".txt"}

def extract_text(file_path: str | Path) -> str:
    """
    Extract plain text from a PDF, DOCX, or TXT file.

    Args:
        file_path: Path to the resume.

    Returns:
        Extracted text as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the format is unsupported or the file has no extractable text.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Not a file: {file_path}")

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    if extension == ".txt":
        text = _extract_from_txt(file_path)

    elif extension == ".pdf":
        text = _extract_from_pdf(file_path)

    else:
        text = _extract_from_docx(file_path)

    text = text.strip()

    if not text:
        raise ValueError(
            f"No extractable text found in the file: {file_path.name}"
        )

    return text

def _extract_from_txt(file_path: Path) -> str:
    """Read text from a TXT file."""

    try:
        return file_path.read_text(encoding="utf-8")

    except UnicodeDecodeError:
        return file_path.read_text(encoding="cp1252")

def _extract_from_pdf(file_path: Path) -> str:
    """Extract text from all pages of a PDF."""

    reader = PdfReader(str(file_path))

    pages = []

    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)

    return "\n".join(pages)

def _extract_from_docx(file_path: Path) -> str:
    """Extract text from paragraphs and tables in a DOCX file."""

    document = Document(str(file_path))

    content = []

    # Extract paragraphs
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)

    # Extract table content
    for table in document.tables:
        for row in table.rows:
            row_text = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if row_text:
                content.append(" | ".join(row_text))

    return "\n".join(content)