import unittest
from pathlib import Path

from src.document_parser import extract_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESUME_FOLDER = PROJECT_ROOT / "data" / "samples" / "resumes"

class TestDocumentParser(unittest.TestCase):

    def test_txt_extraction(self):
        file_path = RESUME_FOLDER / "resume_001.txt"

        text = extract_text(file_path)

        self.assertTrue(len(text) > 0)
        self.assertIn("Python", text)

    def test_pdf_extraction(self):
        file_path = RESUME_FOLDER / "resume_001.pdf"

        text = extract_text(file_path)

        self.assertTrue(len(text) > 0)
        self.assertIn("Python", text)

    def test_docx_extraction(self):
        file_path = RESUME_FOLDER / "resume_001.docx"

        text = extract_text(file_path)

        self.assertTrue(len(text) > 0)
        self.assertIn("Python", text)

if __name__ == "__main__":
    unittest.main()