import os
import re
import fitz  # PyMuPDF
from typing import List, Dict, Any

class PDFParser:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def clean_text(self, text: str) -> str:
        """Cleans extracted text by normalizing whitespace, but keeping paragraph structure."""
        # Replace multiple spaces with a single space
        text = re.sub(r'[ \t]+', ' ', text)
        # Normalize consecutive newlines
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        # Strip leading/trailing whitespaces
        return text.strip()

    def split_text_into_chunks(self, text: str) -> List[str]:
        """
        Splits a single block of text (like a page) into overlapping chunks.
        Tries to split on paragraph breaks first, then sentence endings, then spaces.
        """
        if not text:
            return []

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            # End of the window
            end = min(start + self.chunk_size, text_len)
            
            if end == text_len:
                chunks.append(text[start:end])
                break

            # Find the best boundary within the overlap region
            # We want to find a split point between (end - chunk_overlap) and end
            search_start = max(start, end - self.chunk_overlap)
            overlap_text = text[search_start:end]

            split_pos = -1
            # 1. Try splitting at paragraph ends (\n\n or \n)
            for sep in ['\n\n', '\n']:
                pos = overlap_text.rfind(sep)
                if pos != -1:
                    split_pos = search_start + pos + len(sep)
                    break

            # 2. Try splitting at sentence endings (period/question/exclamation followed by space)
            if split_pos == -1:
                # Regex to search from the right for end of sentence markers
                matches = list(re.finditer(r'[.!?]\s', overlap_text))
                if matches:
                    split_pos = search_start + matches[-1].end()

            # 3. Try splitting at word boundaries (spaces)
            if split_pos == -1:
                pos = overlap_text.rfind(' ')
                if pos != -1:
                    split_pos = search_start + pos + 1

            # Fallback: hard cut
            if split_pos == -1 or split_pos <= start:
                split_pos = end

            chunks.append(text[start:split_pos].strip())
            start = split_pos

        return [c for c in chunks if c.strip()]

    def parse_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Parses a PDF file page by page and returns a list of chunk dictionaries.
        Each dictionary contains:
            - text: The chunk content
            - metadata: {source: filename, page: page_number_1_indexed, chunk_index: index_in_page}
            - chunk_id: Unique string key for vector store
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found at {pdf_path}")

        filename = os.path.basename(pdf_path)
        chunks = []

        try:
            doc = fitz.open(pdf_path)
            for page_idx, page in enumerate(doc):
                page_num = page_idx + 1
                raw_text = page.get_text("text")
                cleaned_text = self.clean_text(raw_text)
                
                if not cleaned_text:
                    continue

                page_chunks = self.split_text_into_chunks(cleaned_text)
                
                for chunk_idx, chunk_text in enumerate(page_chunks):
                    # Create a clean identifier
                    chunk_id = f"{filename}_p{page_num}_c{chunk_idx}"
                    
                    chunks.append({
                        "id": chunk_id,
                        "text": chunk_text,
                        "metadata": {
                            "source_file": filename,
                            "page_number": page_num,
                            "chunk_index": chunk_idx
                        }
                    })
            doc.close()
        except Exception as e:
            print(f"Error parsing PDF {pdf_path}: {e}")
            
        return chunks

# Quick visual test if run directly
if __name__ == "__main__":
    parser = PDFParser()
    # Test on one of the documents if we want
    test_path = r"data\documents\Leave Policy.pdf"
    if os.path.exists(test_path):
        results = parser.parse_pdf(test_path)
        print(f"Parsed {len(results)} chunks from {test_path}")
        if results:
            print("First chunk sample:")
            print(results[0])
