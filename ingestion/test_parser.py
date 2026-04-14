from ingestion.parser import PDFParser

if __name__ == "__main__":
    parser = PDFParser()
    # Use any small PDF you have on your system, e.g.:
    # path = "uploads/sample.pdf"
    # text = parser.extract_text(path)
    # print(text[:500])
    print("PDFParser imported successfully.")
    print("Class methods:", [m for m in dir(parser) if not m.startswith("_")])