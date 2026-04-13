from pathlib import Path

import fitz  # pymupdf


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def load_pdf(path: str) -> list[tuple[str, dict]]:
    doc = fitz.open(path)
    sections = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            sections.append((
                text,
                {"source_file": str(path), "page_number": page_num + 1},
            ))
    doc.close()
    return sections


def load_text(path: str) -> list[tuple[str, dict]]:
    text = Path(path).read_text(encoding="utf-8")
    return [(text, {"source_file": str(path)})]


def load_markdown(path: str) -> list[tuple[str, dict]]:
    text = Path(path).read_text(encoding="utf-8")
    # Split on heading boundaries for better semantic chunking
    sections = []
    current_section = []
    current_heading = ""

    for line in text.split("\n"):
        if line.startswith("#"):
            if current_section:
                sections.append((
                    "\n".join(current_section),
                    {"source_file": str(path), "heading": current_heading},
                ))
            current_heading = line.strip("# ").strip()
            current_section = [line]
        else:
            current_section.append(line)

    if current_section:
        sections.append((
            "\n".join(current_section),
            {"source_file": str(path), "heading": current_heading},
        ))

    return sections if sections else [(text, {"source_file": str(path)})]


def load_file(path: str) -> list[tuple[str, dict]]:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext in (".md", ".markdown"):
        return load_markdown(path)
    elif ext == ".txt":
        return load_text(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
