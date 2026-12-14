"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    title = doc.meta.get("title")
    sections = []                      # רשימת (כותרת סעיף או None, שורות הסעיף)
    heading, body = None, []

    for line in doc.text.splitlines():
        if line.startswith("## "):     # כותרת סעיף חדשה: סוגרים את הקודם
            sections.append((heading, body))
            heading, body = line[3:].strip(), []
        elif line.startswith("# "):    # שורת הכותרת הראשית: לא נכנסת לקטע
            title = title or line[2:].strip()
        else:
            body.append(line)
    sections.append((heading, body))   # הסעיף האחרון

    title = title or doc.id
    chunks = []
    for heading, body in sections:
        text_body = "\n".join(body).strip()
        if heading is None and not text_body:
            continue                   # אין פתיח, לא יוצרים קטע ריק
        path = title if heading is None else f"{title} › {heading}"
        meta = dict(doc.meta)
        meta["section"] = heading or ""
        text = f"{path}\n\n{text_body}" if text_body else path
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, text, meta))
    return chunks