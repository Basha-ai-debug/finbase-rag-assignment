import hashlib
import json
import re
from collections import defaultdict, Counter
from pathlib import Path
from load_docs import load_pdfs

SECTION_RE = re.compile(r"(?m)(?=^Section\s+\d+\s*:)")
HEADING_RE = re.compile(r"^(Section\s+\d+\s*:[^\n]*)")
MAX_CHUNK_CHARS = 1800
CHUNK_OVERLAP_CHARS = 200


def content_hash(text):
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def split_text(text, max_chars=MAX_CHUNK_CHARS, overlap=CHUNK_OVERLAP_CHARS):
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + int(max_chars * 0.6), end)
            if boundary == -1:
                boundary = text.rfind(" ", start + int(max_chars * 0.6), end)
            if boundary != -1:
                end = boundary

        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)

    return [chunk for chunk in chunks if chunk]


def chunk_document(doc_pages):
    chunks = []
    current_section = None
    for p in doc_pages:
        parts = SECTION_RE.split(p["text"])
        for part in parts:
            part = part.strip()
            if not part:
                continue
            m = HEADING_RE.match(part)
            if m:
                current_section = m.group(1).strip()[:120]
            for text in split_text(part):
                chunks.append({
                    "text": text,
                    "source": p["source"],
                    "category": p["category"],
                    "page": p["page"],
                    "section": current_section or "(no heading)",
                })
    return chunks


def chunk_all():
    pages = load_pdfs()
    by_doc = defaultdict(list)
    for p in pages:
        by_doc[p["source"]].append(p)

    all_chunks = []
    seen = {}
    for source, doc_pages in sorted(by_doc.items()):
        for c in chunk_document(doc_pages):
            h = content_hash(c["text"])
            if h in seen:
                seen[h]["duplicates"].append(f"{c['source']} p{c['page']}")
                continue
            c["id"] = f"{c['source']}_p{c['page']}_{h[:8]}"
            c["duplicates"] = []
            all_chunks.append(c)
            seen[h] = c
    return all_chunks


if __name__ == "__main__":
    chunks = chunk_all()
    dups = sum(len(c["duplicates"]) for c in chunks)
    print(f"Unique chunks: {len(chunks)}")
    print(f"Duplicates suppressed: {dups}")

    per_doc = Counter(c["source"] for c in chunks)
    print("\nChunks per document:")
    for s, n in sorted(per_doc.items()):
        print(f"  {s}: {n}")

    print("\n--- Sample: foreclosure chunk from sample_5 ---")
    for c in chunks:
        if "6.2" in c["text"] and "Foreclosure" in c["text"]:
            print("  id:", c["id"])
            print("  section:", c["section"])
            print("  page:", c["page"])
            print("  text[:200]:", c["text"][:200])
            break

    with open(Path(__file__).resolve().parent / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(chunks)} chunks to chunks.json")
