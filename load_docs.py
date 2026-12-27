import re
import pymupdf as fitz
from pathlib import Path

CATEGORY = {
    "sample_1": "fixed_deposits", "sample_2": "payments_upi",
    "sample_3": "credit_cards",   "sample_4": "savings_banking",
    "sample_5": "personal_loans", "sample_6": "kyc_security",
}


def fix_symbols(text):
    text = text.replace("\u25a0", "\u20b9")
    text = text.replace("\ufffd", "\u2022")
    text = re.sub(r"(?<![A-Za-z])I(?=\s?\d)", "\u20b9", text)
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: (m.group(1)
            .replace(r"\%", "%")
            .replace(r"\blacksquare ", "\u20b9")
            .replace(r"\mathrm{GST}", "GST")
            .replace(r"\ ", " ")),
        text,
        flags=re.DOTALL,
    )
    return text


def load_pdfs(folder=None):
    records = []
    data_dir = Path(folder) if folder is not None else Path(__file__).resolve().parent / "data"
    for pdf_path in sorted(data_dir.glob("sample_*.pdf")):
        with fitz.open(pdf_path) as doc:
            for page_no, page in enumerate(doc, start=1):
                text = fix_symbols(page.get_text("text"))
                records.append({
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_no,
                    "category": CATEGORY[pdf_path.stem],
                })
    return records


if __name__ == "__main__":
    recs = load_pdfs()
    print(f"{len(recs)} pages loaded across 6 PDFs\n")

    print("--- sample_5.pdf, page with bounce charge ---")
    for r in recs:
        if r["source"] == "sample_5.pdf" and "bounce" in r["text"].lower():
            print(r["text"][:500])
            break

    print("\n--- sample_5.pdf, foreclosure section ---")
    for r in recs:
        if r["source"] == "sample_5.pdf" and "Foreclosure Charges" in r["text"]:
            print(r["text"][:500])
            break
