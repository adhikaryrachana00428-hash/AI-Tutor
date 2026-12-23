"""PDF -> clean two-column text -> overlapping sentence chunks."""
import re
import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)
HEAD = re.compile(r"^\d{1,2}\.\d(\.\d)?\s+[A-Za-z].{2,80}$")

def extract_pages(path):
    try:
        doc = pymupdf.open(path)
        pages = []
        for number, page in enumerate(doc, 1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            blocks.sort(key=lambda b: (b[0] >= mid - 20, b[1], b[0]))
            lines = []
            for line in "\n".join(b[4] for b in blocks).splitlines():
                line = line.strip()
                if line and not NOISE.match(line) and (not lines or line != lines[-1]):
                    lines.append(line)
            pages.append((number, lines))
    except Exception as e:
        raise ValueError(f"Could not read PDF: {e}")
    if sum(len(l) for _, ls in pages for l in ls) < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")
    return pages

def chunk_pages(pages, size=140, overlap=30):
    chunks, buf, section = [], [], "Introduction"  # buf: (sentence, page)
    fresh = False

    def flush(keep):
        nonlocal buf, fresh
        if fresh:
            chunks.append({"id": f"c{len(chunks):03d}", "section": section,
                           "text": " ".join(s for s, _ in buf),
                           "pages": sorted({p for _, p in buf})})
        tail, n = [], 0
        for s, p in reversed(buf if keep else []):
            n += len(s.split())
            if n > overlap:
                break
            tail.insert(0, (s, p))
        buf, fresh = tail, False

    def add(text, page):
        nonlocal fresh
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text):
            words = sentence.split()
            for i in range(0, len(words), size):
                buf.append((" ".join(words[i:i + size]), page))
                fresh = True
                if sum(len(s.split()) for s, _ in buf) >= size:
                    flush(True)

    for page, lines in pages:
        para = []
        for line in lines:
            if HEAD.match(line):
                add(" ".join(para), page)
                flush(False)
                para, section = [], line
            else:
                para.append(line)
        add(" ".join(para), page)
    flush(False)
    return chunks
