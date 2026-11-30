import json
import re
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

FILINGS_DIR = Path("data/filings")
CHUNKS_DIR = Path("data/chunks")

# ~1,000 tokens at ~4 characters per token, with ~150 tokens of overlap.
CHUNK_CHARS = 4000
OVERLAP_CHARS = 600

# Minimum share of the filing text that Item-based sections must cover to be trusted.
MIN_SECTION_COVERAGE = 0.6

BLOCK_TAGS =["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br"]
# A real heading is "Item 1A. Risk Factors": a separator and a title are required, so running
# page headers such as "Item 2, 3, 4" or a bare "Item 1" (Microsoft) are not mistaken for one.
ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[abc]?)\s*[.:|\-–—]\s*(?:\|\s*)?([A-Za-z\[].*)$", re.IGNORECASE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")


def html_to_text(html):
    """Convert an iXBRL filing to text with paragraph breaks and tables kept as rows."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()

    # Tables become one block: one line per row, cells joined by " | ".
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in {"$", ")", "%"}]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with(NavigableString("\n\n" + "\n".join(rows) + "\n\n"))

    for tag in soup.find_all(BLOCK_TAGS):
        if tag.name == "br":
            tag.replace_with(NavigableString("\n"))
        else:
            tag.append(NavigableString("\n\n"))

    text = soup.get_text("").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sections(text):
    """Split a 10-K into {item label: text}. The table of contents repeats each Item
    heading, so for duplicates the longest span (the real section) wins."""
    lines = text.split("\n")
    heads = []
    for i, line in enumerate(lines):
        m = ITEM_RE.match(line)
        if m and len(line) < 200:
            heads.append((i, m.group(1).upper(), m.group(2).strip()))

    sections = {}
    for n, (start, item, title) in enumerate(heads):
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        label = f"Item {item}" + (f" {title}" if title else "")
        key = f"Item {item}"
        if key not in sections or len(body) > len(sections[key][1]):
            sections[key] = (label, body)
    found = [v for v in sections.values() if v[1]]

    # Some filers (e.g. Microsoft) use their own headings and only list the Items in a
    # cross-reference index; if Item detection misses most of the text, keep it all.
    if sum(len(body) for _, body in found) < MIN_SECTION_COVERAGE * len(text):
        return [("Full filing", text)]
    return found


def split_oversized(unit):
    """Break a unit longer than CHUNK_CHARS at line (table row) then sentence boundaries."""
    pieces = unit.split("\n") if "\n" in unit else SENTENCE_RE.split(unit)
    out = []
    for piece in pieces:
        if len(piece) > CHUNK_CHARS:
            out.extend(SENTENCE_RE.split(piece) if "\n" in unit else [
                piece[i : i + CHUNK_CHARS] for i in range(0, len(piece), CHUNK_CHARS)
            ])
        else:
            out.append(piece)
    return out


def chunk_section(body):
    """Pack paragraphs into ~CHUNK_CHARS chunks; tables stay intact when they fit.
    Each chunk starts with the tail of the previous one (overlap)."""
    units = []
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if not para:
            continue
        units.extend(split_oversized(para) if len(para) > CHUNK_CHARS else [para])

    chunks, current = [], ""
    for unit in units:
        sep = "\n\n" if current else ""
        if current and len(current) + len(sep) + len(unit) > CHUNK_CHARS:
            chunks.append(current)
            tail = current[-OVERLAP_CHARS:]
            cut = SENTENCE_RE.search(tail)
            tail = tail[cut.end() :] if cut else tail
            current = tail.strip()
            sep = "\n\n" if current else ""
        current = f"{current}{sep}{unit}"
    if current.strip():
        chunks.append(current)
    return chunks


def process(path, manifest):
    ticker, slug, date = path.stem.split("_")
    # The file name says "10-K-A" (a slash cannot be in a file name); the filing's form is "10-K/A".
    form = manifest[path.name].get("form", slug)
    fiscal_year = manifest[path.name]["fiscal_year"]
    sections = split_sections(html_to_text(path.read_text(encoding="utf-8", errors="ignore")))

    records, position = [], 0
    for label, body in sections:
        for text in chunk_section(body):
            header = f"{ticker} {form} FY{fiscal_year} ({date}) > {label}"
            records.append({
                "id": f"{ticker}-{slug}-{date}-{position:04d}",
                "ticker": ticker,
                "form": form,
                "fiscal_year": fiscal_year,
                "filing_date": date,
                "section": label,
                "position": position,
                "text": f"{header}\n\n{text}",
            })
            position += 1
    return records


if __name__ == "__main__":
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((FILINGS_DIR / "manifest.json").read_text())
    for path in sorted(FILINGS_DIR.glob("*.htm")):
        records = process(path, manifest)
        out = CHUNKS_DIR / f"{path.stem}.jsonl"
        out.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        sizes = [len(r["text"]) for r in records]
        n_sections = len({r["section"] for r in records})
        print(
            f"{path.stem}: {len(records)} chunks, {n_sections} sections, "
            f"avg {sum(sizes) // max(len(sizes), 1)} chars, max {max(sizes, default=0)}"
        )
