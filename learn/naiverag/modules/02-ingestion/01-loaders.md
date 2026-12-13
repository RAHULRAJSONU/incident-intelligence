# Document Loaders

## Overview

Loaders transform raw bytes into structured `Section` lists, preserving document structure (pages, headings, tables) for downstream chunking and citation tracking.

## Registration Pattern

New formats are registered using the `@register` decorator:

```python
@register(".txt", ".text")
def load_text(data: bytes, filename: str) -> tuple[str | None, list[Section]]:
    return title, sections
```

## Supported Formats

### Plain Text (.txt, .text, .log, .rst)

Simplest loader - returns the entire file as a single section.

```python
@register(".txt", ".text", ".log", ".rst")
def load_text(data: bytes, filename: str):
    return None, [Section(text=_decode(data))]
```

**Characteristics**:
- No structure awareness
- Single section per file
- Decodes with UTF-8 (with fallback)

### Markdown (.md, .markdown)

Parses heading hierarchy and preserves document structure.

```python
@register(".md", ".markdown")
def load_markdown(data: bytes, filename: str):
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading)
    
    for line in text.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            flush_buffer()
            level, heading = len(m.group(1)), m.group(2).strip()
            stack.append((level, heading))
            continue
        buf.append(line)
```

**Characteristics**:
- Preserves heading hierarchy via `heading_path`
- Code blocks are excluded from structure
- First `# heading` becomes the title

### HTML (.html, .htm)

Strips boilerplate elements (scripts, styles, navigation) and extracts content.

```python
@register(".html", ".htm")
def load_html(data: bytes, filename: str):
    soup = BeautifulSoup(_decode(data), "html.parser")
    
    # Remove boilerplate
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "form"]):
        tag.decompose()
    
    # Extract tables as separate sections
    for table in soup.find_all("table"):
        rows = [" | ".join(c.get_text() for c in tr.find_all(["td", "th"])) 
                for tr in el.find_all("tr")]
        sections.append(Section(text="\n".join(rows), kind="table"))
```

**Characteristics**:
- Boilerplate removal
- Table extraction as separate sections
- Preserves heading hierarchy

### PDF (.pdf)

Uses `pypdf` to extract text page by page.

```python
@register(".pdf")
def load_pdf(data: bytes, filename: str):
    reader = PdfReader(io.BytesIO(data))
    
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            sections.append(Section(text=text, page=i))
```

**Characteristics**:
- Page-aware extraction
- Supports encrypted PDFs (empty password)
- **Extension point**: Plug OCR for scanned PDFs

### DOCX (.docx)

Uses python-docx to extract paragraphs and tables.

```python
@register(".docx")
def load_docx(data: bytes, filename: str):
    d = docx.Document(io.BytesIO(data))
    
    for p in d.paragraphs:
        style = p.style.name.lower() if p.style else ""
        if style.startswith("heading"):
            flush_buffer()
            level = int(style.split()[-1])
            path[:] = path[: level - 1] + [p.text.strip()]
        elif p.text.strip():
            buf.append(p.text)
    
    # Tables
    for table in d.tables:
        rows = [" | ".join(c.text.strip() for c in row.cells) 
                for row in table.rows]
        sections.append(Section(text="\n".join(rows), kind="table"))
```

**Characteristics**:
- Heading level preservation
- Table extraction
- Paragraph-level structure

### CSV/TSV (.csv, .tsv)

Converts rows to key-value pairs.

```python
@register(".csv", ".tsv")
def load_csv(data: bytes, filename: str, rows_per_section: int = 50):
    header, body = rows[0], rows[1:]
    for i in range(0, len(body), rows_per_section):
        lines = ["; ".join(f"{h}: {v}" for h, v in zip(header, r))
                 for r in body[i : i + rows_per_section]]
        sections.append(Section(text="\n".join(lines), kind="table"))
```

**Characteristics**:
- Row-based chunking (50 rows per section by default)
- Key-value format for LLM consumption

### JSON/JSONL (.json, .jsonl)

Serializes JSON objects as text sections.

```python
@register(".json", ".jsonl")
def load_json(data: bytes, filename: str):
    if filename.lower().endswith(".jsonl"):
        items = [json.loads(l) for l in text.splitlines() if l.strip()]
    else:
        obj = json.loads(text)
        items = obj if isinstance(obj, list) else [obj]
    
    return None, [Section(text=json.dumps(it)) for it in items]
```

**Characteristics**:
- Pretty-printed JSON output
- Each object becomes a separate section

## Section Model

```python
class Section(BaseModel):
    text: str                    # Extracted text content
    page: int | None = None      # Page number (for PDF, DOCX)
    heading_path: list[str]      # Heading hierarchy (for MD, HTML, DOCX)
    kind: str = "text"           # text | table | code
```

**Purpose**:
- **text**: Regular paragraph content
- **table**: Tabular data (kept whole during chunking)
- **code**: Code blocks (preserved structure)

## Key Design Decisions

### 1. Preserve Structure

Loaders maintain:
- Page numbers for PDFs
- Heading hierarchy for nested documents
- Table boundaries for special handling

### 2. Consistent Output Format

All loaders return `(title, [Section])` tuple.

### 3. Graceful Degradation

- Missing metadata defaults to filename
- Empty pages skipped
- Encoding fallbacks (UTF-16 → Latin-1 → UTF-8 with replacement)

### 4. Table Handling

Tables are extracted as separate sections with `kind="table"` to:
- Keep data integrity during chunking
- Avoid splitting tables across chunks
- Enable specialized chunking (no overlap)

## Usage Examples

### Loading a File

```python
from rag.ingestion.loaders import load_bytes

with open("policy.pdf", "rb") as f:
    title, mime_type, sections = load_bytes(f.read(), "policy.pdf")

print(f"Title: {title}")
print(f"MIME: {mime_type}")
print(f"Sections: {len(sections)}")

for sec in sections[:3]:
    print(f"  Page {sec.page}: {sec.heading_path} ({sec.kind})")
```

### Adding a Custom Loader

```python
from rag.ingestion.loaders import register, Section

@register(".xml")
def load_xml(data: bytes, filename: str):
    import xml.etree.ElementTree as ET
    
    root = ET.fromstring(data.decode())
    sections = []
    for element in root.iter("section"):
        sections.append(Section(text=element.text or ""))
    
    return root.tag, sections
```

## Extension Points

### OCR for Scanned PDFs

Marked in `load_pdf`:
```python
# Scanned PDF: plug OCR (e.g. Tesseract / Textract) in here.
log.warning("PDF has no extractable text (scanned?): %s", filename)
```

### Custom Document Connectors

Implement `iter_directory` to yield `SourceItem` from:
- SharePoint
- Confluence
- S3
- Google Drive

## Testing Strategy

Loaders are tested with:
- Sample files in each format
- Edge cases (empty files, corrupted data)
- Structure preservation verification
- Encoding handling

## Performance Considerations

- Batch loading with thread pool
- Streaming for large files
- Memory-efficient decoding
- Lazy page iteration for PDFs
