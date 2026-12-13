import json
from pathlib import Path
from incident_intelligence.models import Document
from pydantic import TypeAdapter, ValidationError

DocumentListAdapter = TypeAdapter(list[Document])

def load_documents(path: str | Path) -> list[Document]:
    file_path = Path(path)
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Failed to read documents file at '{file_path}'") from exc
    
    try:
        raw_data = json.loads(raw_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid JSON in '{file_path}'") from exc

    try:
        return DocumentListAdapter.validate_python(raw_data)
    except ValidationError as exc:
        raise ValueError(f"Document schema validation failed for '{file_path}': {exc}") from exc
