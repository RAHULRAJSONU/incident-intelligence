from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime

class DocumentType(str, Enum):
    ADR = "adr"
    POSTMORTEM = "postmortem"
    PRD = "prd"
    RUNBOOK = "runbook"

class Severity(str, Enum):
    SEV_1 = "SEV-1"
    SEV_2 = "SEV-2"

class Status(str, Enum):
    ACCEPTED = "accepted"
    APPROVED = "approved"

class Document(BaseModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    document_type: DocumentType
    service: str
    created_at: datetime
    updated_at: datetime
    severity: Severity | None = None
    status: Status
    author: str
    tags: list[str] = Field(default_factory=list)
    access_groups: list[str] = Field(default_factory=list)
    summary: str
    content: str = Field(min_length=1)
    source_url: str | None = None
