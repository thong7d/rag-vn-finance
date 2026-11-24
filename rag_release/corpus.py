"""Deterministic historical corpus validation, quarantine and version-checked deltas."""
import hashlib
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import Field, StringConstraints, ValidationError, field_validator, model_validator

from rag_release.manifest import FrozenModel, canonical_bytes

SOURCE_TIMEZONE = timezone(timedelta(hours=7))
DocumentId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_:-]{0,127}$")]


class RecordError(ValueError):
    pass


def _timestamp(value) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
        return (parsed.replace(tzinfo=SOURCE_TIMEZONE) if parsed.tzinfo is None
                else parsed.astimezone(SOURCE_TIMEZONE))
    except (TypeError, ValueError, AttributeError):
        raise RecordError("INVALID_TIME") from None


class Document(FrozenModel):
    doc_id: DocumentId
    title: str = Field(min_length=1, max_length=2000)
    url: str = Field(min_length=1, max_length=4000)
    time: str
    year: int = Field(ge=2015, le=2024)
    content: str = Field(min_length=100, max_length=2_000_000)
    source: str = Field(min_length=1, max_length=128)
    category: str = Field(max_length=128)
    tickers: tuple[Annotated[str, StringConstraints(min_length=1, max_length=20)], ...] = Field(max_length=50)

    @field_validator("title", "content", "source", "category", mode="before")
    @classmethod
    def normalize_text(cls, value):
        if not isinstance(value, str):
            raise ValueError("Expected text")
        value = unicodedata.normalize("NFC", value.strip())
        value.encode("utf-8")
        return value

    @field_validator("url")
    @classmethod
    def safe_url(cls, value):
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or any(ord(char) <= 32 for char in value)):
            raise ValueError("Invalid source URL")
        return value

    @model_validator(mode="after")
    def matching_year(self):
        if _timestamp(self.time).year != self.year:
            raise ValueError("Publication time and year differ")
        return self


class RejectedRow(FrozenModel):
    row_number: int = Field(ge=1)
    doc_id: str | None
    reason: str


@dataclass(frozen=True)
class ValidatedCorpus:
    documents: tuple[Document, ...]
    quarantine: tuple[RejectedRow, ...]
    fingerprint: str


def document_from_record(row: dict) -> Document:
    if not isinstance(row, dict):
        raise RecordError("INVALID_SCHEMA")
    published = _timestamp(row.get("time"))
    year = row.get("year")
    if year is None:
        year = published.year
    elif isinstance(year, str) and year.isdecimal():
        year = int(year)
    if not isinstance(year, int) or isinstance(year, bool):
        raise RecordError("INVALID_SCHEMA")
    if not 2015 <= year <= 2024:
        raise RecordError("OUTSIDE_CORPUS_WINDOW")
    if year != published.year:
        raise RecordError("YEAR_MISMATCH")
    url = row.get("url")
    if not isinstance(url, str):
        raise RecordError("INVALID_SCHEMA")
    doc_id = row.get("doc_id") or hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    tickers = row.get("tickers") or ()
    if isinstance(tickers, str):
        import json
        tickers = json.loads(tickers) if tickers.lstrip().startswith("[") else tickers.split(",")
    if not isinstance(tickers, (tuple, list)) or not all(isinstance(ticker, str) for ticker in tickers):
        raise RecordError("INVALID_SCHEMA")
    return Document(
        doc_id=doc_id, title=row.get("title"), url=url, time=published.isoformat(), year=year,
        content=row.get("content"), source=row.get("source") or urlsplit(url).hostname or "unknown",
        category=row.get("category") or "", tickers=tuple(sorted({ticker.strip().upper() for ticker in tickers if ticker.strip()})),
    )


def corpus_fingerprint(documents) -> str:
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda item: item.doc_id):
        digest.update(canonical_bytes(document.model_dump(mode="json")) + b"\n")
    return digest.hexdigest()


def validate_records(rows) -> ValidatedCorpus:
    grouped, rejected = defaultdict(list), []
    for number, row in enumerate(rows, start=1):
        identifier = row.get("doc_id") if isinstance(row, dict) else None
        identifier = identifier if isinstance(identifier, str) and len(identifier) <= 128 else None
        try:
            if not isinstance(row, dict) or "__error__" in row:
                raise RecordError("INVALID_SCHEMA")
            document = document_from_record(row)
            grouped[document.doc_id].append((number, document))
        except RecordError as exc:
            rejected.append(RejectedRow(row_number=number, doc_id=identifier, reason=str(exc)))
        except (ValidationError, TypeError, ValueError, UnicodeError):
            rejected.append(RejectedRow(row_number=number, doc_id=identifier, reason="INVALID_SCHEMA"))
    accepted = []
    for identifier, versions in sorted(grouped.items()):
        hashes = {canonical_bytes(document.model_dump(mode="json")) for _, document in versions}
        if len(hashes) != 1:
            rejected.extend(RejectedRow(row_number=number, doc_id=identifier, reason="CONFLICTING_DOCUMENT_ID")
                            for number, _ in versions)
        else:
            accepted.append(versions[0][1])
            rejected.extend(RejectedRow(row_number=number, doc_id=identifier, reason="DUPLICATE_DOCUMENT_ID")
                            for number, _ in versions[1:])
    documents = tuple(accepted)
    return ValidatedCorpus(documents, tuple(sorted(rejected, key=lambda item: item.row_number)),
                           corpus_fingerprint(documents))


def apply_delta(documents, operations, *, expected_base_sha256: str) -> tuple[Document, ...]:
    documents = tuple(documents)
    if corpus_fingerprint(documents) != expected_base_sha256:
        raise ValueError("Delta batch targets a different base corpus")
    current = {document.doc_id: document for document in documents}
    if len(current) != len(documents):
        raise ValueError("Delta base contains duplicate document IDs")
    seen = set()
    for operation in operations:
        if not isinstance(operation, dict) or set(operation) - {"op", "doc_id", "document"}:
            raise ValueError("Invalid delta operation fields")
        kind, identifier = operation.get("op"), operation.get("doc_id")
        if not isinstance(identifier, str) or identifier in seen:
            raise ValueError("Delta operations need unique document IDs")
        seen.add(identifier)
        if kind not in {"add", "update", "delete"}:
            raise ValueError("Unsupported delta operation")
        if kind == "add" and identifier in current:
            raise ValueError("Added document already exists")
        if kind != "add" and identifier not in current:
            raise ValueError("Updated/deleted document does not exist")
        if kind == "delete":
            if operation.get("document") is not None:
                raise ValueError("Delete must not contain document content")
            del current[identifier]
        else:
            document = document_from_record(operation.get("document") or {})
            if document.doc_id != identifier:
                raise ValueError("Delta document ID does not match the operation")
            current[identifier] = document
    return tuple(current[key] for key in sorted(current))
