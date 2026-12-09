"""Normalize common LLM dataset schemas and extract text from training documents."""
from __future__ import annotations
import csv
import gzip
import json
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterator, TextIO

DOCUMENT_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".html", ".htm", ".xml", ".rtf",
    ".pdf", ".docx", ".pptx", ".odt", ".epub",
})
_GZIP = (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt", ".md",
         ".markdown", ".rst", ".html", ".htm", ".xml", ".rtf")
SUPPORTED_UPLOAD_SUFFIXES = frozenset(
    {".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".parquet", ".arrow",
     ".feather", ".zip"} | set(DOCUMENT_EXTENSIONS) |
    {suffix + ".gz" for suffix in _GZIP}
)
MAX_DOCUMENT_BYTES = 512 * 1024 * 1024


def dataset_suffix(filename: str) -> str:
    name = Path(filename or "").name.lower()
    return next((suffix for suffix in sorted(SUPPORTED_UPLOAD_SUFFIXES, key=len, reverse=True)
                 if name.endswith(suffix)), Path(name).suffix.lower())


def open_dataset_text(path: Path, compressed: bool = False) -> TextIO:
    if compressed:
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _role(value: Any) -> str:
    raw = str(value or "").strip().lower()
    return {"human": "user", "user": "user", "prompter": "user",
            "gpt": "assistant", "bot": "assistant", "model": "assistant",
            "assistant": "assistant", "system": "system", "developer": "developer",
            "function": "tool", "observation": "tool", "tool": "tool"}.get(raw, raw)


def _json_cell(value: Any, field: str) -> Any:
    if not isinstance(value, str):
        return value
    source = value.strip()
    if not source or source[0] not in "[{":
        return value
    try:
        return json.loads(source)
    except json.JSONDecodeError as exc:
        raise ValueError(f"The {field} column must contain valid JSON.") from exc


def normalize_training_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert ShareGPT, OpenAI, Alpaca/Dolly, and Q+A conventions to MLX chat/completion."""
    if not isinstance(row, dict):
        raise ValueError("Dataset rows must be JSON objects.")
    source = dict(row)
    if "messages" in source:
        messages = _json_cell(source["messages"], "messages")
        if isinstance(messages, list):
            clean = []
            for turn in messages:
                if not isinstance(turn, dict):
                    clean.append(turn)
                    continue
                item = dict(turn)
                item["role"] = _role(item.get("role") or item.get("from") or item.get("speaker"))
                if "content" not in item and "text" in item:
                    item["content"] = item["text"]
                for key in ("from", "speaker", "text"):
                    item.pop(key, None)
                clean.append(item)
            source["messages"] = clean
        return source

    turns = source.get("conversations", source.get("conversation"))
    if turns is not None:
        turns = _json_cell(turns, "conversations")
        if not isinstance(turns, list) or not turns:
            raise ValueError("ShareGPT conversations must be a non-empty JSON array.")
        messages = []
        for i, turn in enumerate(turns, 1):
            if not isinstance(turn, dict):
                raise ValueError(f"Conversation turn {i} must be an object.")
            role = _role(turn.get("role") or turn.get("from") or turn.get("speaker"))
            content = turn.get("content", turn.get("value", turn.get("text")))
            item = {k: v for k, v in turn.items()
                    if k not in {"role", "from", "speaker", "content", "value", "text"}}
            item["role"] = role
            if content is not None:
                item["content"] = content
            messages.append(item)
        source["messages"] = messages
        source.pop("conversations", None)
        source.pop("conversation", None)
        return source

    if "chosen" in source and "rejected" in source:
        raise ValueError("This is a chosen/rejected preference dataset. Forge supports SFT and CPT, not DPO/preference optimization.")

    values = {str(k).strip().lower(): v for k, v in source.items()}
    def first(*keys: str) -> Any:
        return next((values[k] for k in keys if k in values and values[k] is not None), None)

    instruction = first("instruction")
    answer = first("completion", "output", "response", "answer")
    if instruction is not None and answer is not None:
        prompt = _text(instruction).strip()
        context = first("input", "context")
        if context is not None and _text(context).strip():
            prompt += "\n\nInput:\n" + _text(context).strip()
        system = first("system")
        if system is not None and _text(system).strip():
            prompt = "System:\n" + _text(system).strip() + "\n\n" + prompt
        return {"prompt": prompt, "completion": _text(answer)}

    prompt = first("prompt", "question", "input")
    answer = first("completion", "response", "answer", "output")
    if prompt is not None and answer is not None:
        system = first("system")
        prompt = _text(prompt).strip()
        if system is not None and _text(system).strip():
            prompt = "System:\n" + _text(system).strip() + "\n\n" + prompt
        return {"prompt": prompt, "completion": _text(answer)}
    return source


def csv_dicts(path: Path, delimiter: str = ",", compressed: bool = False) -> Iterator[dict[str, Any]]:
    with open_dataset_text(path, compressed) as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError("CSV/TSV needs a header row.")
        for row in reader:
            clean = {str(k).strip(): (v if v is not None else "")
                     for k, v in row.items() if k is not None}
            yield normalize_training_row(clean)


def json_rows(payload: Any) -> Iterator[dict[str, Any]]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = next((payload[k] for k in ("data", "examples", "records", "rows", "train")
                     if isinstance(payload.get(k), list)), [payload])
    else:
        raise ValueError("JSON dataset must contain an object or an array of objects.")
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"JSON example {i} must be an object.")
        yield normalize_training_row(row)


def arrow_dicts(path: Path, extension: str) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ValueError("Arrow/Feather uploads need PyArrow. Install Forge's dataset dependencies.") from exc
    try:
        if extension == ".feather":
            import pyarrow.feather as feather
            batches = feather.read_table(path).to_batches(max_chunksize=1024)
        else:
            try:
                reader = pa.ipc.open_file(path)
                batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
            except (pa.ArrowInvalid, OSError):
                batches = iter(pa.ipc.open_stream(path))
        for batch in batches:
            yield from batch.to_pylist()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read this Arrow/Feather dataset: {exc}") from exc


class _HTMLText(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6",
             "section", "article", "tr", "td", "th", "pre", "blockquote", "hr"}
    HIDDEN = {"script", "style", "noscript", "svg", "template"}
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0
    def handle_starttag(self, tag, attrs):
        if tag in self.HIDDEN:
            self.hidden += 1
        elif not self.hidden and tag in self.BLOCK:
            self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag in self.HIDDEN and self.hidden:
            self.hidden -= 1
        elif not self.hidden and tag in self.BLOCK:
            self.parts.append("\n")
    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _clean(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def _html(value: str) -> str:
    parser = _HTMLText()
    parser.feed(value)
    parser.close()
    return _clean("".join(parser.parts))


def _xml(raw: bytes, block_tags: set[str] | None = None) -> str:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("The document contains malformed XML.") from exc
    if block_tags:
        blocks = []
        for node in root.iter():
            tag = node.tag.rsplit("}", 1)[-1].lower() if isinstance(node.tag, str) else ""
            if tag in block_tags:
                text = "".join(node.itertext()).strip()
                if text:
                    blocks.append(text)
        if blocks:
            return _clean("\n\n".join(blocks))
    return _clean(" ".join(root.itertext()))


def _member(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > MAX_DOCUMENT_BYTES:
        raise ValueError("A document part exceeds Forge's 512 MiB extraction limit.")
    return archive.read(name)


def _docx(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        return _xml(_member(archive, "word/document.xml"), {"p"})


def _pptx(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
        names.sort(key=lambda n: int(re.search(r"slide(\d+)", n).group(1)))
        total, parts = 0, []
        for number, name in enumerate(names, 1):
            total += archive.getinfo(name).file_size
            if total > MAX_DOCUMENT_BYTES:
                raise ValueError("The presentation exceeds Forge's 512 MiB extraction limit.")
            text = _xml(_member(archive, name), {"sp"})
            if text:
                parts.append(f"Slide {number}\n{text}")
        return _clean("\n\n".join(parts))


def _odt(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        return _xml(_member(archive, "content.xml"), {"p", "h"})


def _epub(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        ordered = []
        if "META-INF/container.xml" in names:
            root = ET.fromstring(_member(archive, "META-INF/container.xml"))
            rootfile = next((n for n in root.iter() if n.tag.rsplit("}", 1)[-1] == "rootfile"), None)
            if rootfile is not None:
                opf = rootfile.attrib.get("full-path", "")
                package = ET.fromstring(_member(archive, opf))
                manifest = {n.attrib.get("id"): n.attrib.get("href", "")
                            for n in package.iter() if n.tag.rsplit("}", 1)[-1] == "item"}
                base = posixpath.dirname(opf)
                for node in package.iter():
                    if node.tag.rsplit("}", 1)[-1] == "itemref":
                        href = manifest.get(node.attrib.get("idref"), "")
                        candidate = posixpath.normpath(posixpath.join(base, href))
                        if href and not candidate.startswith("/") and ".." not in candidate.split("/") and candidate in names:
                            ordered.append(candidate)
        if not ordered:
            ordered = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
        total, parts = 0, []
        for name in ordered:
            total += archive.getinfo(name).file_size
            if total > MAX_DOCUMENT_BYTES:
                raise ValueError("The EPUB exceeds Forge's 512 MiB extraction limit.")
            parts.append(_html(_member(archive, name).decode("utf-8", errors="replace")))
        return _clean("\n\n".join(parts))


def _rtf(path: Path, compressed: bool) -> str:
    with open_dataset_text(path, compressed) as handle:
        text = handle.read()
    text = re.sub(r"\\'[0-9a-fA-F]{2}", " ", text)
    text = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) % 65536), text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", text)
    text = re.sub(r"\\[{}\\\\]", " ", text)
    return _clean(text.replace("{", " ").replace("}", " "))


def document_text(path: Path, extension: str, compressed: bool = False) -> str:
    """Extract selectable source-document text for raw-text CPT training."""
    if extension in {".txt", ".md", ".markdown", ".rst"}:
        with open_dataset_text(path, compressed) as handle:
            text = handle.read()
    elif extension in {".html", ".htm"}:
        with open_dataset_text(path, compressed) as handle:
            text = _html(handle.read())
    elif extension == ".xml":
        with open_dataset_text(path, compressed) as handle:
            text = _xml(handle.read().encode("utf-8"))
    elif extension == ".rtf":
        text = _rtf(path, compressed)
    elif extension == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF imports need pypdf. Install Forge's updated Python requirements.") from exc
        try:
            reader = PdfReader(str(path), strict=False)
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError("This PDF is password-protected. Remove its password before importing.")
            pages = [f"Page {i}\n{page.extract_text()}"
                     for i, page in enumerate(reader.pages, 1) if (page.extract_text() or "").strip()]
            text = _clean("\n\n".join(pages))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not extract text from this PDF: {exc}") from exc
        if not text:
            raise ValueError("This PDF has no selectable text. Scanned/image-only PDFs need OCR before import.")
    elif extension == ".docx":
        text = _docx(path)
    elif extension == ".pptx":
        text = _pptx(path)
    elif extension == ".odt":
        text = _odt(path)
    elif extension == ".epub":
        text = _epub(path)
    else:
        raise ValueError("Unsupported document type: " + extension)
    text = _clean(text)
    if not text:
        raise ValueError("The document contains no extractable text.")
    return text
