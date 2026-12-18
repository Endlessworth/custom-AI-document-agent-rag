#!/usr/bin/env python3
"""Standalone section chunker for Agensi RAG ingestion."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
_SEPARATORS = [
    ("\n\n", 2),
    ("\n", 1),
    (". ", 1),
    ("? ", 1),
    ("! ", 1),
    ("; ", 1),
    (", ", 1),
    (" ", 0),
]
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
RESERVED_WINDOWS_NAMES = (
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


class CliError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class OperationalError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def validate_chunk_params(chunk_size, chunk_overlap):
    if not isinstance(chunk_size, int):
        raise TypeError(f"chunk_size must be an integer, got {type(chunk_size).__name__}")
    if not isinstance(chunk_overlap, int):
        raise TypeError(f"chunk_overlap must be an integer, got {type(chunk_overlap).__name__}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer greater than 0, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(
            f"chunk_overlap must be a non-negative integer (>= 0), got {chunk_overlap}"
        )
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
        )


def split_text(text, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    validate_chunk_params(chunk_size, chunk_overlap)
    if not text:
        return []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks = []
    start = 0
    text_len = len(normalized)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end == text_len:
            remaining = normalized[start:end].strip()
            if remaining:
                chunks.append(remaining)
            break
        min_advance = max(1, (chunk_size - chunk_overlap) // 4)
        min_split = min(start + chunk_overlap + min_advance, end - 1)
        split_pos = None
        if min_split < end:
            window = normalized[min_split:end]
            for sep, offset in _SEPARATORS:
                rpos = window.rfind(sep)
                if rpos != -1:
                    split_pos = min_split + rpos + offset
                    break
        if split_pos is None or split_pos <= start:
            split_pos = end
        chunk_candidate = normalized[start:split_pos].strip()
        if chunk_candidate:
            chunks.append(chunk_candidate)
        target_start = split_pos - chunk_overlap
        next_start = target_start
        max_snap = min(chunk_overlap // 2, 20) if chunk_overlap > 0 else 0
        if max_snap > 0 and target_start > start and target_start < split_pos:
            sp_back = normalized.rfind(" ", max(start + 1, target_start - max_snap), target_start)
            if sp_back != -1:
                next_start = sp_back + 1
            else:
                sp_fwd = normalized.find(
                    " ", target_start, min(target_start + max_snap, split_pos - 1)
                )
                if sp_fwd != -1:
                    next_start = sp_fwd + 1
        if chunk_overlap > 0 and split_pos > start + 1 and next_start >= split_pos:
            next_start = split_pos - 1
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks


def make_chunk_id(source, file_type, chunk_index, page=None, sheet_name=None,
                  row_index=None, slide_number=None):
    locators = []
    if page is not None:
        locators.append(f"p{page}")
    if sheet_name is not None:
        locators.append(f"sheet_{sheet_name}")
    if row_index is not None:
        locators.append(f"r{row_index}")
    if slide_number is not None:
        locators.append(f"s{slide_number}")
    locator_str = ":".join(locators) if locators else "sec"
    return f"{source}:{locator_str}:c{chunk_index}"


def chunk_section(section, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    raw_chunks = split_text(section["text"], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not raw_chunks:
        return []
    total_chunks = len(raw_chunks)
    result = []
    for idx, chunk_text in enumerate(raw_chunks):
        cid = make_chunk_id(
            source=section["source"],
            file_type=section["file_type"],
            chunk_index=idx,
            page=section.get("page"),
            sheet_name=section.get("sheet_name"),
            row_index=section.get("row_index"),
            slide_number=section.get("slide_number"),
        )
        chunk_meta = dict(section.get("metadata", {}))
        chunk_meta["chunk_size"] = len(chunk_text)
        result.append({
            "chunk_id": cid,
            "text": chunk_text,
            "source": section["source"],
            "file_type": section["file_type"],
            "chunk_index": idx,
            "total_chunks": total_chunks,
            "page": section.get("page"),
            "sheet_name": section.get("sheet_name"),
            "row_index": section.get("row_index"),
            "slide_number": section.get("slide_number"),
            "metadata": chunk_meta,
        })
    return result


def chunk_sections(sections, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    validate_chunk_params(chunk_size, chunk_overlap)
    all_chunks = []
    for section in sections:
        all_chunks.extend(
            chunk_section(section, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
    return all_chunks


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CliError("INVALID_ARGUMENTS", message)


def _build_parser():
    p = _Parser(
        prog="chunk_sections.py",
        description="Chunk extracted document sections for Agensi RAG ingestion.",
        add_help=False,
    )
    p.add_argument("-h", "--help", action="store_true", help="Emit help as JSON.")
    p.add_argument("--project-root", help="Required project root directory.")
    p.add_argument("--run-id", help="Required ingest run identifier.")
    p.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
        help="Maximum characters per chunk (default: 1000).",
    )
    p.add_argument(
        "--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
        help="Overlap characters between chunks (default: 150).",
    )
    return p


def _emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def _error_payload(code, message, project_root=None, run_id=None):
    return {
        "schema_version": "1.0", "operation": "chunk", "success": False, "partial": False,
        "error": {"code": code, "message": message},
        "project_root": project_root, "run_id": run_id,
    }


def _resolve_run_id(raw):
    if not isinstance(raw, str) or not RUN_ID_RE.fullmatch(raw):
        raise CliError("INVALID_RUN_ID", "run-id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$.")
    if raw.upper() in RESERVED_WINDOWS_NAMES:
        raise CliError("INVALID_RUN_ID", "run-id uses a reserved Windows device name.")
    return raw


def _resolve_paths(args):
    if args.project_root is None or not args.project_root.strip():
        raise CliError("INVALID_PROJECT_ROOT", "--project-root is required and cannot be empty.")
    try:
        root = Path(args.project_root).expanduser().resolve(strict=True)
    except OSError as exc:
        raise CliError("INVALID_PROJECT_ROOT", f"Project root not found: {args.project_root}") from exc
    if not root.is_dir():
        raise CliError("INVALID_PROJECT_ROOT", f"Project root is not a directory: {root}")

    run_id = _resolve_run_id(args.run_id)
    runtime_root = root / ".agensi_rag"
    ingest_base = runtime_root / "ingest"
    if not runtime_root.is_dir() or not ingest_base.is_dir():
        raise CliError("RUN_DIR_NOT_FOUND", f"Run directory not found for run-id: {run_id}")
    try:
        ingest_base_resolved = ingest_base.resolve(strict=True)
    except OSError as exc:
        raise CliError("INVALID_RUN_PATH", f"Unable to resolve ingest directory: {exc}") from exc
    if not ingest_base_resolved.is_relative_to(root):
        raise CliError("INVALID_RUN_PATH", "Ingest directory escapes the project root.")

    run_dir = ingest_base_resolved / run_id
    if not run_dir.is_dir():
        raise CliError("RUN_DIR_NOT_FOUND", f"Run directory not found for run-id: {run_id}")
    try:
        run_dir_resolved = run_dir.resolve(strict=True)
    except OSError as exc:
        raise CliError("INVALID_RUN_PATH", f"Unable to resolve run directory: {exc}") from exc
    if run_dir_resolved.parent != ingest_base_resolved or not run_dir_resolved.is_relative_to(root):
        raise CliError("INVALID_RUN_ID", "Resolved run directory escapes the ingest directory.")

    sections_path = run_dir_resolved / "sections.jsonl"
    if not sections_path.is_file():
        raise CliError("SECTIONS_FILE_NOT_FOUND", f"Sections file not found: {sections_path}")
    try:
        if not sections_path.resolve(strict=True).is_relative_to(run_dir_resolved):
            raise CliError("INVALID_RUN_PATH", "Sections file escapes the run directory.")
    except OSError as exc:
        raise CliError("INVALID_RUN_PATH", f"Unable to resolve sections file: {exc}") from exc

    chunks_path = run_dir_resolved / "chunks.jsonl"
    report_path = run_dir_resolved / "chunk_report.json"
    for out in (chunks_path, report_path):
        if os.path.lexists(str(out)):
            raise CliError("OUTPUT_ALREADY_EXISTS", f"Output already exists: {out}")
    return root, run_id, run_dir_resolved, sections_path, chunks_path, report_path


def _load_sections(path):
    sections = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise OperationalError(
                        "INVALID_SECTIONS_FILE", f"Invalid JSON on line {lineno}: {exc}"
                    ) from exc
                if not isinstance(rec, dict):
                    raise OperationalError(
                        "INVALID_SECTIONS_FILE", f"Line {lineno} is not a JSON object."
                    )
                for key in ("text", "source", "file_type"):
                    if not isinstance(rec.get(key), str):
                        raise OperationalError(
                            "INVALID_SECTIONS_FILE",
                            f"Line {lineno} is missing required string field '{key}'.",
                        )
                metadata = rec.get("metadata", {})
                if not isinstance(metadata, dict):
                    raise OperationalError(
                        "INVALID_SECTIONS_FILE", f"Line {lineno} metadata must be an object."
                    )
                sections.append({
                    "text": rec["text"],
                    "source": rec["source"],
                    "file_type": rec["file_type"],
                    "page": rec.get("page"),
                    "sheet_name": rec.get("sheet_name"),
                    "row_index": rec.get("row_index"),
                    "slide_number": rec.get("slide_number"),
                    "metadata": metadata,
                })
    except OperationalError:
        raise
    except OSError as exc:
        raise OperationalError("SECTIONS_READ_ERROR", f"Failed to read sections file: {exc}") from exc
    return sections


def _write_outputs(chunks_path, report_path, chunks, report):
    tmp_chunks = chunks_path.with_name(chunks_path.name + ".tmp")
    tmp_report = report_path.with_name(report_path.name + ".tmp")
    created = []
    try:
        with open(tmp_chunks, "w", encoding="utf-8", newline="\n") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False, separators=(",", ":")) + "\n")
        with open(tmp_report, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_chunks, chunks_path)
        created.append(chunks_path)
        os.replace(tmp_report, report_path)
        created.append(report_path)
    except Exception:
        for p in (tmp_chunks, tmp_report):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        for p in created:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in raw_argv or "--help" in raw_argv:
        _emit({
            "schema_version": "1.0", "operation": "chunk", "success": True,
            "partial": False, "help": parser.format_help(),
        })
        return 0

    root, run_id = None, None
    try:
        args = parser.parse_args(raw_argv)
        try:
            validate_chunk_params(args.chunk_size, args.chunk_overlap)
        except (TypeError, ValueError) as exc:
            raise CliError("INVALID_CHUNK_PARAMS", str(exc)) from exc
        root, run_id, run_dir, sections_path, chunks_path, report_path = _resolve_paths(args)
        sections = _load_sections(sections_path)
        chunks = chunk_sections(
            sections, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
        )
        success = bool(chunks)
        report = {
            "schema_version": "1.0", "operation": "chunk", "success": success, "partial": False,
            "run_id": run_id, "project_root": str(root), "run_dir": str(run_dir),
            "sections_file": str(sections_path),
            "chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap,
            "total_sections": len(sections), "total_chunks": len(chunks),
            "artifacts": {"chunks_file": str(chunks_path), "report_file": str(report_path)},
            "errors": [],
        }
        if not success:
            report["error"] = {
                "code": "NO_USABLE_CHUNKS",
                "message": "No usable chunks were generated from the input sections.",
            }
        try:
            _write_outputs(chunks_path, report_path, chunks, report)
        except Exception as exc:
            raise OperationalError("OUTPUT_WRITE_ERROR", f"Failed to write output files: {exc}") from exc
        _emit(report)
        return 0 if success else 1
    except CliError as exc:
        _emit(_error_payload(exc.code, str(exc), str(root) if root else None, run_id))
        return 2
    except OperationalError as exc:
        _emit(_error_payload(exc.code, str(exc), str(root) if root else None, run_id))
        return 1
    except Exception as exc:
        _emit(_error_payload(
            "UNEXPECTED_ERROR", f"Unexpected chunking failure: {exc}",
            str(root) if root else None, run_id,
        ))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
