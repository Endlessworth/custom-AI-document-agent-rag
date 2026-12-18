#!/usr/bin/env python3
"""Standalone PDF/Excel/PowerPoint section extractor for Agensi RAG ingestion."""

import argparse
import contextlib
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pypdf
import pptx

SUPPORTED_EXTENSIONS = {
    ".pdf", ".xlsx", ".xlsm", ".xltx", ".xltm", ".pptx", ".pptm", ".potx",
}
LEGACY_EXTENSIONS = {".xls", ".ppt"}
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


class DocumentLoaderError(Exception):
    pass


class UnsupportedFormatError(DocumentLoaderError):
    pass


class EmptyDocumentError(DocumentLoaderError):
    pass


class ScannedDocumentError(DocumentLoaderError):
    pass


def _section(text, source, file_type, page=None, sheet_name=None,
             row_index=None, slide_number=None, metadata=None):
    return {
        "text": text, "source": source, "file_type": file_type, "page": page,
        "sheet_name": sheet_name, "row_index": row_index,
        "slide_number": slide_number,
        "metadata": metadata if metadata is not None else {},
    }


def load_pdf(path):
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.stat().st_size == 0:
        raise EmptyDocumentError(f"PDF file '{path.name}' is empty (0 bytes).")
    try:
        with open(str(path), "rb") as f:
            reader = pypdf.PdfReader(f)
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception as exc:
                    raise DocumentLoaderError(
                        f"PDF file '{path.name}' is password-protected and cannot be decrypted."
                    ) from exc
            total_pages = len(reader.pages)
            if total_pages == 0:
                raise EmptyDocumentError(f"PDF file '{path.name}' contains 0 pages.")
            sections, total_chars, page_errors = [], 0, []
            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    page_text = page.extract_text() or ""
                except Exception as exc:
                    page_errors.append((page_num, str(exc)))
                    continue
                cleaned = page_text.strip()
                if cleaned:
                    total_chars += len(cleaned)
                    sections.append(_section(
                        cleaned, path.name, "pdf", page=page_num,
                        metadata={"total_pages": total_pages},
                    ))
    except DocumentLoaderError:
        raise
    except Exception as exc:
        raise DocumentLoaderError(f"Failed to read PDF file '{path.name}': {exc}") from exc

    if len(page_errors) == total_pages:
        first_err = page_errors[0][1]
        raise DocumentLoaderError(
            f"Extraction failed on all {total_pages} page(s) of PDF '{path.name}'. "
            f"Page {page_errors[0][0]} error: {first_err}"
        )
    if total_chars == 0 and not page_errors:
        raise ScannedDocumentError(
            f"No extractable text found in '{path.name}'. The PDF appears to be scanned "
            "or image-based. Optical Character Recognition (OCR) is not yet enabled."
        )
    if total_chars == 0 and page_errors:
        failed_pages_str = ", ".join(f"page {p}: {err}" for p, err in page_errors)
        raise DocumentLoaderError(
            f"Failed to extract text from PDF '{path.name}'. Extraction errors occurred on "
            f"{len(page_errors)} page(s) ({failed_pages_str}) and remaining pages contained no text."
        )
    if page_errors:
        for section in sections:
            section["metadata"]["extraction_warnings"] = [
                f"Page {p} extraction error: {err}" for p, err in page_errors
            ]
    return sections


def load_excel(path):
    if not path.is_file():
        raise FileNotFoundError(f"Excel file not found: {path}")
    if path.stat().st_size == 0:
        raise EmptyDocumentError(f"Excel file '{path.name}' is empty (0 bytes).")
    try:
        with pd.ExcelFile(str(path), engine="openpyxl") as excel_file:
            sections, sheet_errors = [], []
            for sheet_name in excel_file.sheet_names:
                try:
                    df = pd.read_excel(excel_file, sheet_name=sheet_name, engine="openpyxl")
                except Exception as exc:
                    sheet_errors.append(f"Worksheet '{sheet_name}': {str(exc)}")
                    continue
                clean_df = df.dropna(how="all").dropna(axis=1, how="all")
                if clean_df.empty:
                    continue
                column_headers = [str(col).strip() for col in clean_df.columns]
                for row_idx, row in clean_df.iterrows():
                    field_statements = []
                    for col_name, value in row.items():
                        if pd.notna(value):
                            val_str = str(value).strip()
                            if val_str:
                                field_statements.append(f"{str(col_name).strip()}: {val_str}")
                    if field_statements:
                        excel_row_num = int(row_idx) + 2
                        row_text = (
                            f"Sheet: {sheet_name} | Row {excel_row_num} | "
                            + " | ".join(field_statements)
                        )
                        sections.append(_section(
                            row_text, path.name, "xlsx", sheet_name=sheet_name,
                            row_index=excel_row_num,
                            metadata={"sheet": sheet_name, "columns": column_headers},
                        ))
    except DocumentLoaderError:
        raise
    except Exception as exc:
        raise DocumentLoaderError(f"Failed to open Excel workbook '{path.name}': {exc}") from exc

    if sheet_errors:
        details = "; ".join(sheet_errors)
        raise DocumentLoaderError(
            f"Failed to read one or more worksheets in Excel workbook '{path.name}': {details}"
        )
    if not sections:
        raise EmptyDocumentError(
            f"No extractable data found in Excel spreadsheet '{path.name}'. All sheets appear empty."
        )
    return sections


def load_powerpoint(path):
    if not path.is_file():
        raise FileNotFoundError(f"PowerPoint file not found: {path}")
    if path.stat().st_size == 0:
        raise EmptyDocumentError(f"PowerPoint file '{path.name}' is empty (0 bytes).")
    try:
        prs = pptx.Presentation(str(path))
    except Exception as exc:
        raise DocumentLoaderError(
            f"Failed to open PowerPoint presentation '{path.name}': {exc}"
        ) from exc

    total_slides = len(prs.slides)
    if total_slides == 0:
        raise EmptyDocumentError(f"PowerPoint presentation '{path.name}' contains 0 slides.")

    sections = []
    for slide_num, slide in enumerate(prs.slides, start=1):
        slide_parts, slide_title = [], ""
        if slide.shapes.title and slide.shapes.title.text:
            cleaned_title = slide.shapes.title.text.strip()
            if cleaned_title:
                slide_title = cleaned_title
                slide_parts.append(f"Slide Title: {slide_title}")
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                frame_text = shape.text_frame.text.strip()
                if frame_text:
                    slide_parts.append(frame_text)
            elif shape.has_table:
                table_lines = []
                for row in shape.table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        table_lines.append(" | ".join(row_cells))
                if table_lines:
                    slide_parts.append("Table:\n" + "\n".join(table_lines))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()
            if notes_text:
                slide_parts.append(f"Speaker Notes: {notes_text}")
        combined = "\n\n".join(slide_parts).strip()
        if combined:
            sections.append(_section(
                combined, path.name, "pptx", slide_number=slide_num,
                metadata={
                    "total_slides": total_slides,
                    "slide_title": slide_title or f"Slide {slide_num}",
                },
            ))
    if not sections:
        raise EmptyDocumentError(
            f"No extractable text found in PowerPoint presentation '{path.name}'. "
            "The presentation contains no text frames or tables."
        )
    return sections


def load_document(path):
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in (".xlsx", ".xlsm", ".xltx", ".xltm"):
        return load_excel(path)
    if ext in (".pptx", ".pptm", ".potx"):
        return load_powerpoint(path)
    if ext in LEGACY_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Legacy Microsoft Office format '{ext}' is not supported for '{path.name}'. "
            "Please save the file as a modern XML-based format (.xlsx or .pptx)."
        )
    raise UnsupportedFormatError(
        f"Unsupported file format '{ext}' for '{path.name}'. "
        "Supported formats are: .pdf, .xlsx, .pptx"
    )


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CliError("INVALID_ARGUMENTS", message)


def _build_parser():
    p = _Parser(prog="extract_sections.py", description="Extract document sections for Agensi RAG ingestion.", add_help=False)
    p.add_argument("-h", "--help", action="store_true", help="Emit help as JSON.")
    p.add_argument("--project-root", help="Required project root directory.")
    p.add_argument("--documents-dir", help="Documents directory (default: <project-root>/documents).")
    p.add_argument("--recursive", action="store_true", help="Scan subdirectories.")
    p.add_argument("--run-id", help="Safe run identifier (default: generated).")
    return p


def _emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def _error_payload(code, message, project_root=None, run_id=None):
    return {
        "schema_version": "1.0", "operation": "extract", "success": False, "partial": False,
        "error": {"code": code, "message": message},
        "project_root": project_root, "run_id": run_id,
    }


def _resolve_run_id(raw):
    if raw is None:
        return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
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

    if args.documents_dir is None:
        docs = root / "documents"
    else:
        if not args.documents_dir.strip():
            raise CliError("INVALID_DOCUMENTS_DIR", "--documents-dir cannot be empty.")
        p = Path(args.documents_dir).expanduser()
        docs = p if p.is_absolute() else (root / p)
    try:
        docs = docs.resolve(strict=True)
    except OSError as exc:
        raise CliError("INVALID_DOCUMENTS_DIR", f"Documents directory not found: {docs}") from exc
    if not docs.is_dir():
        raise CliError("INVALID_DOCUMENTS_DIR", f"Documents path is not a directory: {docs}")
    return root, docs, _resolve_run_id(args.run_id)


def _prepare_run_dir(root, run_id):
    runtime_root = root / ".agensi_rag"
    if runtime_root.exists() and not runtime_root.is_dir():
        raise CliError("INVALID_RUN_PATH", f"Runtime path is not a directory: {runtime_root}")
    base = runtime_root / "ingest"
    if base.exists() and not base.is_dir():
        raise CliError("INVALID_RUN_PATH", f"Runtime path is not a directory: {base}")
    try:
        base.mkdir(parents=True, exist_ok=True)
        base_resolved = base.resolve(strict=True)
    except OSError as exc:
        raise OperationalError("RUNTIME_DIR_ERROR", f"Unable to create runtime directory: {exc}") from exc
    if not base_resolved.is_relative_to(root):
        raise CliError("INVALID_RUN_PATH", "Runtime directory escapes the project root.")

    run_dir = base_resolved / run_id
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
        run_dir_resolved = run_dir.resolve(strict=True)
    except FileExistsError as exc:
        raise CliError("RUN_ID_ALREADY_EXISTS", "Run ID already exists; use a new --run-id.") from exc
    except OSError as exc:
        raise OperationalError("RUN_DIR_ERROR", f"Unable to create run directory: {exc}") from exc
    if run_dir_resolved.parent != base_resolved:
        raise CliError("INVALID_RUN_ID", "Resolved run directory escapes the ingest directory.")
    return run_dir_resolved


def _scan_files(docs, recursive):
    files = [p for p in docs.glob("**/*" if recursive else "*") if p.is_file()]
    files.sort(key=lambda p: p.relative_to(docs).as_posix().casefold())
    return files


def _extract_all(docs, recursive):
    all_files = _scan_files(docs, recursive)
    supported, skipped = [], []
    for path in all_files:
        ext = path.suffix.lower()
        if ext in SUPPORTED_EXTENSIONS:
            supported.append(path)
        else:
            skipped.append({"file": path.name, "reason": f"Unsupported format '{ext}'"})

    sections, files_indexed, errors = [], [], []
    for path in supported:
        try:
            file_sections = load_document(path)
            if file_sections:
                sections.extend(file_sections)
                files_indexed.append(path.name)
            else:
                errors.append({"file": path.name, "error": "Document produced 0 sections"})
        except (DocumentLoaderError, FileNotFoundError) as exc:
            errors.append({"file": path.name, "error": str(exc)})
        except Exception as exc:
            errors.append({"file": path.name, "error": f"Unexpected extraction error: {exc}"})
    for err in errors:
        print(f"[extract] {err['file']}: {err['error']}", file=sys.stderr)
    return len(all_files), sections, files_indexed, errors, skipped


def _atomic_write(path, write_fn):
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            write_fn(f)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_sections(path, records):
    def write(f):
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    _atomic_write(path, write)


def _write_report(path, payload):
    def write(f):
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    _atomic_write(path, write)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in raw_argv or "--help" in raw_argv:
        _emit({"schema_version": "1.0", "operation": "extract", "success": True,
               "partial": False, "help": parser.format_help()})
        return 0

    root, run_id = None, None
    try:
        args = parser.parse_args(raw_argv)
        root, docs, run_id = _resolve_paths(args)
        run_dir = _prepare_run_dir(root, run_id)
        sections_path = run_dir / "sections.jsonl"
        report_path = run_dir / "extract_report.json"

        with contextlib.redirect_stdout(sys.stderr):
            total_files_found, sections, files_indexed, errors, skipped = _extract_all(docs, args.recursive)

        success = bool(sections)
        partial = success and (bool(errors) or bool(skipped))
        report = {
            "schema_version": "1.0", "operation": "extract", "success": success, "partial": partial,
            "run_id": run_id, "project_root": str(root), "documents_dir": str(docs),
            "recursive": bool(args.recursive), "total_files_found": total_files_found,
            "files_indexed": files_indexed, "skipped_files": skipped, "errors": errors,
            "total_sections": len(sections),
            "artifacts": {"sections_file": str(sections_path), "report_file": str(report_path)},
        }
        if not success:
            report["error"] = {
                "code": "NO_USABLE_SECTIONS",
                "message": "No usable sections were extracted from the supported documents.",
            }
        try:
            _write_sections(sections_path, sections)
            _write_report(report_path, report)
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
        _emit(_error_payload("UNEXPECTED_ERROR", f"Unexpected extraction failure: {exc}",
                             str(root) if root else None, run_id))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
