#!/usr/bin/env python3
"""Agensi RAG FAISS index builder."""

import argparse, json, os, re, shutil, sys, tempfile
from pathlib import Path
import faiss
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSION, MAX_LENGTH, BATCH_SIZE = 384, 256, 32
INDEX_NAME, METADATA_NAME = "index.faiss", "metadata.json"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


class CliError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class OperationalError(Exception):
    def __init__(self, code, message, rollback_performed=False, rollback_success=True):
        super().__init__(message)
        self.code = code
        self.rollback_performed = rollback_performed
        self.rollback_success = rollback_success


class Embedder:
    def __init__(self, local_files_only):
        self.local_files_only = local_files_only
        self.model = self.tokenizer = None

    def _load(self):
        if self.model is None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    MODEL_REPO, revision=MODEL_REVISION, local_files_only=self.local_files_only)
                self.model = AutoModel.from_pretrained(
                    MODEL_REPO, revision=MODEL_REVISION, local_files_only=self.local_files_only)
            except OSError as exc:
                if self.local_files_only:
                    raise OperationalError("MODEL_NOT_CACHED",
                        "Model not cached; approve download and rerun with --allow-model-download.") from exc
                raise OperationalError("MODEL_LOAD_ERROR", f"Model load failed: {exc}") from exc
            self.model.to(torch.device("cpu")).eval()
        return self.model

    def embed(self, texts):
        import torch
        model = self._load()
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        with torch.no_grad():
            tok = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(tok.dtype)
            pooled = (tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            norm = torch.nn.functional.normalize(pooled, p=2, dim=1)
            arr = norm.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        return np.ascontiguousarray(arr, dtype=np.float32)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CliError("INVALID_ARGUMENTS", message)


def _build_parser():
    p = _Parser(prog="build_index.py", add_help=False)
    p.add_argument("--project-root")
    p.add_argument("--run-id")
    p.add_argument("--allow-model-download", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    return p


def _emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n"); sys.stdout.flush()


def _error_payload(code, message, project_root=None, run_id=None, rollback_performed=False, rollback_success=True):
    return {"schema_version": "1.0", "operation": "build_index", "success": False, "partial": False,
            "committed": False, "rollback_performed": rollback_performed, "rollback_success": rollback_success,
            "error": {"code": code, "message": message}, "project_root": project_root, "run_id": run_id}


def _resolve_run_id(raw):
    if not isinstance(raw, str) or not RUN_ID_RE.fullmatch(raw):
        raise CliError("INVALID_RUN_ID", "Invalid run-id.")
    if raw.upper() in RESERVED:
        raise CliError("INVALID_RUN_ID", "Reserved Windows device name.")
    return raw


def _run_file(run_dir, name, code, required=True):
    p = run_dir / name
    if not p.is_file():
        if required:
            raise CliError(code, f"Missing file: {p}")
        if os.path.lexists(str(p)):
            raise CliError("INVALID_RUN_PATH", f"Not a file: {p}")
        return None
    try:
        if not p.resolve(strict=True).is_relative_to(run_dir):
            raise CliError("INVALID_RUN_PATH", f"Path escapes run: {p}")
    except OSError as exc:
        raise CliError("INVALID_RUN_PATH", f"Cannot resolve {p}: {exc}") from exc
    return p


def _resolve_run(args):
    if not args.project_root or not args.project_root.strip():
        raise CliError("INVALID_PROJECT_ROOT", "--project-root is required.")
    try: root = Path(args.project_root).expanduser().resolve(strict=True)
    except OSError as exc: raise CliError("INVALID_PROJECT_ROOT", "Project root not found.") from exc
    if not root.is_dir():
        raise CliError("INVALID_PROJECT_ROOT", "Project root is not a directory.")
    run_id = _resolve_run_id(args.run_id)
    ingest = root / ".agensi_rag" / "ingest"
    if not ingest.is_dir():
        raise CliError("RUN_DIR_NOT_FOUND", f"Run not found: {run_id}")
    try: ingest = ingest.resolve(strict=True)
    except OSError as exc: raise CliError("INVALID_RUN_PATH", f"Cannot resolve ingest path: {exc}") from exc
    if not ingest.is_relative_to(root):
        raise CliError("INVALID_RUN_PATH", "Ingest path escapes root.")
    run_dir = ingest / run_id
    if not run_dir.is_dir():
        raise CliError("RUN_DIR_NOT_FOUND", f"Run not found: {run_id}")
    try: run_dir = run_dir.resolve(strict=True)
    except OSError as exc: raise CliError("INVALID_RUN_PATH", f"Cannot resolve run path: {exc}") from exc
    if run_dir.parent != ingest or not run_dir.is_relative_to(root):
        raise CliError("INVALID_RUN_ID", "Run path escapes ingest.")
    chunks = _run_file(run_dir, "chunks.jsonl", "CHUNKS_FILE_NOT_FOUND")
    report = _run_file(run_dir, "chunk_report.json", "CHUNK_REPORT_NOT_FOUND")
    extract = _run_file(run_dir, "extract_report.json", "INVALID_RUN_PATH", required=False)
    build_report = run_dir / "build_report.json"
    if os.path.lexists(str(build_report)):
        raise CliError("BUILD_REPORT_ALREADY_EXISTS", "build_report.json already exists.")
    return root, run_id, run_dir, chunks, report, extract, build_report


def _read_json(path, code):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise OperationalError(code, f"Cannot read {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise OperationalError(code, f"{path.name} is not a JSON object.")
    return data


def _load_chunks(path, chunk_report):
    chunks = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try: rec = json.loads(line)
                except json.JSONDecodeError as exc: raise OperationalError("INVALID_CHUNKS_FILE", f"Line {lineno}: invalid JSON.") from exc
                if not isinstance(rec, dict):
                    raise OperationalError("INVALID_CHUNKS_FILE", f"Line {lineno}: not an object.")
                for key in ("chunk_id", "text", "source", "file_type"):
                    if not isinstance(rec.get(key), str):
                        raise OperationalError("INVALID_CHUNKS_FILE", f"Line {lineno}: bad {key}.")
                for key in ("chunk_index", "total_chunks"):
                    if not isinstance(rec.get(key), int):
                        raise OperationalError("INVALID_CHUNKS_FILE", f"Line {lineno}: bad {key}.")
                meta = rec.get("metadata", {})
                if not isinstance(meta, dict):
                    raise OperationalError("INVALID_CHUNKS_FILE", f"Line {lineno}: bad metadata.")
                chunks.append({"chunk_id": rec["chunk_id"], "text": rec["text"], "source": rec["source"],
                    "file_type": rec["file_type"], "chunk_index": rec["chunk_index"],
                    "total_chunks": rec["total_chunks"], "page": rec.get("page"), "sheet_name": rec.get("sheet_name"),
                    "row_index": rec.get("row_index"), "slide_number": rec.get("slide_number"), "metadata": meta})
    except OperationalError: raise
    except OSError as exc: raise OperationalError("CHUNKS_READ_ERROR", f"Cannot read chunks: {exc}") from exc
    if not chunks:
        raise OperationalError("NO_USABLE_CHUNKS", "chunks.jsonl is empty.")
    reported = chunk_report.get("total_chunks")
    if reported is not None and reported != len(chunks):
        raise OperationalError("CHUNK_COUNT_MISMATCH", "Chunk count mismatch.")
    return chunks


def _safe_subdir(base, name, root):
    p = base / name
    if p.exists() or p.is_symlink():
        try: r = p.resolve(strict=True)
        except OSError as exc: raise CliError("INVALID_PATH", f"Cannot resolve {p}: {exc}") from exc
        if not r.is_dir() or not r.is_relative_to(base) or not r.is_relative_to(root):
            raise CliError("INVALID_PATH", f"Unsafe path: {p}")
        return r
    try: p.mkdir(parents=True, exist_ok=False); r = p.resolve(strict=True)
    except OSError as exc: raise OperationalError("DIRECTORY_ERROR", f"Cannot create {p}: {exc}") from exc
    if not r.is_relative_to(base) or not r.is_relative_to(root):
        raise CliError("INVALID_PATH", f"Unsafe path: {p}")
    return r


def _prepare_data(root):
    data = _safe_subdir(root, "data", root)
    staging = _safe_subdir(data, ".staging", root)
    backup = _safe_subdir(data, ".backup", root)
    return data, staging, backup, data / ".rebuild.lock"


def _acquire_lock(lock):
    try: fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc: raise OperationalError("LOCK_CONTENTION", "Rebuild lock already exists.") from exc
    except OSError as exc: raise OperationalError("LOCK_ERROR", f"Cannot create lock: {exc}") from exc
    try: os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    finally: os.close(fd)


def _safe_rmtree(path, root):
    if path is None:
        return
    try: r = Path(path).resolve(strict=True)
    except OSError: return
    if r != root and r.is_relative_to(root):
        shutil.rmtree(r, ignore_errors=True)


def _validate_store(directory, expected):
    ip, mp = directory / INDEX_NAME, directory / METADATA_NAME
    if not ip.is_file() or not mp.is_file():
        raise RuntimeError("Missing index or metadata.")
    index = faiss.read_index(str(ip))
    if index.d != DIMENSION or index.ntotal != expected:
        raise RuntimeError(f"Index mismatch: d={index.d}, ntotal={index.ntotal}.")
    try:
        with open(mp, "r", encoding="utf-8") as f: meta = json.load(f)
    except Exception as exc: raise RuntimeError(f"Unreadable metadata: {exc}") from exc
    if not isinstance(meta, dict):
        raise RuntimeError("Metadata is not an object.")
    for key in ("version", "model_name", "dimension", "total_chunks", "chunks"):
        if key not in meta:
            raise RuntimeError(f"Metadata missing {key}.")
    if meta["model_name"] != MODEL_NAME or meta.get("model_revision") != MODEL_REVISION:
        raise RuntimeError("Model identity mismatch.")
    if meta["dimension"] != DIMENSION:
        raise RuntimeError("Dimension mismatch.")
    if meta["total_chunks"] != expected or len(meta["chunks"]) != expected:
        raise RuntimeError("Chunk count mismatch.")
    return index


def _build_staged(chunks, staging, embedder):
    index = faiss.IndexFlatIP(DIMENSION)
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        emb = embedder.embed([c["text"] for c in batch])
        if emb.ndim != 2 or emb.shape != (len(batch), DIMENSION):
            raise OperationalError("EMBEDDING_SHAPE_ERROR", f"Bad embedding shape: {emb.shape}")
        if not np.all(np.isfinite(emb)):
            raise OperationalError("EMBEDDING_VALUE_ERROR", "Non-finite embedding.")
        emb = np.ascontiguousarray(emb, dtype=np.float32)
        faiss.normalize_L2(emb)
        index.add(emb)
    if index.d != DIMENSION or index.ntotal != len(chunks):
        raise OperationalError("INDEX_VALIDATION_ERROR", "Index validation failed.")
    faiss.write_index(index, str(staging / INDEX_NAME))
    metadata = {"version": "1.0", "model_name": MODEL_NAME, "model_revision": MODEL_REVISION, "dimension": DIMENSION, "total_chunks": len(chunks), "chunks": chunks}
    with open(staging / METADATA_NAME, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _commit(staging, data, backup_root, run_id, expected):
    live_index, live_meta = data / INDEX_NAME, data / METADATA_NAME
    existing = {"index": live_index.is_file(), "meta": live_meta.is_file()}
    backup = None
    try:
        try:
            if existing["index"] or existing["meta"]:
                backup = Path(tempfile.mkdtemp(prefix=f"{run_id}-", dir=str(backup_root)))
                if not backup.resolve(strict=True).is_relative_to(data):
                    raise RuntimeError("Backup escapes data directory.")
                if existing["index"]: shutil.copy2(live_index, backup / INDEX_NAME)
                if existing["meta"]: shutil.copy2(live_meta, backup / METADATA_NAME)
        except Exception as exc:
            raise OperationalError("BACKUP_FAILED", f"Backup failed: {exc}") from exc
        replaced = {"index": False, "meta": False}
        try:
            os.replace(staging / INDEX_NAME, live_index)
            replaced["index"] = True
            os.replace(staging / METADATA_NAME, live_meta)
            replaced["meta"] = True
            _validate_store(data, expected)
        except Exception as exc:
            ok = True
            try:
                if existing["index"]: shutil.copy2(backup / INDEX_NAME, live_index)
                elif replaced["index"]: live_index.unlink(missing_ok=True)
                if existing["meta"]: shutil.copy2(backup / METADATA_NAME, live_meta)
                elif replaced["meta"]: live_meta.unlink(missing_ok=True)
            except Exception:
                ok = False
            raise OperationalError("COMMIT_FAILED", f"Commit failed: {exc}", rollback_performed=True, rollback_success=ok) from exc
        return False, True
    finally:
        if backup is not None:
            _safe_rmtree(backup, data)


def _write_build_report(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    try:
        if os.path.lexists(str(path)):
            raise OperationalError("BUILD_REPORT_ALREADY_EXISTS", "build_report.json already exists.")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try: stream.reconfigure(encoding="utf-8")
        except Exception: pass
    root = run_id = staging = lock_path = report = None
    lock_acquired = committed = False
    try:
        args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
        root, run_id, run_dir, chunks_path, chunk_report_path, extract_path, build_report_path = _resolve_run(args)
        chunk_report = _read_json(chunk_report_path, "INVALID_CHUNK_REPORT")
        if chunk_report.get("success") is False:
            raise OperationalError("CHUNK_REPORT_FAILED", "chunk_report.json reports failure.")
        extract_report = _read_json(extract_path, "INVALID_EXTRACT_REPORT") if extract_path else {}
        partial = bool(extract_report.get("partial")) or bool(extract_report.get("errors"))
        partial = partial or bool(chunk_report.get("partial"))
        if partial and not args.allow_partial:
            raise OperationalError("PARTIAL_NOT_ALLOWED", "Partial extraction; use --allow-partial.")
        chunks = _load_chunks(chunks_path, chunk_report)
        data, staging_root, backup_root, lock_path = _prepare_data(root)
        _acquire_lock(lock_path)
        lock_acquired = True
        staging = Path(tempfile.mkdtemp(prefix=f"{run_id}-", dir=str(staging_root)))
        if not staging.resolve(strict=True).is_relative_to(root):
            raise CliError("INVALID_PATH", "Staging path escapes root.")
        _build_staged(chunks, staging, Embedder(local_files_only=not args.allow_model_download))
        try:
            _validate_store(staging, len(chunks))
        except Exception as exc:
            raise OperationalError("STAGING_VALIDATION_FAILED", f"Staging invalid: {exc}") from exc
        report = {"schema_version": "1.0", "operation": "build_index", "success": True,
            "partial": partial, "committed": True, "rollback_performed": False,
            "rollback_success": True, "report_persisted": True, "run_id": run_id,
            "project_root": str(root), "model_name": MODEL_NAME, "model_revision": MODEL_REVISION,
            "dimension": DIMENSION, "total_chunks": len(chunks), "index_path": str(data / INDEX_NAME),
            "metadata_path": str(data / METADATA_NAME)}
        report["rollback_performed"], report["rollback_success"] = _commit(
            staging, data, backup_root, run_id, len(chunks))
        committed = True
        try:
            _write_build_report(build_report_path, report)
        except Exception as exc:
            report["report_persisted"] = False
            report["report_error"] = f"build_report.json not persisted: {exc}"
        _emit(report)
        return 0
    except CliError as exc:
        if committed: _emit(report); return 0
        _emit(_error_payload(exc.code, str(exc), str(root) if root else None, run_id))
        return 2
    except OperationalError as exc:
        if committed: _emit(report); return 0
        _emit(_error_payload(exc.code, str(exc), str(root) if root else None, run_id,
                             exc.rollback_performed, exc.rollback_success))
        return 1
    except Exception as exc:
        if committed: _emit(report); return 0
        _emit(_error_payload("UNEXPECTED_ERROR", f"Build failed: {exc}",
                             str(root) if root else None, run_id))
        return 1
    finally:
        if staging is not None and root is not None:
            _safe_rmtree(staging, root)
        if lock_acquired and lock_path is not None:
            try: lock_path.unlink(missing_ok=True)
            except OSError: pass


if __name__ == "__main__":
    raise SystemExit(main())
