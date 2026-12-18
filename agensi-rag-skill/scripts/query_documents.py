#!/usr/bin/env python3
"""Standalone semantic evidence retriever for the Agensi RAG skill.

Loads the persistent local FAISS index/metadata, embeds the query with the same
pinned all-MiniLM-L6-v2 configuration as build_index.py, and returns ranked
evidence with source locators. It never generates a final answer; the buyer's
AI agent composes the answer from the returned evidence.

Retrieval is plain exact cosine-similarity top-k via FAISS IndexFlatIP with
L2-normalized embeddings, matching FAISSVectorStore.search()/retrieve()'s
default general semantic path. No similarity threshold, ranking heuristic or
scoring conversion is added; the case-register-specific rules in the original
project's retrieval module are intentionally not included.
"""

import argparse, json, os, re, sys
from pathlib import Path
import faiss
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSION, MAX_LENGTH, DEFAULT_TOP_K = 384, 256, 4
INDEX_NAME, METADATA_NAME, EVIDENCE_NAME = "index.faiss", "metadata.json", "evidence.json"
SUPPORTED_METADATA_VERSION = "1.0"
QUERY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


class CliError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class OperationalError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Embedder:
    """Direct-Transformers embedder identical to build_index.py."""

    def __init__(self, local_files_only):
        self.local_files_only = local_files_only
        self.model = self.tokenizer = None

    def _load(self):
        if self.model is None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION, local_files_only=self.local_files_only)
                self.model = AutoModel.from_pretrained(MODEL_REPO, revision=MODEL_REVISION, local_files_only=self.local_files_only)
            except OSError as exc:
                if self.local_files_only:
                    raise OperationalError("MODEL_NOT_CACHED", "Model not cached; approve download and rerun with --allow-model-download.") from exc
                raise OperationalError("MODEL_LOAD_ERROR", f"Model load failed: {exc}") from exc
            self.model.to(torch.device("cpu")).eval()
        return self.model

    def embed(self, texts):
        import torch
        model = self._load()
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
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
    p = _Parser(prog="query_documents.py", description="Retrieve ranked document evidence for a query.", add_help=False)
    p.add_argument("-h", "--help", action="store_true", help="Emit help as JSON.")
    p.add_argument("--project-root", help="Required project root directory.")
    p.add_argument("--query", help="Required question or search text.")
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Evidence chunks to retrieve (default: 4).")
    p.add_argument("--query-id", help="Optional query identifier (auto-generated when omitted).")
    p.add_argument("--allow-model-download", action="store_true", help="Allow model download if not cached.")
    return p


def _emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def _diag(message):
    try:
        sys.stderr.write(f"query_documents: {message}\n")
        sys.stderr.flush()
    except Exception:
        pass


def _error_payload(code, message, project_root=None, query_id=None):
    return {"schema_version": "1.0", "operation": "query", "success": False, "evidence": [],
            "error": {"code": code, "message": message},
            "project_root": project_root, "query_id": query_id}


def _resolve_root(args):
    if args.project_root is None or not args.project_root.strip():
        raise CliError("INVALID_PROJECT_ROOT", "--project-root is required and cannot be empty.")
    try:
        root = Path(args.project_root).expanduser().resolve(strict=True)
    except OSError as exc:
        raise CliError("INVALID_PROJECT_ROOT", f"Project root not found: {args.project_root}") from exc
    if not root.is_dir():
        raise CliError("INVALID_PROJECT_ROOT", f"Project root is not a directory: {root}")
    return root


def _validate_query_id(raw):
    if not isinstance(raw, str) or not QUERY_ID_RE.fullmatch(raw):
        raise CliError("INVALID_QUERY_ID", "query-id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$.")
    if raw.upper() in RESERVED:
        raise CliError("INVALID_QUERY_ID", "query-id uses a reserved Windows device name.")
    return raw


def _generate_query_id(probe_base):
    for _ in range(8):
        candidate = "q" + os.urandom(8).hex()
        if not os.path.lexists(str(probe_base / candidate)):
            return candidate
    raise OperationalError("QUERY_ID_GENERATION_FAILED", "Unable to generate a unique query-id.")


def _safe_dir(parent, name, root):
    p = parent / name
    if p.exists() or p.is_symlink():
        try: r = p.resolve(strict=True)
        except OSError as exc: raise CliError("INVALID_PATH", f"Unable to resolve {p}: {exc}") from exc
        if not r.is_dir() or not r.is_relative_to(parent) or not r.is_relative_to(root):
            raise CliError("INVALID_PATH", f"Unsafe directory path: {p}")
        return r
    try: p.mkdir(exist_ok=False); r = p.resolve(strict=True)
    except OSError as exc: raise OperationalError("DIRECTORY_ERROR", f"Unable to create {p}: {exc}") from exc
    if not r.is_relative_to(parent) or not r.is_relative_to(root):
        raise CliError("INVALID_PATH", f"Unsafe directory path: {p}")
    return r


def _resolve_store_paths(root):
    data = root / "data"
    if not data.is_dir():
        raise OperationalError("VECTOR_STORE_NOT_FOUND", f"Vector store directory not found: {data}. Run build_index.py first.")
    try: data = data.resolve(strict=True)
    except OSError as exc: raise OperationalError("VECTOR_STORE_NOT_FOUND", f"Unable to resolve vector store directory: {exc}") from exc
    if not data.is_relative_to(root):
        raise CliError("INVALID_PATH", "Vector store directory escapes the project root.")
    index_path, metadata_path = data / INDEX_NAME, data / METADATA_NAME
    if not index_path.is_file() and not metadata_path.is_file():
        raise OperationalError("VECTOR_STORE_NOT_FOUND", f"Vector store files are missing in {data}. Run build_index.py first.")
    if not index_path.is_file():
        raise OperationalError("VECTOR_STORE_INCOMPLETE", f"Incomplete vector store: missing FAISS index {index_path}.")
    if not metadata_path.is_file():
        raise OperationalError("VECTOR_STORE_INCOMPLETE", f"Incomplete vector store: missing metadata {metadata_path}.")
    for p in (index_path, metadata_path):
        try: resolved = p.resolve(strict=True)
        except OSError as exc: raise OperationalError("VECTOR_STORE_INCOMPLETE", f"Unable to resolve {p}: {exc}") from exc
        if not resolved.is_relative_to(data):
            raise CliError("INVALID_PATH", f"Vector store file escapes data directory: {p}")
    return data, index_path, metadata_path


def _load_metadata(metadata_path):
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as exc:
        raise OperationalError("METADATA_INVALID", f"Unreadable metadata.json: {exc}") from exc
    if not isinstance(meta, dict):
        raise OperationalError("METADATA_INVALID", "metadata.json root must be a JSON object.")
    for key in ("dimension", "total_chunks", "chunks"):
        if key not in meta:
            raise OperationalError("METADATA_INVALID", f"metadata.json missing required key '{key}'.")
    version = meta.get("version")
    if version is not None and version != SUPPORTED_METADATA_VERSION:
        raise OperationalError("UNSUPPORTED_METADATA", f"Unsupported metadata version: {version!r}.")
    if meta.get("model_name", MODEL_NAME) != MODEL_NAME or meta.get("model_revision", MODEL_REVISION) != MODEL_REVISION:
        raise OperationalError("UNSUPPORTED_MODEL", "Unsupported metadata model_name/model_revision for this embedder.")
    dimension = meta["dimension"]
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension != DIMENSION:
        raise OperationalError("DIMENSION_MISMATCH", f"Unsupported metadata dimension: {dimension!r}; expected {DIMENSION}.")
    chunks, total_chunks = meta["chunks"], meta["total_chunks"]
    if not isinstance(chunks, list):
        raise OperationalError("METADATA_INVALID", "metadata.json 'chunks' must be a list.")
    if isinstance(total_chunks, bool) or not isinstance(total_chunks, int) or total_chunks != len(chunks):
        raise OperationalError("CHUNK_COUNT_MISMATCH", f"Metadata total_chunks ({total_chunks!r}) does not match chunks list ({len(chunks)}).")
    return chunks, total_chunks


def _validate_chunk_record(rec, idx):
    def bad(key):
        return OperationalError("MALFORMED_CHUNK_RECORD", f"Chunk record {idx} has invalid '{key}'.")
    if not isinstance(rec, dict):
        raise OperationalError("MALFORMED_CHUNK_RECORD", f"Chunk record {idx} is not an object.")
    for key in ("text", "source", "file_type", "chunk_id"):
        if not isinstance(rec.get(key), str): raise bad(key)
    for key in ("chunk_index", "total_chunks"):
        val = rec.get(key)
        if isinstance(val, bool) or not isinstance(val, int): raise bad(key)
    for key in ("page", "row_index", "slide_number"):
        val = rec.get(key)
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)): raise bad(key)
    val = rec.get("sheet_name")
    if val is not None and not isinstance(val, str): raise bad("sheet_name")
    if not isinstance(rec.get("metadata", {}), dict): raise bad("metadata")
    return rec


def _load_index(index_path, expected_chunks):
    try:
        index = faiss.read_index(str(index_path))
    except Exception as exc:
        raise OperationalError("INDEX_CORRUPT", f"Unable to read FAISS index: {exc}") from exc
    if not isinstance(index, faiss.IndexFlatIP):
        raise OperationalError("UNSUPPORTED_INDEX", f"Unsupported FAISS index type '{type(index).__name__}'; expected IndexFlatIP.")
    if index.d != DIMENSION:
        raise OperationalError("DIMENSION_MISMATCH", f"FAISS index dimension ({index.d}) does not match metadata/embedder dimension ({DIMENSION}).")
    if index.ntotal != expected_chunks:
        raise OperationalError("CHUNK_COUNT_MISMATCH", f"FAISS index has {index.ntotal} vectors but metadata contains {expected_chunks} chunks.")
    return index


def _search(index, chunks, query, top_k, embedder):
    total = index.ntotal
    if total == 0:
        return []
    query_vec = embedder.embed([query])
    if query_vec.ndim != 2 or query_vec.shape != (1, DIMENSION):
        raise OperationalError("EMBEDDING_SHAPE_ERROR", f"Unexpected query embedding shape: {query_vec.shape}.")
    if not np.all(np.isfinite(query_vec)):
        raise OperationalError("EMBEDDING_VALUE_ERROR", "Query embedding contains non-finite values.")
    query_vec = np.ascontiguousarray(query_vec, dtype=np.float32)
    faiss.normalize_L2(query_vec)
    try:
        scores, indices = index.search(query_vec, min(top_k, total))
    except Exception as exc:
        raise OperationalError("SEARCH_FAILED", f"FAISS search failed: {exc}") from exc
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if 0 <= idx < len(chunks):
            results.append((chunks[idx], float(score)))
    return results


def _format_location(rec):
    """Same location formatting rules as the existing retrieval module."""
    parts = []
    if rec.get("page") is not None: parts.append(f"Page {rec['page']}")
    sheet_name = rec.get("sheet_name")
    if sheet_name is not None and sheet_name.strip(): parts.append(f"Sheet '{sheet_name.strip()}'")
    if rec.get("row_index") is not None: parts.append(f"Row {rec['row_index']}")
    if rec.get("slide_number") is not None: parts.append(f"Slide {rec['slide_number']}")
    return ", ".join(parts)


def _evidence_entry(rank, rec, score):
    location = _format_location(rec)
    source = rec["source"] if rec.get("source") else "Unknown source"
    return {
        "rank": rank, "score": score, "chunk_id": rec["chunk_id"], "text": rec["text"],
        "source": rec["source"], "file_type": rec["file_type"],
        "location": location, "label": f"{source} ({location})" if location else source,
        "chunk_index": rec["chunk_index"], "total_chunks": rec["total_chunks"],
        "page": rec.get("page"), "sheet_name": rec.get("sheet_name"),
        "row_index": rec.get("row_index"), "slide_number": rec.get("slide_number"),
        "metadata": rec.get("metadata", {}),
    }


def _cleanup_query_dir(tmp_path, qdir):
    try: tmp_path.unlink(missing_ok=True)
    except OSError: pass
    try: qdir.rmdir()
    except OSError: pass


def _write_evidence(query_base, query_id, root, payload):
    qdir = query_base / query_id
    if os.path.lexists(str(qdir)):
        raise CliError("QUERY_ID_ALREADY_EXISTS", f"Query ID already exists: {query_id}")
    try: qdir.mkdir(exist_ok=False)
    except FileExistsError as exc: raise CliError("QUERY_ID_ALREADY_EXISTS", f"Query ID already exists: {query_id}") from exc
    except OSError as exc: raise OperationalError("QUERY_DIR_ERROR", f"Unable to create query directory: {exc}") from exc
    try: qdir_resolved = qdir.resolve(strict=True)
    except OSError as exc: raise OperationalError("QUERY_DIR_ERROR", f"Unable to resolve query directory: {exc}") from exc
    if qdir_resolved.parent != query_base or not qdir_resolved.is_relative_to(root):
        raise CliError("INVALID_QUERY_ID", "Resolved query directory escapes the query directory.")
    evidence_path = qdir_resolved / EVIDENCE_NAME
    tmp_path = qdir_resolved / (EVIDENCE_NAME + ".tmp")
    try:
        if os.path.lexists(str(evidence_path)):
            raise OperationalError("EVIDENCE_ALREADY_EXISTS", f"Evidence already exists: {evidence_path}")
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_path, evidence_path)
    except OperationalError:
        _cleanup_query_dir(tmp_path, qdir_resolved)
        raise
    except Exception as exc:
        _cleanup_query_dir(tmp_path, qdir_resolved)
        raise OperationalError("EVIDENCE_WRITE_ERROR", f"Unable to write evidence.json: {exc}") from exc
    return evidence_path


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try: stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass

    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in raw_argv or "--help" in raw_argv:
        _emit({"schema_version": "1.0", "operation": "query", "success": True, "help": parser.format_help()})
        return 0

    root, query_id = None, None
    try:
        args = parser.parse_args(raw_argv)
        root = _resolve_root(args)

        query = args.query
        if not isinstance(query, str) or not query.strip():
            raise CliError("INVALID_QUERY", "--query is required and cannot be empty or whitespace.")
        top_k = args.top_k
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise CliError("INVALID_TOP_K", f"--top-k must be a positive integer, got {top_k}.")

        data, index_path, metadata_path = _resolve_store_paths(root)
        chunks, total_chunks = _load_metadata(metadata_path)
        for i, rec in enumerate(chunks):
            _validate_chunk_record(rec, i)
        index = _load_index(index_path, total_chunks)

        probe_base = root / ".agensi_rag" / "query"
        if args.query_id is not None:
            query_id = _validate_query_id(args.query_id)
            if os.path.lexists(str(probe_base / query_id)):
                raise CliError("QUERY_ID_ALREADY_EXISTS", f"Query ID already exists: {query_id}")
        else:
            query_id = _generate_query_id(probe_base)

        embedder = Embedder(local_files_only=not args.allow_model_download)
        results = _search(index, chunks, query, top_k, embedder)
        evidence = [_evidence_entry(rank, rec, score) for rank, (rec, score) in enumerate(results, start=1)]

        runtime_root = _safe_dir(root, ".agensi_rag", root)
        query_base = _safe_dir(runtime_root, "query", root)
        evidence_path = query_base / query_id / EVIDENCE_NAME
        payload = {
            "schema_version": "1.0", "operation": "query", "success": True,
            "query_id": query_id, "query": query, "top_k": top_k,
            "project_root": str(root), "index_path": str(index_path),
            "metadata_path": str(metadata_path), "evidence_path": str(evidence_path),
            "model_name": MODEL_NAME, "model_revision": MODEL_REVISION, "dimension": DIMENSION,
            "total_chunks": total_chunks, "returned": len(evidence), "evidence": evidence,
        }
        _write_evidence(query_base, query_id, root, payload)
        _diag(f"query_id={query_id} returned={len(evidence)} total_chunks={total_chunks}")
        _emit(payload)
        return 0
    except CliError as exc:
        _diag(f"error {exc.code}: {exc}")
        _emit(_error_payload(exc.code, str(exc), str(root) if root else None, query_id))
        return 2
    except OperationalError as exc:
        _diag(f"error {exc.code}: {exc}")
        _emit(_error_payload(exc.code, str(exc), str(root) if root else None, query_id))
        return 1
    except Exception as exc:
        _diag(f"unexpected error: {exc}")
        _emit(_error_payload("UNEXPECTED_ERROR", f"Query failed: {exc}", str(root) if root else None, query_id))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
