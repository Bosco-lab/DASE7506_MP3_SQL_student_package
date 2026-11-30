"""Singleton offline unanchored Text-to-SQL generator (tscholak/2jrayxos) with audit logging."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any

import sqlglot
from sqlglot import exp

from ast_repair import has_suspicious_non_fk_join, validate_and_fix_schema_columns
from prompt_utils import extract_and_validate_sql

_LIB_DIR = Path(__file__).resolve().parent
_SUBMISSION_DIR = _LIB_DIR.parent
_EXP_ROOT = _SUBMISSION_DIR.parent
_BASE_REPO = "tscholak/2jrayxos"
_BASE_REVISION = "a79dc1cdb45dc418d04529fbe5c5a49b80c9158f"

_MODEL_LOCK = threading.Lock()
_AUDIT_LOCK = threading.Lock()
_CACHED_KEY: tuple[str, str, str] | None = None
_CACHED_BUNDLE: tuple[Any, Any, str] | None = None


def _resolve_device() -> str:
    import torch

    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_vis == "-1":
        return "cpu"
    want = os.environ.get("MP3_DEVICE", "cpu").strip().lower()
    if want == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_base_dir() -> str:
    env_dir = os.environ.get("MP3_BASE_MODEL")
    if env_dir:
        return env_dir
    for candidate in (
        _EXP_ROOT / "models" / "tscholak-2jrayxos-a79dc1cd",
        _EXP_ROOT.parent / "models" / "tscholak-2jrayxos-a79dc1cd",
        _EXP_ROOT.parent / "exp_1129" / "models" / "tscholak-2jrayxos-a79dc1cd",
    ):
        if candidate.is_dir():
            return str(candidate)
    return _BASE_REPO


def get_or_load_model(use_lora: bool = False) -> tuple[Any, Any, str, str]:
    """Load and cache tscholak/2jrayxos offline once per process (single model, no LoRA)."""
    global _CACHED_KEY, _CACHED_BUNDLE
    del use_lora  # Single open-source model only; LoRA/PEFT removed.
    base_dir = _resolve_base_dir()
    device = _resolve_device()
    cpu_dtype = os.environ.get("MP3_CPU_DTYPE", "float32").strip().lower()
    key = (base_dir, device, cpu_dtype)

    with _MODEL_LOCK:
        if _CACHED_KEY == key and _CACHED_BUNDLE is not None:
            tok, model, dev = _CACHED_BUNDLE
            return tok, model, base_dir, dev

        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if device == "cpu":
            threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
            torch.set_num_threads(max(1, min(threads, 4)))
            dtype = torch.bfloat16 if cpu_dtype == "bfloat16" else torch.float32
        else:
            dtype = torch.bfloat16

        tokenizer = AutoTokenizer.from_pretrained(
            base_dir, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            base_dir,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=dtype,
        )
        model = model.to(device)
        model.eval()
        _CACHED_KEY = key
        _CACHED_BUNDLE = (tokenizer, model, device)
        return tokenizer, model, base_dir, device


def _append_audit(record: dict[str, Any]) -> None:
    audit_path = Path(
        os.environ.get("MP3_AUDIT_LOG") or (_EXP_ROOT / "outputs" / "e2" / "llm_audit_log.jsonl")
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with _AUDIT_LOCK:
        with audit_path.open("a", encoding="utf-8") as fh:
            fh.write(line)


def _col_count_matches(sql: str, expected_cols: int) -> bool:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        if isinstance(tree, exp.Select):
            return len(tree.expressions) == expected_cols
        if isinstance(tree, exp.SetOperation):
            left = tree.left
            if isinstance(left, exp.Subquery):
                left = left.this
            if isinstance(left, exp.Select):
                return len(left.expressions) == expected_cols
    except Exception:
        pass
    return False


def _q_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


_STOP_WORDS = {
    "the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "that", "this",
    "these", "those", "whose", "have", "has", "had", "do", "does", "did", "not",
    "no", "what", "which", "who", "where", "when", "how", "show", "list", "find",
    "give", "tell", "return", "get", "names", "name", "count", "number", "many",
    "distinct", "all", "each", "every", "than", "more", "less", "most", "least",
}


def _collect_episode_values(
    question: str,
    raw_schema: list[dict[str, Any]],
    example: dict[str, Any],
    probed_values: list[dict[str, Any]] | None,
) -> dict[tuple[str, str], list[str]]:
    """Collect grounded column values strictly from in-episode probe results and public example."""
    q_low = question.lower()
    q_content = _q_tokens(question) - _STOP_WORDS
    col_vals: dict[tuple[str, str], list[str]] = {}

    def _add(
        t_low: str,
        c_low: str,
        vals: list[str],
        matched: bool = False,
        short_enum_col: bool = False,
    ) -> None:
        scored = []
        for idx, v in enumerate(vals):
            s = str(v).strip()
            if not s or len(s) > 60:
                continue
            s_low = s.lower()
            sc = 0
            if s_low in q_low and len(s_low) >= 2:
                sc += 100 + len(s_low)
            else:
                ov = len((_q_tokens(s) - _STOP_WORDS) & q_content)
                if ov > 0:
                    sc += 10 * ov
                elif matched:
                    sc += max(20, 60 - idx)
                elif short_enum_col:
                    sc += max(10, 30 - idx)
            if sc > 0:
                scored.append((sc, s))
        scored.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        bucket = col_vals.setdefault((t_low, c_low), [])
        seen = {x.lower() for x in bucket}
        for _, s in scored:
            if s.lower() not in seen:
                seen.add(s.lower())
                bucket.append(s)
            if len(bucket) >= 2:
                break

    for pv in probed_values or []:
        t = str(pv.get("table") or "").lower()
        c = str(pv.get("col") or "").lower()
        raw_vals = [str(v) for v in (pv.get("values") or []) if v is not None]
        if t and c and raw_vals:
            is_matched = bool(pv.get("matched", False))
            is_complete = bool(pv.get("complete", True))
            short_enum = (
                is_complete
                and 2 <= len(raw_vals) <= 4
                and all(1 <= len(v.strip()) <= 12 for v in raw_vals)
                and bool((_q_tokens(c) - _STOP_WORDS) & q_content)
            )
            _add(t, c, raw_vals, matched=is_matched, short_enum_col=short_enum)

    ex_cols = example.get("columns") or []
    ex_rows = example.get("rows") or []
    if ex_cols and ex_rows:
        col_to_tbls: dict[str, list[str]] = {}
        for tbl in raw_schema:
            t_low = tbl["name"].lower()
            for col in tbl.get("columns", []):
                col_to_tbls.setdefault(col["name"].lower(), []).append(t_low)
        for idx, h in enumerate(ex_cols):
            h_low = str(h).strip().lower().split(".")[-1]
            tbls = col_to_tbls.get(h_low, [])
            if len(tbls) == 1:
                cells = [str(r[idx]) for r in ex_rows[:8] if idx < len(r) and isinstance(r[idx], str)]
                if cells:
                    _add(tbls[0], h_low, cells)
    return col_vals


def _reorder_schema_lexical(raw_schema: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
    q_toks = _q_tokens(question)
    q_low = question.lower()

    def tok_score(name: str) -> int:
        parts = set(re.findall(r"[a-z0-9]+", name.lower()))
        overlap = len(parts & q_toks)
        substr = 1 if name.lower().replace("_", " ") in q_low else 0
        return substr * 10 + overlap

    ranked_tables = []
    for t_idx, tbl in enumerate(raw_schema):
        t_score = tok_score(tbl["name"])
        cols = list(tbl.get("columns", []))
        cols_ranked = sorted(
            enumerate(cols),
            key=lambda it: (-tok_score(it[1]["name"]), -int(bool(it[1].get("pk", 0))), it[0]),
        )
        best_col = max((tok_score(c["name"]) for c in cols), default=0)
        new_tbl = dict(tbl)
        new_tbl["columns"] = [c for _, c in cols_ranked]
        ranked_tables.append((-(t_score * 2 + best_col), t_idx, new_tbl))

    ranked_tables.sort(key=lambda x: (x[0], x[1]))
    return [t for _, _, t in ranked_tables]


def _build_picard_prompt(
    question: str,
    raw_schema: list[dict[str, Any]],
    col_values: dict[tuple[str, str], list[str]],
) -> str:
    table_chunks = []
    for tbl in raw_schema:
        t_low = tbl["name"].lower()
        col_chunks = []
        for col in tbl.get("columns", []):
            c_low = col["name"].lower()
            vals = col_values.get((t_low, c_low), [])
            if vals:
                v_str = " , ".join(f'"{v.lower()}"' for v in vals[:2])
                col_chunks.append(f"{c_low} ( {v_str} )")
            else:
                col_chunks.append(c_low)
        table_chunks.append(f"{t_low} : {' , '.join(col_chunks)}")
    return f"{question.strip()} | database | {' | '.join(table_chunks)}"


def _make_empty_memory_db(raw_schema: list[dict[str, Any]]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    for tbl in raw_schema:
        cols_def = []
        for col in tbl.get("columns", []):
            cname = col["name"].replace('"', '""')
            ctype = col.get("type") or "TEXT"
            cols_def.append(f'"{cname}" {ctype}')
        tname = tbl["name"].replace('"', '""')
        conn.execute(f'CREATE TABLE "{tname}" ({", ".join(cols_def)});')
    return conn


def _extract_t5_sql(raw_text: str) -> str:
    txt = raw_text.replace("<pad>", "").replace("</s>", "").strip()
    if "|" in txt:
        txt = txt.split("|", 1)[1].strip()
    if "<unk>" in txt:
        txt = re.sub(r"<unk>\s*=", "<=", txt)
        txt = re.sub(r"=\s*<unk>", "<=", txt)
        txt = txt.replace("<unk>", "<")
    return txt


def _normalize_t5_double_quotes(
    sql_txt: str,
    schema_info: dict[str, Any],
    question: str = "",
    col_values: dict[tuple[str, str], list[str]] | None = None,
) -> str:
    """Convert PICARD double-quoted literals to SQLite single quotes and restore exact literal casing."""
    ident_names = {t.lower() for t in schema_info.get("tables", {})}
    for tbl in schema_info.get("tables", {}).values():
        ident_names.update(c.lower() for c in tbl.get("columns", {}))

    def _repl_dq(m: re.Match[str]) -> str:
        inner = m.group(1)
        if inner.lower() in ident_names:
            return m.group(0)
        return "'" + inner.replace("'", "''") + "'"

    sql_txt = re.sub(r'"([^"]*)"', _repl_dq, sql_txt)

    known_vals: dict[str, str] = {}
    for vals in (col_values or {}).values():
        for v in vals:
            known_vals.setdefault(v.lower(), v)
    q_low = question.lower()

    def _repl_sq(m: re.Match[str]) -> str:
        raw = m.group(1)
        unesc = raw.replace("''", "'")
        low = unesc.lower()
        if not unesc or not re.search(r"[a-z]", low):
            return m.group(0)
        if low in known_vals:
            fixed = known_vals[low]
            return "'" + fixed.replace("'", "''") + "'"
        pos = q_low.find(low)
        if pos != -1:
            fixed = question[pos : pos + len(unesc)]
            if fixed != unesc:
                return "'" + fixed.replace("'", "''") + "'"
        return m.group(0)

    return re.sub(r"'((?:''|[^'])*)'", _repl_sq, sql_txt)


class _EmptyDBCompileLogitsProcessor:
    """Block premature EOS during beam search if decoded SQL fails SQLite compilation."""

    def __init__(self, tokenizer: Any, conn: sqlite3.Connection, eos_id: int, max_rejects: int = 24):
        self.tokenizer = tokenizer
        self.conn = conn
        self.eos_id = eos_id
        self.max_rejects = max_rejects
        self.rejects = 0

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.rejects >= self.max_rejects:
            return scores
        top_ids = scores.argmax(dim=-1)
        for row_idx in range(input_ids.shape[0]):
            if int(top_ids[row_idx].item()) == self.eos_id:
                decoded = self.tokenizer.decode(input_ids[row_idx], skip_special_tokens=False)
                sql = _extract_t5_sql(decoded)
                ok = False
                if sql:
                    try:
                        self.conn.execute("EXPLAIN QUERY PLAN " + sql)
                        ok = True
                    except Exception:
                        ok = False
                if not ok:
                    scores[row_idx, self.eos_id] = -1e9
                    self.rejects += 1
                    if self.rejects >= self.max_rejects:
                        break
        return scores


def _consensus_key(sql: str) -> str:
    """Normalize local table alias spellings while keeping predicate structure and literal case."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        tree = None
    if isinstance(tree, exp.Select) and not tree.find(exp.Subquery, exp.CTE):
        tables = list(tree.find_all(exp.Table))
        if len({t.name.casefold() for t in tables}) == len(tables) and tables:
            cloned = tree.copy()
            c_tables = list(cloned.find_all(exp.Table))
            aliases = {t.alias_or_name.casefold(): t.name.casefold() for t in c_tables}
            for col in cloned.find_all(exp.Column):
                q = col.table.casefold()
                if q in aliases:
                    col.set("table", exp.to_identifier(aliases[q]) if len(c_tables) > 1 else None)
            for t in c_tables:
                t.set("alias", None)
            try:
                return cloned.sql(dialect="sqlite", normalize=True)
            except Exception:
                pass
    return re.sub(r"\s+", " ", sql.strip()).rstrip(";").strip().lower()


def propose_llm_beams(
    observation: dict[str, Any],
    schema_info: dict[str, Any] | None,
    retrieved_examples: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    use_lora: bool = False,
    num_beams: int = 3,
    max_new_tokens: int = 256,
    round_idx: int = 1,
    probed_values: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate unanchored SQL beams via tscholak/2jrayxos with dual schema order and EOS compile guard."""
    del retrieved_examples, candidates, use_lora
    if schema_info is None:
        return []

    import torch
    from transformers import LogitsProcessorList

    tokenizer, model, base_dir, device = get_or_load_model(use_lora=False)
    raw_schema = schema_info["raw"]
    question = observation["task"]["question"]
    col_values = _collect_episode_values(question, raw_schema, observation["example"], probed_values)

    if num_beams >= 4:
        n1 = (num_beams + 1) // 2
        n2 = num_beams - n1
        passes = [
            ("orig", _build_picard_prompt(question, raw_schema, col_values), n1),
            ("reord", _build_picard_prompt(question, _reorder_schema_lexical(raw_schema, question), col_values), n2),
        ]
    elif round_idx >= 2:
        passes = [
            ("reord", _build_picard_prompt(question, _reorder_schema_lexical(raw_schema, question), col_values), num_beams)
        ]
    else:
        passes = [("orig", _build_picard_prompt(question, raw_schema, col_values), num_beams)]

    mem_conn = _make_empty_memory_db(raw_schema)
    started = time.perf_counter()
    prompt_tokens_total = 0
    per_pass_items: list[list[dict[str, Any]]] = []
    beam_gen_tokens: list[int] = []
    prompts_logged: list[str] = []

    try:
        for tag, prompt, n_b in passes:
            prompts_logged.append(prompt)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
            prompt_tokens_total += int(inputs["input_ids"].shape[1])
            proc = LogitsProcessorList(
                [_EmptyDBCompileLogitsProcessor(tokenizer, mem_conn, tokenizer.eos_token_id, max_rejects=24)]
            )
            with torch.inference_mode():
                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=min(max_new_tokens, 2048),
                    do_sample=False,
                    num_beams=n_b,
                    num_return_sequences=n_b,
                    early_stopping=True,
                    logits_processor=proc,
                    return_dict_in_generate=True,
                    output_scores=False,
                )
            sequences = gen_out.sequences
            seq_scores = getattr(gen_out, "sequences_scores", None)
            items = []
            for idx in range(sequences.shape[0]):
                seq = sequences[idx]
                non_pad = int((seq != tokenizer.pad_token_id).sum().item())
                beam_gen_tokens.append(non_pad)
                raw_txt = tokenizer.decode(seq, skip_special_tokens=False)
                clean_txt = tokenizer.decode(seq, skip_special_tokens=True).strip()
                sql_txt = _extract_t5_sql(raw_txt)
                lprob = float(seq_scores[idx].item()) if seq_scores is not None else -float(idx)
                items.append(
                    {
                        "pass": tag,
                        "pass_rank": idx,
                        "raw": clean_txt,
                        "sql_txt": sql_txt,
                        "seq_score": lprob,
                    }
                )
            per_pass_items.append(items)
    finally:
        mem_conn.close()

    elapsed = time.perf_counter() - started
    interleaved: list[dict[str, Any]] = []
    max_len = max((len(p) for p in per_pass_items), default=0)
    for j in range(max_len):
        for p in per_pass_items:
            if j < len(p):
                interleaved.append(p[j])

    expected_cols = len(observation["example"].get("columns", []))
    by_key: dict[str, dict[str, Any]] = {}
    raw_beams = [it["raw"] for it in interleaved]

    for idx, item in enumerate(interleaved):
        norm_txt = _normalize_t5_double_quotes(item["sql_txt"], schema_info, question, col_values)
        sql = extract_and_validate_sql(norm_txt, schema_info)
        if not sql:
            continue
        schema_valid, fixed_sql = validate_and_fix_schema_columns(
            sql, schema_info, observation["example"]
        )
        ck = _consensus_key(fixed_sql)
        col_ok = _col_count_matches(fixed_sql, expected_cols)
        non_fk = has_suspicious_non_fk_join(fixed_sql, schema_info)
        existing = by_key.get(ck)
        if existing is not None:
            existing["passes"].add(item["pass"])
            ptag = item["pass"]
            pr = existing["pass_ranks"]
            pr[ptag] = min(pr[ptag], item["pass_rank"]) if ptag in pr else item["pass_rank"]
            existing["best_pass_rank"] = min(existing["best_pass_rank"], item["pass_rank"])
            existing["seq_score"] = max(existing["seq_score"], item["seq_score"])
            if not existing["schema_valid"] and schema_valid:
                existing["sql"] = fixed_sql
                existing["schema_valid"] = bool(schema_valid)
                existing["col_count_match"] = bool(col_ok)
                existing["non_fk"] = bool(non_fk)
            continue
        by_key[ck] = {
            "sql": fixed_sql,
            "schema_valid": bool(schema_valid),
            "col_count_match": bool(col_ok),
            "non_fk": bool(non_fk),
            "seq_score": item["seq_score"],
            "beam_rank": idx,
            "best_pass_rank": item["pass_rank"],
            "pass_ranks": {item["pass"]: item["pass_rank"]},
            "pass": item["pass"],
            "passes": {item["pass"]},
            "consensus": False,
            "top_consensus": False,
        }

    valid_candidates = list(by_key.values())
    for c in valid_candidates:
        c["passes"] = sorted(c["passes"])
        c["consensus"] = len(c["passes"]) >= 2
        pr = c["pass_ranks"]
        c["top_consensus"] = pr.get("orig") == 0 and pr.get("reord") == 0

    valid_candidates.sort(
        key=lambda c: (
            int(c["schema_valid"]),
            int(c["col_count_match"]),
            int(not c["non_fk"]),
            -c["beam_rank"],
            c["seq_score"],
        ),
        reverse=True,
    )

    _append_audit(
        {
            "task_id": observation["task"]["id"],
            "mode": "blind_t5",
            "round": round_idx,
            "num_completions": len(interleaved),
            "base_model": _BASE_REPO,
            "base_revision": _BASE_REVISION,
            "base_path": base_dir,
            "adapter_dir": None,
            "device": device,
            "prompt_tokens": prompt_tokens_total,
            "gen_tokens": beam_gen_tokens[0] if beam_gen_tokens else 0,
            "all_beam_gen_tokens": beam_gen_tokens,
            "elapsed_sec": round(elapsed, 3),
            "prompt": prompts_logged[0] if prompts_logged else "",
            "raw_output": raw_beams[0] if raw_beams else "",
            "all_raw_beams": raw_beams,
            "validated_sql": valid_candidates[0]["sql"] if valid_candidates else None,
            "ranked_beams": valid_candidates,
        }
    )
    return valid_candidates


def propose_llm_sql(
    observation: dict[str, Any],
    schema_info: dict[str, Any] | None,
    retrieved_examples: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    use_lora: bool = False,
    max_new_tokens: int = 256,
) -> str | None:
    beams = propose_llm_beams(
        observation=observation,
        schema_info=schema_info,
        retrieved_examples=retrieved_examples,
        candidates=candidates,
        use_lora=False,
        num_beams=3,
        max_new_tokens=max_new_tokens,
        round_idx=1,
    )
    return beams[0]["sql"] if beams else None
