import re
from typing import Any
import pandas as pd
from rapidfuzz import fuzz, process, utils

# Stage 1A: Unambiguous semantic synonyms (safe even if the canonical value isn't in the column yet)
UNAMBIGUOUS_SYNONYMS: dict[str, str] = {
    "bharat": "India",
    "hindustan": "India",
    "united states": "USA",
    "united states of america": "USA",
    "u s a": "USA",
    "usa": "USA",
    "america": "USA",
    "united kingdom": "UK",
    "great britain": "UK",
    "britain": "UK",
    "united arab emirates": "UAE",
    "bombay": "Mumbai",
    "bangalore": "Bengaluru",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "cochin": "Kochi",
    "trivandrum": "Thiruvananthapuram",
    "bharat": "India",
    "bharath": "India",
    "hindustan": "India",
}

# Stage 1B: Short/contextual abbreviations (only proposed when the canonical value
# already appears in the same column, avoiding false merges on clean ISO-code columns)
CONTEXTUAL_ALIASES: dict[str, str] = {
    "ind": "India",
    "in": "India",
    "us": "USA",
    "uk": "UK",
    "uae": "UAE",
    "blr": "Bengaluru",
    "m": "Male",
    "f": "Female",
    "y": "Yes",
    "n": "No",
    "t": "True",
}


def _norm_space(val: str) -> str:
    """Lowercase and collapse punctuation/spaces into single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", val.lower()).strip()


def _norm_alnum(val: str) -> str:
    """Lowercase alphanumeric-only key (e.g., 'U.S.A.' -> 'usa', 'New-York' -> 'newyork')."""
    return re.sub(r"[^a-z0-9]", "", val.lower())


def _clean_whitespace_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Strip leading/trailing spaces on string cells; convert empty strings to NA."""
    trimmed_count = 0

    def _clean(val: Any) -> Any:
        nonlocal trimmed_count
        if pd.isna(val):
            return val
        s = str(val)
        stripped = s.strip()
        if stripped != s:
            trimmed_count += 1
        return pd.NA if stripped == "" else stripped

    return series.map(_clean), trimmed_count


def _safe_preview(df: pd.DataFrame, rows: int = 5) -> list[dict[str, Any]]:
    """Return a JSON-safe preview without mutating dtypes."""
    head = df.head(rows).astype(object)
    head = head.where(pd.notna(head), "NULL")
    return head.to_dict(orient="records")


def _prepare_dataframe(
    df: pd.DataFrame,
    target_column: str | None,
    excluded_columns: list[str],
    drop_null_target: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply Module 2 structural hygiene: drop excluded columns & null-target rows."""
    working = df.copy()
    rows_before, cols_before = working.shape

    # Never accidentally drop the target column even if it appears in excluded_columns
    cols_to_drop = [
        c for c in excluded_columns if c in working.columns and c != target_column
    ]
    if cols_to_drop:
        working = working.drop(columns=cols_to_drop)

    rows_dropped_null_target = 0
    if drop_null_target and target_column and target_column in working.columns:
        if not pd.api.types.is_numeric_dtype(working[target_column]):
            working[target_column], _ = _clean_whitespace_series(working[target_column])
        before_drop = len(working)
        working = working.dropna(subset=[target_column])
        rows_dropped_null_target = before_drop - len(working)

    whitespace_trimmed_cells = 0
    for col in working.columns:
        if not pd.api.types.is_numeric_dtype(working[col]):
            working[col], trimmed = _clean_whitespace_series(working[col])
            whitespace_trimmed_cells += trimmed

    stats = {
        "rows_before": int(rows_before),
        "cols_before": int(cols_before),
        "rows_after_target_drop": int(len(working)),
        "cols_after_exclusions": int(working.shape[1]),
        "dropped_columns": cols_to_drop,
        "rows_dropped_null_target": int(rows_dropped_null_target),
        "whitespace_trimmed_cells": int(whitespace_trimmed_cells),
    }
    return working, stats


def preview_entity_resolution(
    df: pd.DataFrame,
    target_column: str | None = None,
    excluded_columns: list[str] | None = None,
    threshold: float = 80.0,
    custom_synonyms: dict[str, str] | None = None,
    include_target: bool = False,
) -> dict[str, Any]:
    """
    Scan categorical columns and propose canonical entity merges without
    modifying stored files.
    """
    excluded_columns = excluded_columns or []
    working, prep_stats = _prepare_dataframe(
        df, target_column, excluded_columns, drop_null_target=True
    )

    unambiguous_map = dict(UNAMBIGUOUS_SYNONYMS)
    if custom_synonyms:
        for raw_alias, canonical in custom_synonyms.items():
            unambiguous_map[_norm_space(raw_alias)] = canonical.strip()

    column_proposals: list[dict[str, Any]] = []
    total_proposals = 0
    total_affected_rows = 0

    for col in working.columns:
        if col == target_column and not include_target:
            continue
        if pd.api.types.is_numeric_dtype(working[col]):
            continue

        non_null = working[col].dropna().astype(str)
        if non_null.empty:
            continue

        counts = non_null.value_counts()
        unique_values = list(counts.index)
        unique_before = len(unique_values)

        if unique_before <= 1:
            continue

        # Skip high-cardinality free-text columns on larger datasets (e.g. names/emails)
        if unique_before > 50 and (unique_before / len(non_null)) > 0.8:
            continue

        sorted_vals = sorted(
            unique_values,
            key=lambda v: (-int(counts[v]), -len(v), v.lower()),
        )

        present_alnum = {_norm_alnum(v): v for v in sorted_vals}
        present_space = {_norm_space(v): v for v in sorted_vals}

        clusters: dict[str, list[dict[str, Any]]] = {}
        canonicals: list[str] = []
        canonical_by_alnum: dict[str, str] = {}

        def _ensure_canonical(label: str) -> str:
            alnum = _norm_alnum(label)
            if alnum in canonical_by_alnum:
                return canonical_by_alnum[alnum]
            chosen = (
                label if label != label.lower() else present_alnum.get(alnum, label)
            )
            canonicals.append(chosen)
            canonical_by_alnum[alnum] = chosen
            clusters.setdefault(chosen, [])
            return chosen

        for val in sorted_vals:
            space_key = _norm_space(val)
            alnum_key = _norm_alnum(val)
            row_cnt = int(counts[val])

            # 1. Exact case/punctuation match to an existing canonical
            if alnum_key in canonical_by_alnum:
                target_canon = canonical_by_alnum[alnum_key]
                if val != target_canon:
                    clusters[target_canon].append({
                        "raw": val,
                        "count": row_cnt,
                        "score": 100.0,
                        "method": "format_normalization",
                    })
                continue

            # 2. Unambiguous semantic synonym
            if space_key in unambiguous_map:
                mapped_canon = _ensure_canonical(unambiguous_map[space_key])
                if val != mapped_canon:
                    clusters[mapped_canon].append({
                        "raw": val,
                        "count": row_cnt,
                        "score": 100.0,
                        "method": "synonym",
                    })
                continue

            # 3. Contextual abbreviation
            if alnum_key in CONTEXTUAL_ALIASES:
                candidate_canon = CONTEXTUAL_ALIASES[alnum_key]
                cand_alnum = _norm_alnum(candidate_canon)
                has_full_form = (
                    cand_alnum in canonical_by_alnum
                    or cand_alnum in present_alnum
                    or any(
                        unambiguous_map.get(k) == candidate_canon
                        for k in present_space
                    )
                )
                if has_full_form:
                    mapped_canon = _ensure_canonical(candidate_canon)
                    if val != mapped_canon:
                        clusters[mapped_canon].append({
                            "raw": val,
                            "count": row_cnt,
                            "score": 100.0,
                            "method": "synonym",
                        })
                    continue

            # 4. RapidFuzz similarity against existing canonicals
            if canonicals and len(alnum_key) >= 3:
                match = process.extractOne(
                    val,
                    canonicals,
                    scorer=fuzz.ratio,
                    processor=utils.default_process,
                    score_cutoff=threshold,
                )
                if match is not None:
                    best_canon, score, _ = match
                    if val != best_canon:
                        clusters[best_canon].append({
                            "raw": val,
                            "count": row_cnt,
                            "score": round(float(score), 1),
                            "method": "fuzzy",
                        })
                    continue

            _ensure_canonical(val)

        active_clusters = []
        for canon, variants in clusters.items():
            if not variants:
                continue
            total_proposals += len(variants)
            total_affected_rows += sum(v["count"] for v in variants)
            active_clusters.append({
                "canonical": canon,
                "canonical_count": int(counts.get(canon, 0)),
                "variants": variants,
            })

        if active_clusters:
            remaining_uniques = set(unique_values)
            for cl in active_clusters:
                for v in cl["variants"]:
                    remaining_uniques.discard(v["raw"])
                remaining_uniques.add(cl["canonical"])

            column_proposals.append({
                "column": col,
                "unique_before": unique_before,
                "unique_after": len(remaining_uniques),
                "clusters": active_clusters,
            })

    return {
        **prep_stats,
        "target_column": target_column,
        "threshold": threshold,
        "total_proposals": total_proposals,
        "total_affected_rows": total_affected_rows,
        "columns": column_proposals,
    }


def apply_entity_resolution(
    df: pd.DataFrame,
    target_column: str | None = None,
    excluded_columns: list[str] | None = None,
    mappings: dict[str, dict[str, str]] | None = None,
    drop_null_target: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply structural drops and user-approved entity resolution mappings,
    returning the cleaned DataFrame and a structured audit log.
    """
    excluded_columns = excluded_columns or []
    mappings = mappings or {}

    cleaned_df, prep_stats = _prepare_dataframe(
        df, target_column, excluded_columns, drop_null_target=drop_null_target
    )

    cells_standardized = 0
    column_audit: list[dict[str, Any]] = []

    for col, value_map in mappings.items():
        if col not in cleaned_df.columns or not value_map:
            continue

        clean_map = {
            str(raw).strip(): str(canon).strip()
            for raw, canon in value_map.items()
            if str(raw).strip() != str(canon).strip()
        }
        if not clean_map:
            continue

        unique_before = int(cleaned_df[col].nunique(dropna=True))
        changed_in_col = 0

        def _replace(val: Any) -> Any:
            nonlocal changed_in_col
            if pd.isna(val):
                return val
            s = str(val)
            if s in clean_map:
                changed_in_col += 1
                return clean_map[s]
            return val

        cleaned_df[col] = cleaned_df[col].map(_replace)
        unique_after = int(cleaned_df[col].nunique(dropna=True))
        cells_standardized += changed_in_col

        column_audit.append({
            "column": col,
            "unique_before": unique_before,
            "unique_after": unique_after,
            "cells_standardized": changed_in_col,
            "applied_mappings": clean_map,
        })

    audit_log = {
        "rows_before": prep_stats["rows_before"],
        "rows_after": int(len(cleaned_df)),
        "cols_before": prep_stats["cols_before"],
        "cols_after": int(cleaned_df.shape[1]),
        "dropped_columns": prep_stats["dropped_columns"],
        "rows_dropped_null_target": prep_stats["rows_dropped_null_target"],
        "whitespace_trimmed_cells": prep_stats["whitespace_trimmed_cells"],
        "cells_standardized": cells_standardized,
        "columns_resolved": column_audit,
        "preview": _safe_preview(cleaned_df, rows=5),
    }
    return cleaned_df, audit_log