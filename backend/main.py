import io
import os
import time
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from urllib.parse import unquote
from pydantic import BaseModel, Field
from cleaner import apply_entity_resolution, preview_entity_resolution
from supabase import Client, create_client

# 1. Load environment variables from backend/.env
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("Missing SUPABASE_URL or SUPABASE_KEY in backend/.env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

app = FastAPI(title="AutoML Studio - CSV Profiler API")

# 2. Allow React Vite dev server (port 5173) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check():
    return {"status": "ok", "service": "AutoML Studio Backend"}


@app.post("/api/profile")
async def profile_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    row_count, col_count = df.shape
    toxic_columns = []
    column_profiles = []

    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct = round((null_count / row_count) * 100, 1) if row_count > 0 else 0.0
        unique_count = int(df[col].nunique(dropna=True))
        dtype_str = str(df[col].dtype)
        inferred_type = (
            "numeric" if pd.api.types.is_numeric_dtype(df[col]) else "categorical"
        )

        reason = None
        if row_count > 0 and unique_count == row_count:
            reason = "100% unique identifier"
        elif unique_count <= 1:
            reason = "zero-variance column"

        if reason:
            toxic_columns.append({"column": col, "reason": reason})

        column_profiles.append({
            "name": col,
            "dtype": dtype_str,
            "inferred_type": inferred_type,
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": unique_count,
            "is_toxic": reason is not None,
            "toxic_reason": reason,
        })

    # Upload raw CSV file to Supabase Storage ('raw_csvs' bucket)
    storage_path = f"{int(time.time())}_{file.filename}"
    supabase.storage.from_("raw_csvs").upload(
        path=storage_path,
        file=raw_bytes,
        file_options={"content-type": "text/csv"},
    )
    raw_url = supabase.storage.from_("raw_csvs").get_public_url(storage_path)

    profile_payload = {
        "filename": file.filename,
        "row_count": row_count,
        "col_count": col_count,
        "toxic_columns": toxic_columns,
        "columns": column_profiles,
        "preview": df.head(5).fillna("NULL").to_dict(orient="records"),
        "raw_storage_url": raw_url,
    }

    # Insert dataset metadata + full profile snapshot into PostgreSQL
    insert_res = (
        supabase.table("datasets")
        .insert({
            "filename": file.filename,
            "row_count": row_count,
            "col_count": col_count,
            "raw_storage_url": raw_url,
            "toxic_columns": toxic_columns,
            "profile_json": profile_payload,
        })
        .execute()
    )

    dataset_record = insert_res.data[0] if insert_res.data else {}

    return {
        "dataset_id": dataset_record.get("id"),
        **profile_payload,
    }


class DatasetConfigUpdate(BaseModel):
    target_column: str | None = None
    excluded_columns: list[str] = []


@app.get("/api/datasets")
def list_datasets():
    res = (
        supabase.table("datasets")
        .select("*")
        .order("created_at", desc=True)
        .limit(20)
        .execute()
    )
    return res.data or []


@app.patch("/api/datasets/{dataset_id}/config")
def update_dataset_config(dataset_id: str, payload: DatasetConfigUpdate):
    try:
        res = (
            supabase.table("datasets")
            .select("id, profile_json")
            .eq("id", dataset_id)
            .execute()
        )
        if not res.data:
            raise HTTPException(status_code=404, detail="Dataset not found")

        profile_json = res.data[0].get("profile_json") or {}
        profile_json["excluded_columns"] = payload.excluded_columns

        supabase.table("datasets").update(
            {
                "target_column": payload.target_column,
                "profile_json": profile_json,
            }
        ).eq("id", dataset_id).execute()

        return {
            "status": "saved",
            "dataset_id": dataset_id,
            "target_column": payload.target_column,
            "excluded_columns": payload.excluded_columns,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str):
    try:
        existing = (
            supabase.table("datasets")
            .select("*")
            .eq("id", dataset_id)
            .execute()
        )
        if not existing.data:
            raise HTTPException(status_code=404, detail="Dataset not found.")

        record = existing.data[0]

        # Best-effort cleanup of associated CSV files from Supabase Storage
        raw_path = _extract_storage_path(
            record.get("raw_storage_path") or record.get("raw_storage_url"),
            "raw_csvs",
        )
        if raw_path:
            try:
                supabase.storage.from_("raw_csvs").remove([raw_path])
            except Exception:
                pass

        cleaned_path = _extract_storage_path(
            record.get("cleaned_storage_path")
            or record.get("cleaned_storage_url")
            or (record.get("profile_json") or {}).get("cleaned_storage_path"),
            "cleaned_csvs",
        )
        if cleaned_path:
            try:
                supabase.storage.from_("cleaned_csvs").remove([cleaned_path])
            except Exception:
                pass

        # Remove child experiment logs (if any) before deleting the dataset record
        try:
            supabase.table("experiment_logs").delete().eq(
                "dataset_id", dataset_id
            ).execute()
        except Exception:
            pass

        deleted = (
            supabase.table("datasets")
            .delete()
            .eq("id", dataset_id)
            .execute()
        )
        if not deleted.data:
            raise HTTPException(
                status_code=403,
                detail="Supabase did not delete the row. Check RLS DELETE policy on 'datasets'.",
            )

        return {"status": "deleted", "dataset_id": dataset_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Delete failed: {e}")

def _extract_storage_path(url_or_path: str | None, bucket: str) -> str | None:
    if not url_or_path:
        return None
    cleaned = url_or_path.split("?", 1)[0]
    for marker in (
        f"/storage/v1/object/public/{bucket}/",
        f"/storage/v1/object/{bucket}/",
    ):
        if marker in cleaned:
            return unquote(cleaned.split(marker, 1)[1])
    return unquote(cleaned.removeprefix(f"{bucket}/").lstrip("/"))


def _load_raw_dataset(dataset_id: str) -> tuple[dict, pd.DataFrame]:
    res = (
        supabase.table("datasets")
        .select("*")
        .eq("id", dataset_id)
        .execute()
    )
    if not res.data:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    record = res.data[0]
    raw_ref = (
        record.get("raw_storage_path")
        or record.get("raw_storage_url")
        or (record.get("profile_json") or {}).get("raw_storage_url")
    )
    storage_path = _extract_storage_path(raw_ref, "raw_csvs")
    if not storage_path:
        raise HTTPException(
            status_code=400,
            detail="Dataset record is missing its raw CSV storage path.",
        )

    raw_bytes = supabase.storage.from_("raw_csvs").download(storage_path)
    df = pd.read_csv(io.BytesIO(raw_bytes))
    return record, df


class ResolvePreviewRequest(BaseModel):
    threshold: float = Field(default=80.0, ge=50.0, le=100.0)
    custom_synonyms: dict[str, str] = Field(default_factory=dict)
    include_target: bool = False


class ResolveApplyRequest(BaseModel):
    mappings: dict[str, dict[str, str]] = Field(default_factory=dict)
    drop_null_target: bool = True


@app.post("/api/datasets/{dataset_id}/resolve-preview")
def resolve_preview(
    dataset_id: str, payload: ResolvePreviewRequest | None = None
):
    try:
        req = payload or ResolvePreviewRequest()
        record, df = _load_raw_dataset(dataset_id)
        profile_json = record.get("profile_json") or {}
        target_column = record.get("target_column")
        excluded_columns = profile_json.get("excluded_columns") or []

        result = preview_entity_resolution(
            df=df,
            target_column=target_column,
            excluded_columns=excluded_columns,
            threshold=req.threshold,
            custom_synonyms=req.custom_synonyms,
            include_target=req.include_target,
        )
        return {"dataset_id": dataset_id, **result}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resolve preview failed: {e}")


@app.post("/api/datasets/{dataset_id}/resolve-apply")
def resolve_apply(dataset_id: str, payload: ResolveApplyRequest):
    try:
        record, df = _load_raw_dataset(dataset_id)
        profile_json = record.get("profile_json") or {}
        target_column = record.get("target_column")
        excluded_columns = profile_json.get("excluded_columns") or []
        filename = record.get("filename") or "dataset.csv"

        cleaned_df, audit_log = apply_entity_resolution(
            df=df,
            target_column=target_column,
            excluded_columns=excluded_columns,
            mappings=payload.mappings,
            drop_null_target=payload.drop_null_target,
        )

        cleaned_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
        cleaned_path = f"{int(time.time())}_cleaned_{filename}"
        supabase.storage.from_("cleaned_csvs").upload(
            path=cleaned_path,
            file=cleaned_bytes,
            file_options={"content-type": "text/csv"},
        )
        cleaned_url = supabase.storage.from_("cleaned_csvs").get_public_url(
            cleaned_path
        )

        profile_json["cleaned_storage_path"] = cleaned_path
        profile_json["cleaned_storage_url"] = cleaned_url
        profile_json["cleaning_summary"] = audit_log

        update_fields: dict = {"profile_json": profile_json}
        if "cleaned_storage_path" in record:
            update_fields["cleaned_storage_path"] = cleaned_path
        if "cleaned_storage_url" in record:
            update_fields["cleaned_storage_url"] = cleaned_url

        supabase.table("datasets").update(update_fields).eq(
            "id", dataset_id
        ).execute()

        return {
            "status": "cleaned",
            "dataset_id": dataset_id,
            "cleaned_storage_path": cleaned_path,
            "cleaned_storage_url": cleaned_url,
            "audit_log": audit_log,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resolve apply failed: {e}")