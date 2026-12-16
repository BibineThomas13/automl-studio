import io
import os
import time
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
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