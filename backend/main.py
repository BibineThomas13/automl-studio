import io
import os
import time
import uuid
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from urllib.parse import unquote
from pydantic import BaseModel, Field
from cleaner import apply_entity_resolution, preview_entity_resolution
from supabase import Client, create_client
from typing import Literal
from preprocessor import (
    apply_outliers_and_preprocessing,
    preview_outliers_and_missing,
    verify_leakage_free_pipeline,
)
from trainer import (
    benchmark_algorithms,
    compare_feature_scaling,
    train_baseline_model,
)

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
        profile_json["entity_resolved_storage_path"] = cleaned_path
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

def _load_dataset_for_preprocessing(
    dataset_id: str, prefer_preprocessed: bool = False
) -> tuple[dict, pd.DataFrame, str]:
    res = (
        supabase.table("datasets")
        .select("*")
        .eq("id", dataset_id)
        .execute()
    )
    if not res.data:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    record = res.data[0]
    pj = record.get("profile_json") or {}

    if prefer_preprocessed:
        ref = (
            pj.get("preprocessed_storage_path")
            or pj.get("entity_resolved_storage_path")
            or record.get("cleaned_storage_path")
            or pj.get("cleaned_storage_path")
            or record.get("cleaned_storage_url")
            or pj.get("cleaned_storage_url")
        )
    else:
        # Always start outlier preview/apply from the Step 2 entity-resolved CSV
        # so changing outlier methods/actions is non-destructive.
        ref = (
            pj.get("entity_resolved_storage_path")
            or record.get("cleaned_storage_path")
            or pj.get("cleaned_storage_path")
            or record.get("cleaned_storage_url")
            or pj.get("cleaned_storage_url")
        )

    cleaned_path = _extract_storage_path(ref, "cleaned_csvs")
    if cleaned_path:
        csv_bytes = supabase.storage.from_("cleaned_csvs").download(cleaned_path)
        return record, pd.read_csv(io.BytesIO(csv_bytes)), "cleaned_csvs"

    # Fallback to raw_csvs if Step 2 hasn't been executed yet
    raw_ref = (
        record.get("raw_storage_path")
        or record.get("raw_storage_url")
        or pj.get("raw_storage_url")
    )
    raw_path = _extract_storage_path(raw_ref, "raw_csvs")
    if not raw_path:
        raise HTTPException(
            status_code=400, detail="Dataset is missing both cleaned and raw CSV paths."
        )

    raw_bytes = supabase.storage.from_("raw_csvs").download(raw_path)
    return record, pd.read_csv(io.BytesIO(raw_bytes)), "raw_csvs"


class OutlierPreviewRequest(BaseModel):
    method: Literal["iqr", "zscore", "isolation_forest"] = "iqr"
    iqr_multiplier: float = Field(default=1.5, ge=0.5, le=5.0)
    zscore_threshold: float = Field(default=3.0, ge=1.0, le=6.0)
    contamination: float | Literal["auto"] = 0.05


class OutlierApplyRequest(OutlierPreviewRequest):
    action: Literal["retain", "winsorize", "drop"] = "winsorize"
    numeric_imputation: Literal["median", "mean", "most_frequent"] = "median"
    categorical_imputation: Literal["most_frequent", "constant"] = "most_frequent"
    categorical_encoding: Literal["onehot", "ordinal"] = "onehot"
    apply_imputation_now: bool = False


class PipelineVerifyRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    scaler: Literal["none", "standard", "minmax"] = "none"


@app.post("/api/datasets/{dataset_id}/outliers-preview")
def outliers_preview(
    dataset_id: str, payload: OutlierPreviewRequest | None = None
):
    try:
        req = payload or OutlierPreviewRequest()
        record, df, source_bucket = _load_dataset_for_preprocessing(
            dataset_id, prefer_preprocessed=False
        )
        pj = record.get("profile_json") or {}
        result = preview_outliers_and_missing(
            df=df,
            target_column=record.get("target_column"),
            excluded_columns=pj.get("excluded_columns") or [],
            method=req.method,
            iqr_multiplier=req.iqr_multiplier,
            zscore_threshold=req.zscore_threshold,
            contamination=req.contamination,
        )
        return {
            "dataset_id": dataset_id,
            "source_bucket": source_bucket,
            **result,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Outlier preview failed: {e}")


@app.post("/api/datasets/{dataset_id}/outliers-apply")
def outliers_apply(dataset_id: str, payload: OutlierApplyRequest):
    try:
        record, df, source_bucket = _load_dataset_for_preprocessing(
            dataset_id, prefer_preprocessed=False
        )
        pj = record.get("profile_json") or {}
        filename = record.get("filename") or "dataset.csv"

        # Preserve the Step 2 baseline path before saving Module 3's preprocessed CSV
        if not pj.get("entity_resolved_storage_path"):
            existing_cleaned = _extract_storage_path(
                record.get("cleaned_storage_path")
                or pj.get("cleaned_storage_path")
                or record.get("cleaned_storage_url")
                or pj.get("cleaned_storage_url"),
                "cleaned_csvs",
            )
            if existing_cleaned:
                pj["entity_resolved_storage_path"] = existing_cleaned

        processed_df, audit_log, prep_config = apply_outliers_and_preprocessing(
            df=df,
            target_column=record.get("target_column"),
            excluded_columns=pj.get("excluded_columns") or [],
            method=payload.method,
            action=payload.action,
            iqr_multiplier=payload.iqr_multiplier,
            zscore_threshold=payload.zscore_threshold,
            contamination=payload.contamination,
            numeric_imputation=payload.numeric_imputation,
            categorical_imputation=payload.categorical_imputation,
            categorical_encoding=payload.categorical_encoding,
            apply_imputation_now=payload.apply_imputation_now,
        )

        out_bytes = processed_df.to_csv(index=False).encode("utf-8")
        out_path = f"{int(time.time())}_preprocessed_{filename}"
        supabase.storage.from_("cleaned_csvs").upload(
            path=out_path,
            file=out_bytes,
            file_options={"content-type": "text/csv"},
        )
        out_url = supabase.storage.from_("cleaned_csvs").get_public_url(out_path)

        pj["preprocessed_storage_path"] = out_path
        pj["preprocessed_storage_url"] = out_url
        pj["outlier_summary"] = audit_log
        pj["preprocessing_config"] = prep_config

        supabase.table("datasets").update({"profile_json": pj}).eq(
            "id", dataset_id
        ).execute()

        return {
            "status": "preprocessed",
            "dataset_id": dataset_id,
            "source_bucket": source_bucket,
            "preprocessed_storage_path": out_path,
            "preprocessed_storage_url": out_url,
            "preprocessing_config": prep_config,
            "audit_log": audit_log,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Outlier apply failed: {e}")


@app.post("/api/datasets/{dataset_id}/pipeline-verify")
def pipeline_verify(
    dataset_id: str, payload: PipelineVerifyRequest | None = None
):
    try:
        req = payload or PipelineVerifyRequest()
        record, df, source_bucket = _load_dataset_for_preprocessing(
            dataset_id, prefer_preprocessed=True
        )
        pj = record.get("profile_json") or {}
        target_column = record.get("target_column")
        if not target_column:
            raise HTTPException(
                status_code=400,
                detail="Set and save a target_column in Step 1 before verifying the pipeline.",
            )

        result = verify_leakage_free_pipeline(
            df=df,
            target_column=target_column,
            excluded_columns=pj.get("excluded_columns") or [],
            preprocessing_config=pj.get("preprocessing_config"),
            test_size=req.test_size,
            scaler=req.scaler,
        )
        return {
            "dataset_id": dataset_id,
            "source_bucket": source_bucket,
            **result,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline verify failed: {e}")


class TrainBaselineRequest(BaseModel):
    algorithm: str | None = None
    scaler: Literal["none", "standard", "minmax"] = "standard"
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    log_to_db: bool = True


@app.post("/api/datasets/{dataset_id}/train")
def train_baseline(
    dataset_id: str, payload: TrainBaselineRequest | None = None
):
    try:
        req = payload or TrainBaselineRequest()
        record, df, source_bucket = _load_dataset_for_preprocessing(
            dataset_id, prefer_preprocessed=True
        )
        pj = record.get("profile_json") or {}
        target_column = record.get("target_column")
        if not target_column:
            raise HTTPException(
                status_code=400,
                detail="Set and save a target_column in Step 1 before training a model.",
            )

        result = train_baseline_model(
            df=df,
            target_column=target_column,
            excluded_columns=pj.get("excluded_columns") or [],
            preprocessing_config=pj.get("preprocessing_config"),
            algorithm=req.algorithm,
            scaler=req.scaler,
            test_size=req.test_size,
        )

        logged_run = False
        logging_warning: str | None = None
        if req.log_to_db:
            try:
                log_row = {
                    "dataset_id": dataset_id,
                    "task_type": result["task_type"],
                    "target_col": target_column,
                    "algorithm": result["algorithm"],
                    "scaler": result["scaler"],
                    "best_params": result["best_params"],
                    "metrics": {
                        **result["metrics"],
                        "primary_metric": result["primary_metric"],
                        "elapsed_ms": result["elapsed_ms"],
                        "train_rows": result["train_rows"],
                        "test_rows": result["test_rows"],
                        "stratified": result["stratified"],
                        "experiment_stage": "baseline_train",
                    },
                    "primary_score": result["primary_score"],
                }
                supabase.table("experiment_logs").insert(log_row).execute()
                logged_run = True
            except Exception as log_exc:
                logging_warning = f"Failed to log experiment run: {log_exc}"

        return {
            "dataset_id": dataset_id,
            "source_bucket": source_bucket,
            **result,
            "logged_run": logged_run,
            "logging_warning": logging_warning,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Baseline training failed: {e}")


@app.get("/api/datasets/{dataset_id}/experiments")
def get_dataset_experiments(
    dataset_id: str, experiment_stage: str | None = None
):
    try:
        try:
            uuid.UUID(dataset_id)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid dataset_id format. Expected a valid UUID.",
            )

        existing = (
            supabase.table("datasets")
            .select("id")
            .eq("id", dataset_id)
            .execute()
        )
        if not existing.data:
            raise HTTPException(status_code=404, detail="Dataset not found.")

        res = (
            supabase.table("experiment_logs")
            .select(
                "id, dataset_id, task_type, target_col, algorithm, scaler, "
                "best_params, metrics, primary_score, created_at"
            )
            .eq("dataset_id", dataset_id)
            .order("created_at", desc=True)
            .execute()
        )
        experiments = res.data or []
        if experiment_stage:
            experiments = [
                row
                for row in experiments
                if (row.get("metrics") or {}).get("experiment_stage")
                == experiment_stage
            ]

        return {
            "dataset_id": dataset_id,
            "count": len(experiments),
            "experiments": experiments,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch experiments: {e}"
        )

class ScalingCompareRequest(BaseModel):
    algorithm: str | None = None
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    log_to_db: bool = True


@app.post("/api/datasets/{dataset_id}/scaling-compare")
def scaling_compare(
    dataset_id: str, payload: ScalingCompareRequest | None = None
):
    try:
        try:
            uuid.UUID(dataset_id)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid dataset_id format. Expected a valid UUID.",
            )

        req = payload or ScalingCompareRequest()
        record, df, source_bucket = _load_dataset_for_preprocessing(
            dataset_id, prefer_preprocessed=True
        )
        pj = record.get("profile_json") or {}
        target_column = record.get("target_column")
        if not target_column:
            raise HTTPException(
                status_code=400,
                detail="Set and save a target_column in Step 1 before running scaling comparison.",
            )

        result = compare_feature_scaling(
            df=df,
            target_column=target_column,
            excluded_columns=pj.get("excluded_columns") or [],
            preprocessing_config=pj.get("preprocessing_config"),
            algorithm=req.algorithm,
            test_size=req.test_size,
        )

        comparison_id = str(uuid.uuid4())
        logged_runs = 0
        logging_warning: str | None = None

        if req.log_to_db:
            try:
                log_rows = [
                    {
                        "dataset_id": dataset_id,
                        "task_type": result["task_type"],
                        "target_col": target_column,
                        "algorithm": result["algorithm"],
                        "scaler": run["scaler"],
                        "best_params": result["best_params"],
                        "metrics": {
                            **run["metrics"],
                            "primary_metric": run["primary_metric"],
                            "elapsed_ms": run["elapsed_ms"],
                            "train_rows": result["train_rows"],
                            "test_rows": result["test_rows"],
                            "stratified": result["stratified"],
                            "delta_vs_none": run["delta_vs_none"],
                            "is_best_scaler": run["is_best"],
                            "comparison_id": comparison_id,
                            "experiment_stage": "scaling_compare",
                        },
                        "primary_score": run["primary_score"],
                    }
                    for run in result["results"]
                ]
                supabase.table("experiment_logs").insert(log_rows).execute()
                logged_runs = len(log_rows)
            except Exception as log_exc:
                logging_warning = f"Failed to log scaling comparison runs: {log_exc}"

        return {
            "dataset_id": dataset_id,
            "source_bucket": source_bucket,
            "comparison_id": comparison_id,
            **result,
            "logged_runs": logged_runs,
            "logging_warning": logging_warning,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Scaling comparison failed: {e}"
        )
class BenchmarkRequest(BaseModel):
    scaler: Literal["none", "standard", "minmax"] = "standard"
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    log_to_db: bool = True


@app.post("/api/datasets/{dataset_id}/benchmark")
def benchmark_dataset_algorithms(
    dataset_id: str, payload: BenchmarkRequest | None = None
):
    try:
        try:
            uuid.UUID(dataset_id)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid dataset_id format. Expected a valid UUID.",
            )

        req = payload or BenchmarkRequest()
        record, df, source_bucket = _load_dataset_for_preprocessing(
            dataset_id, prefer_preprocessed=True
        )
        pj = record.get("profile_json") or {}
        target_column = record.get("target_column")
        if not target_column:
            raise HTTPException(
                status_code=400,
                detail="Set and save a target_column in Step 1 before benchmarking algorithms.",
            )

        result = benchmark_algorithms(
            df=df,
            target_column=target_column,
            excluded_columns=pj.get("excluded_columns") or [],
            preprocessing_config=pj.get("preprocessing_config"),
            scaler=req.scaler,
            test_size=req.test_size,
        )

        benchmark_id = str(uuid.uuid4())
        logged_runs = 0
        logging_warning: str | None = None

        if req.log_to_db:
            try:
                log_rows = [
                    {
                        "dataset_id": dataset_id,
                        "task_type": result["task_type"],
                        "target_col": target_column,
                        "algorithm": run["algorithm"],
                        "scaler": run["scaler"],
                        "best_params": run["best_params"],
                        "metrics": {
                            **run["metrics"],
                            "primary_metric": run["primary_metric"],
                            "elapsed_ms": run["elapsed_ms"],
                            "train_rows": result["train_rows"],
                            "test_rows": result["test_rows"],
                            "stratified": result["stratified"],
                            "rank": run["rank"],
                            "is_best_algorithm": run["is_best"],
                            "benchmark_id": benchmark_id,
                            "experiment_stage": "benchmark",
                        },
                        "primary_score": run["primary_score"],
                    }
                    for run in result["results"]
                ]
                supabase.table("experiment_logs").insert(log_rows).execute()
                logged_runs = len(log_rows)
            except Exception as log_exc:
                logging_warning = f"Failed to log benchmark runs: {log_exc}"

        return {
            "dataset_id": dataset_id,
            "source_bucket": source_bucket,
            "benchmark_id": benchmark_id,
            **result,
            "logged_runs": logged_runs,
            "logging_warning": logging_warning,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Algorithm benchmarking failed: {e}"
        )