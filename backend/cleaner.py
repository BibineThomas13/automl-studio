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
    # Example: {"country": {"Indai": "India", "IND": "India", "Bharat": "India"}}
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

        # Upload cleaned CSV to Supabase Storage ('cleaned_csvs' bucket)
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

        # Persist cleaning metadata inside profile_json + any matching top-level columns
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