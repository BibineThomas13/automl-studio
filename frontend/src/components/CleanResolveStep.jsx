import { useEffect, useMemo, useRef, useState } from "react";

const METHOD_META = {
  format_normalization: {
    label: "Format",
    className: "bg-sky-50 text-sky-700 border-sky-200",
  },
  synonym: {
    label: "Synonym",
    className: "bg-violet-50 text-violet-700 border-violet-200",
  },
  fuzzy: {
    label: "Fuzzy",
    className: "bg-amber-50 text-amber-700 border-amber-200",
  },
};

function getSavedApplyResult(dataset) {
  const summary = dataset?.profile_json?.cleaning_summary;
  if (!summary) return null;
  return {
    status: "cleaned",
    dataset_id: dataset?.id || dataset?.dataset_id,
    cleaned_storage_path:
      dataset?.cleaned_storage_path ||
      dataset?.profile_json?.cleaned_storage_path ||
      null,
    cleaned_storage_url:
      dataset?.cleaned_storage_url ||
      dataset?.profile_json?.cleaned_storage_url ||
      null,
    audit_log: summary,
  };
}

function buildDefaultApproved(previewData) {
  const map = {};
  for (const colProposal of previewData?.columns || []) {
    const colMap = {};
    for (const cluster of colProposal.clusters || []) {
      for (const variant of cluster.variants || []) {
        colMap[variant.raw] = true;
      }
    }
    map[colProposal.column] = colMap;
  }
  return map;
}

function computeEstimatedUniqueAfter(colProposal, colApproved) {
  let reduction = 0;
  for (const cluster of colProposal.clusters || []) {
    const checkedCount = (cluster.variants || []).reduce(
      (acc, v) => acc + (colApproved?.[v.raw] ? 1 : 0),
      0
    );
    if (checkedCount === 0) continue;
    // If the canonical label already existed in the column, every merged variant reduces unique count by 1.
    // Otherwise, checked variants collapse into 1 new label, reducing unique count by (checkedCount - 1).
    reduction += cluster.canonical_count > 0 ? checkedCount : checkedCount - 1;
  }
  return Math.max(1, colProposal.unique_before - reduction);
}

export default function CleanResolveStep({
  dataset,
  apiBase = "http://127.0.0.1:8000",
  onBack,
  onComplete,
  onProceedToTrain,
}) {
  const datasetId = dataset?.id || dataset?.dataset_id || null;
  const targetColumn = dataset?.target_column ?? null;
  const excludedColumns =
    dataset?.excluded_columns ?? dataset?.profile_json?.excluded_columns ?? [];

  const [threshold, setThreshold] = useState(80);
  const [includeTarget, setIncludeTarget] = useState(false);
  const [dropNullTarget, setDropNullTarget] = useState(true);

  const [customSynonyms, setCustomSynonyms] = useState({});
  const [synonymRaw, setSynonymRaw] = useState("");
  const [synonymCanonical, setSynonymCanonical] = useState("");

  const [preview, setPreview] = useState(null);
  const [approved, setApproved] = useState({});
  const [applyResult, setApplyResult] = useState(() =>
    getSavedApplyResult(dataset)
  );

  const [scanning, setScanning] = useState(false);
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState("");

  const abortRef = useRef(null);

  const runPreview = async (opts = {}) => {
    if (!datasetId) return;
    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setScanning(true);
    setError("");

    try {
      const response = await fetch(
        `${apiBase}/api/datasets/${datasetId}/resolve-preview`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: controller.signal,
          body: JSON.stringify({
            threshold: Number(opts.threshold ?? threshold),
            custom_synonyms: opts.customSynonyms ?? customSynonyms,
            include_target: Boolean(opts.includeTarget ?? includeTarget),
          }),
        }
      );

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data?.detail || `Preview failed (${response.status})`);
      }

      setPreview(data);
      setApproved(buildDefaultApproved(data));
    } catch (err) {
      if (err.name === "AbortError") return;
      setError(err.message || "Failed to scan for entity duplicates.");
    } finally {
      if (abortRef.current === controller) {
        setScanning(false);
      }
    }
  };

  // Reset local state and auto-scan whenever the active dataset changes
  useEffect(() => {
    setError("");
    setCustomSynonyms({});
    setSynonymRaw("");
    setSynonymCanonical("");
    setPreview(null);
    setApproved({});
    setApplyResult(getSavedApplyResult(dataset));

    if (datasetId) {
      runPreview({ threshold: 80, customSynonyms: {}, includeTarget: false });
      setThreshold(80);
      setIncludeTarget(false);
    }

    return () => {
      if (abortRef.current) abortRef.current.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId]);

  const { approvedCount, totalProposalCount, affectedRowCount } = useMemo(() => {
    let checked = 0;
    let total = 0;
    let rows = 0;
    for (const colProposal of preview?.columns || []) {
      const colMap = approved[colProposal.column] || {};
      for (const cluster of colProposal.clusters || []) {
        for (const variant of cluster.variants || []) {
          total += 1;
          if (colMap[variant.raw]) {
            checked += 1;
            rows += variant.count;
          }
        }
      }
    }
    return {
      approvedCount: checked,
      totalProposalCount: total,
      affectedRowCount: rows,
    };
  }, [preview, approved]);

  const handleToggleVariant = (column, rawValue) => {
    setApproved((prev) => ({
      ...prev,
      [column]: {
        ...(prev[column] || {}),
        [rawValue]: !prev[column]?.[rawValue],
      },
    }));
  };

  const handleSetAll = (checked) => {
    const next = {};
    for (const colProposal of preview?.columns || []) {
      const colMap = {};
      for (const cluster of colProposal.clusters || []) {
        for (const variant of cluster.variants || []) {
          colMap[variant.raw] = checked;
        }
      }
      next[colProposal.column] = colMap;
    }
    setApproved(next);
  };

  const handleSetColumnAll = (colProposal, checked) => {
    const colMap = {};
    for (const cluster of colProposal.clusters || []) {
      for (const variant of cluster.variants || []) {
        colMap[variant.raw] = checked;
      }
    }
    setApproved((prev) => ({ ...prev, [colProposal.column]: colMap }));
  };

  const handleAddSynonym = (e) => {
    e.preventDefault();
    const raw = synonymRaw.trim();
    const canonical = synonymCanonical.trim();
    if (!raw || !canonical || raw === canonical) return;

    const updated = { ...customSynonyms, [raw]: canonical };
    setCustomSynonyms(updated);
    setSynonymRaw("");
    setSynonymCanonical("");
    runPreview({ customSynonyms: updated });
  };

  const handleRemoveSynonym = (rawKey) => {
    const updated = { ...customSynonyms };
    delete updated[rawKey];
    setCustomSynonyms(updated);
    runPreview({ customSynonyms: updated });
  };

  const handleApply = async () => {
    if (!datasetId) return;
    setApplying(true);
    setError("");

    const mappings = {};
    for (const colProposal of preview?.columns || []) {
      const colMap = approved[colProposal.column] || {};
      const selected = {};
      for (const cluster of colProposal.clusters || []) {
        for (const variant of cluster.variants || []) {
          if (colMap[variant.raw] && variant.raw !== cluster.canonical) {
            selected[variant.raw] = cluster.canonical;
          }
        }
      }
      if (Object.keys(selected).length > 0) {
        mappings[colProposal.column] = selected;
      }
    }

    try {
      const response = await fetch(
        `${apiBase}/api/datasets/${datasetId}/resolve-apply`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mappings,
            drop_null_target: dropNullTarget,
          }),
        }
      );

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data?.detail || `Apply failed (${response.status})`);
      }

      setApplyResult(data);
      if (onComplete) onComplete(data);
    } catch (err) {
      setError(err.message || "Failed to apply cleaning and entity resolution.");
    } finally {
      setApplying(false);
    }
  };

  if (!datasetId) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center">
        <p className="text-base font-semibold text-slate-800">
          No dataset selected
        </p>
        <p className="mt-1 text-sm text-slate-500">
          Profile and configure a CSV in Step 1 before running entity resolution.
        </p>
        {onBack && (
          <button
            type="button"
            onClick={onBack}
            className="mt-5 rounded-xl border border-slate-200 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            Back to 1. Profile &amp; Configure
          </button>
        )}
      </div>
    );
  }

  const auditLog = applyResult?.audit_log;
  const previewRows = auditLog?.preview || [];
  const previewHeaders = previewRows.length > 0 ? Object.keys(previewRows[0]) : [];
  const aliasEntries = Object.entries(customSynonyms);

  return (
    <div className="space-y-5">
      {/* Header & Configuration Summary */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Clean &amp; Resolve Entities
            </h2>
            <p className="mt-0.5 text-sm text-slate-500">
              Dataset:{" "}
              <span className="font-medium text-slate-700">
                {dataset.filename}
              </span>
              {" · "}
              Target:{" "}
              <span className="rounded bg-blue-50 px-1.5 py-0.5 font-mono text-xs text-blue-700">
                {targetColumn || "None set"}
              </span>
              {excludedColumns.length > 0 && (
                <>
                  {" · "}
                  Excluding:{" "}
                  <span className="font-mono text-xs text-slate-600">
                    {excludedColumns.join(", ")}
                  </span>
                </>
              )}
            </p>
          </div>
          {onBack && (
            <button
              type="button"
              onClick={onBack}
              className="rounded-xl border border-slate-200 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-600 transition hover:bg-slate-50"
            >
              ← Edit Step 1 Config
            </button>
          )}
        </div>

        {!targetColumn && (
          <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-800">
            No target column is saved for this dataset yet. You can still scan
            and standardize text columns, though setting a target in Step 1 is
            recommended so null-target rows can be dropped.
          </div>
        )}

        {/* Controls Grid */}
        <div className="mt-5 grid gap-4 border-t border-slate-100 pt-5 lg:grid-cols-12">
          {/* Threshold Slider */}
          <div className="lg:col-span-5">
            <div className="flex items-center justify-between text-sm">
              <label
                htmlFor="fuzzy-threshold"
                className="font-medium text-slate-700"
              >
                RapidFuzz Similarity Threshold
              </label>
              <span className="rounded-full bg-blue-50 px-2.5 py-0.5 font-mono text-xs font-semibold text-blue-700">
                {threshold}%
              </span>
            </div>
            <input
              id="fuzzy-threshold"
              type="range"
              min={50}
              max={100}
              step={1}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-blue-600"
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>50% (Aggressive)</span>
              <span>80% (Balanced)</span>
              <span>100% (Exact)</span>
            </div>
          </div>

          {/* Toggles */}
          <div className="flex flex-col justify-center gap-2 lg:col-span-4">
            <label className="flex cursor-pointer items-center gap-2 text-sm text-slate-700">
              <input
                type="checkbox"
                checked={dropNullTarget}
                onChange={(e) => setDropNullTarget(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-blue-600 accent-blue-600"
              />
              Drop rows with missing target
            </label>
            <label className="flex cursor-pointer items-center gap-2 text-sm text-slate-700">
              <input
                type="checkbox"
                checked={includeTarget}
                onChange={(e) => setIncludeTarget(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-blue-600 accent-blue-600"
              />
              Include target column in entity scan
            </label>
          </div>

          {/* Scan Button */}
          <div className="flex items-center lg:col-span-3 lg:justify-end">
            <button
              type="button"
              onClick={() => runPreview()}
              disabled={scanning || applying}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60 lg:w-auto"
            >
              {scanning ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />
                  Scanning...
                </>
              ) : (
                <>
                  <svg
                    className="h-4 w-4"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                  >
                    <circle cx="11" cy="11" r="7" />
                    <path d="m20 20-3.5-3.5" strokeLinecap="round" />
                  </svg>
                  Scan for Entities
                </>
              )}
            </button>
          </div>
        </div>

        {/* Custom Synonym Form */}
        <form
          onSubmit={handleAddSynonym}
          className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4"
        >
          <span className="mr-1 text-xs font-medium text-slate-500">
            Custom Synonym Rule:
          </span>
          <input
            type="text"
            value={synonymRaw}
            onChange={(e) => setSynonymRaw(e.target.value)}
            placeholder="Raw alias (e.g. NYC)"
            className="w-40 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none"
          />
          <span className="text-xs text-slate-400">→</span>
          <input
            type="text"
            value={synonymCanonical}
            onChange={(e) => setSynonymCanonical(e.target.value)}
            placeholder="Canonical (e.g. New York)"
            className="w-44 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!synonymRaw.trim() || !synonymCanonical.trim() || scanning}
            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
          >
            + Add Rule
          </button>

          {aliasEntries.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pl-1">
              {aliasEntries.map(([rawKey, canon]) => (
                <span
                  key={rawKey}
                  className="inline-flex items-center gap-1 rounded-full border border-violet-200 bg-violet-50 px-2.5 py-0.5 text-xs text-violet-700"
                >
                  {rawKey} → {canon}
                  <button
                    type="button"
                    aria-label={`Remove alias ${rawKey}`}
                    onClick={() => handleRemoveSynonym(rawKey)}
                    className="ml-0.5 font-bold text-violet-500 hover:text-violet-800"
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          )}
        </form>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* KPI Preview Strip */}
      {preview && (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <p className="text-xs font-medium text-slate-500">Rows</p>
            <p className="mt-1 text-lg font-semibold text-slate-900">
              {preview.rows_before}{" "}
              <span className="text-slate-400">→</span>{" "}
              {dropNullTarget
                ? preview.rows_after_target_drop
                : preview.rows_before}
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              {dropNullTarget
                ? `${preview.rows_dropped_null_target} null-target dropped`
                : "Null-target drop disabled"}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <p className="text-xs font-medium text-slate-500">Columns</p>
            <p className="mt-1 text-lg font-semibold text-slate-900">
              {preview.cols_before} <span className="text-slate-400">→</span>{" "}
              {preview.cols_after_exclusions}
            </p>
            <p className="mt-0.5 truncate text-xs text-slate-500">
              {preview.dropped_columns?.length > 0
                ? `Drop: ${preview.dropped_columns.join(", ")}`
                : "No columns excluded"}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <p className="text-xs font-medium text-slate-500">
              Whitespace Trimmed
            </p>
            <p className="mt-1 text-lg font-semibold text-slate-900">
              {preview.whitespace_trimmed_cells}
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              String cells cleaned
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <p className="text-xs font-medium text-slate-500">
              Approved Merges
            </p>
            <p className="mt-1 text-lg font-semibold text-blue-700">
              {approvedCount}{" "}
              <span className="text-sm font-normal text-slate-400">
                / {totalProposalCount}
              </span>
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              {affectedRowCount} row(s) affected
            </p>
          </div>
        </div>
      )}

      {/* Proposed Merge Cluster Cards */}
      {preview && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Proposed Entity Merges
              </h3>
              <p className="text-xs text-slate-500">
                Review and uncheck any merge you want to keep separate before
                applying.
              </p>
            </div>
            {totalProposalCount > 0 && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleSetAll(true)}
                  className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  Select All
                </button>
                <button
                  type="button"
                  onClick={() => handleSetAll(false)}
                  className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  Clear All
                </button>
              </div>
            )}
          </div>

          {preview.columns?.length === 0 ? (
            <div className="mt-4 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-5 text-center">
              <p className="text-sm font-medium text-emerald-800">
                No inconsistent categorical variants detected at {preview.threshold}%.
              </p>
              <p className="mt-1 text-xs text-emerald-700">
                You can lower the threshold slider, add custom synonym rules, or
                apply directly to save the cleaned CSV with exclusions and
                whitespace trimming.
              </p>
            </div>
          ) : (
            <div className="mt-4 space-y-4">
              {preview.columns.map((colProposal) => {
                const colMap = approved[colProposal.column] || {};
                const estimatedUniqueAfter = computeEstimatedUniqueAfter(
                  colProposal,
                  colMap
                );
                return (
                  <div
                    key={colProposal.column}
                    className="overflow-hidden rounded-xl border border-slate-200"
                  >
                    {/* Column Header */}
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50 px-4 py-2.5">
                      <div className="flex items-center gap-2.5">
                        <span className="rounded bg-white px-2 py-0.5 font-mono text-xs font-semibold text-slate-800 shadow-2xs ring-1 ring-slate-200">
                          {colProposal.column}
                        </span>
                        <span className="text-xs text-slate-600">
                          Unique values:{" "}
                          <strong className="text-slate-800">
                            {colProposal.unique_before}
                          </strong>{" "}
                          →{" "}
                          <strong className="text-blue-700">
                            {estimatedUniqueAfter}
                          </strong>
                        </span>
                      </div>
                      <div className="flex items-center gap-2 text-xs">
                        <button
                          type="button"
                          onClick={() => handleSetColumnAll(colProposal, true)}
                          className="font-medium text-blue-600 hover:underline"
                        >
                          All
                        </button>
                        <span className="text-slate-300">|</span>
                        <button
                          type="button"
                          onClick={() => handleSetColumnAll(colProposal, false)}
                          className="font-medium text-slate-500 hover:underline"
                        >
                          None
                        </button>
                      </div>
                    </div>

                    {/* Clusters */}
                    <div className="divide-y divide-slate-100">
                      {colProposal.clusters.map((cluster) => (
                        <div
                          key={`${colProposal.column}::${cluster.canonical}`}
                          className="p-4"
                        >
                          <div className="mb-2 flex items-center gap-2 text-xs text-slate-500">
                            <span>Canonical target:</span>
                            <span className="rounded-md bg-blue-50 px-2 py-0.5 font-semibold text-blue-700">
                              {cluster.canonical}
                            </span>
                            <span className="text-slate-400">
                              ({cluster.canonical_count} existing{" "}
                              {cluster.canonical_count === 1 ? "row" : "rows"})
                            </span>
                          </div>

                          <div className="space-y-1.5">
                            {cluster.variants.map((variant) => {
                              const isChecked = Boolean(colMap[variant.raw]);
                              const meta = METHOD_META[variant.method] || {
                                label: variant.method,
                                className:
                                  "bg-slate-50 text-slate-600 border-slate-200",
                              };
                              return (
                                <label
                                  key={`${colProposal.column}::${cluster.canonical}::${variant.raw}`}
                                  className={`flex cursor-pointer flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-sm transition ${
                                    isChecked
                                      ? "border-blue-200 bg-blue-50/40"
                                      : "border-slate-200 bg-white opacity-70"
                                  }`}
                                >
                                  <div className="flex items-center gap-2.5">
                                    <input
                                      type="checkbox"
                                      checked={isChecked}
                                      onChange={() =>
                                        handleToggleVariant(
                                          colProposal.column,
                                          variant.raw
                                        )
                                      }
                                      className="h-4 w-4 rounded border-slate-300 text-blue-600 accent-blue-600"
                                    />
                                    <span className="font-mono text-xs text-slate-800">
                                      &ldquo;{variant.raw}&rdquo;
                                    </span>
                                    <span className="text-slate-400">→</span>
                                    <span className="text-xs font-medium text-blue-700">
                                      &ldquo;{cluster.canonical}&rdquo;
                                    </span>
                                  </div>

                                  <div className="flex items-center gap-2">
                                    <span className="text-xs text-slate-500">
                                      {variant.count}{" "}
                                      {variant.count === 1 ? "row" : "rows"}
                                    </span>
                                    <span
                                      className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${meta.className}`}
                                    >
                                      {meta.label}
                                      {variant.method === "fuzzy"
                                        ? ` · ${variant.score}%`
                                        : ""}
                                    </span>
                                  </div>
                                </label>
                              );
                            })}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Apply Bar */}
          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
            <p className="text-xs text-slate-500">
              Saves cleaned CSV to Supabase Storage (
              <span className="font-mono">cleaned_csvs</span>) and logs audit
              stats to PostgreSQL.
            </p>
            <button
              type="button"
              onClick={handleApply}
              disabled={applying || scanning}
              className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {applying ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />
                  Applying &amp; Uploading...
                </>
              ) : (
                `Apply Cleaning & Resolve${
                  approvedCount > 0 ? ` (${approvedCount})` : ""
                }`
              )}
            </button>
          </div>
        </div>
      )}

      {/* Post-Apply Audit Log & Cleaned Preview */}
      {auditLog && (
        <div className="rounded-2xl border border-emerald-200 bg-white p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-emerald-100 text-xs font-bold text-emerald-700">
                  ✓
                </span>
                <h3 className="text-base font-semibold text-slate-900">
                  Cleaned Dataset Saved
                </h3>
              </div>
              <p className="mt-1 text-xs text-slate-500">
                {applyResult.cleaned_storage_path
                  ? `Stored as ${applyResult.cleaned_storage_path}`
                  : "Audit log loaded from saved dataset record."}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {applyResult.cleaned_storage_url && (
                <a
                  href={applyResult.cleaned_storage_url}
                  target="_blank"
                  rel="noreferrer"
                  className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Download Cleaned CSV
                </a>
              )}
              {onProceedToTrain && (
                <button
                  type="button"
                  onClick={onProceedToTrain}
                  className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
                >
                  Continue to 3. Train &amp; Benchmark →
                </button>
              )}
            </div>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Rows</p>
              <p className="text-sm font-semibold text-slate-900">
                {auditLog.rows_before} → {auditLog.rows_after}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Columns</p>
              <p className="text-sm font-semibold text-slate-900">
                {auditLog.cols_before} → {auditLog.cols_after}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Null Target Dropped</p>
              <p className="text-sm font-semibold text-slate-900">
                {auditLog.rows_dropped_null_target}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Cells Standardized</p>
              <p className="text-sm font-semibold text-blue-700">
                {auditLog.cells_standardized}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Whitespace Trimmed</p>
              <p className="text-sm font-semibold text-slate-900">
                {auditLog.whitespace_trimmed_cells}
              </p>
            </div>
          </div>

          {auditLog.columns_resolved?.length > 0 && (
            <div className="mt-4 flex flex-wrap gap-2">
              {auditLog.columns_resolved.map((colInfo) => (
                <span
                  key={colInfo.column}
                  className="rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs text-emerald-800"
                >
                  <strong className="font-mono">{colInfo.column}</strong>:{" "}
                  {colInfo.unique_before} → {colInfo.unique_after} unique ·{" "}
                  {colInfo.cells_standardized} cells merged
                </span>
              ))}
            </div>
          )}

          {previewRows.length > 0 && (
            <div className="mt-4 overflow-x-auto rounded-xl border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    {previewHeaders.map((header) => (
                      <th
                        key={header}
                        className="whitespace-nowrap px-3 py-2 font-mono font-semibold"
                      >
                        {header}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white text-slate-700">
                  {previewRows.map((row, idx) => (
                    <tr key={idx}>
                      {previewHeaders.map((header) => (
                        <td
                          key={header}
                          className="whitespace-nowrap px-3 py-2"
                        >
                          {String(row[header])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}