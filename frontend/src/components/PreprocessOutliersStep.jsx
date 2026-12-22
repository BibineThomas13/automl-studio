import { useEffect, useState } from "react";

const DEFAULT_API_BASE =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function PreprocessOutliersStep({
  dataset,
  apiBase = DEFAULT_API_BASE,
  onBack,
  onNext,
  onPreprocessComplete,
}) {
  const pj = dataset?.profile_json || {};
  const savedConfig = pj.preprocessing_config || {};
  const savedAudit = pj.outlier_summary || null;
  const excludedColumns = pj.excluded_columns || [];

  // Outlier detection controls
  const [method, setMethod] = useState(savedConfig.outlier_method || "iqr");
  const [action, setAction] = useState(
    savedConfig.outlier_action || "winsorize"
  );
  const [iqrMultiplier, setIqrMultiplier] = useState(
    savedConfig.iqr_multiplier ?? 1.5
  );
  const [zscoreThreshold, setZscoreThreshold] = useState(
    savedConfig.zscore_threshold ?? 3.0
  );
  const [useAutoContamination, setUseAutoContamination] = useState(
    savedConfig.contamination === "auto"
  );
  const [contamination, setContamination] = useState(
    typeof savedConfig.contamination === "number"
      ? savedConfig.contamination
      : 0.05
  );

  // Imputation & encoding controls
  const [numericImputation, setNumericImputation] = useState(
    savedConfig.numeric_imputation || "median"
  );
  const [categoricalImputation, setCategoricalImputation] = useState(
    savedConfig.categorical_imputation || "most_frequent"
  );
  const [categoricalEncoding, setCategoricalEncoding] = useState(
    savedConfig.categorical_encoding || "onehot"
  );
  const [applyImputationNow, setApplyImputationNow] = useState(
    savedConfig.imputation_mode === "eager_dataset_level"
  );

  // Pipeline verification controls
  const [testSize, setTestSize] = useState(0.2);
  const [scaler, setScaler] = useState("standard");

  // API state
  const [preview, setPreview] = useState(null);
  const [auditLog, setAuditLog] = useState(savedAudit);
  const [preprocessedUrl, setPreprocessedUrl] = useState(
    pj.preprocessed_storage_url || null
  );
  const [verifyResult, setVerifyResult] = useState(null);

  const [scanning, setScanning] = useState(false);
  const [applying, setApplying] = useState(false);
  const [verifying, setVerifying] = useState(false);
  const [error, setError] = useState(null);

  // Sync state when switching between datasets in the sidebar
  useEffect(() => {
    const nextPj = dataset?.profile_json || {};
    const cfg = nextPj.preprocessing_config || {};
    setMethod(cfg.outlier_method || "iqr");
    setAction(cfg.outlier_action || "winsorize");
    setIqrMultiplier(cfg.iqr_multiplier ?? 1.5);
    setZscoreThreshold(cfg.zscore_threshold ?? 3.0);
    setUseAutoContamination(cfg.contamination === "auto");
    setContamination(
      typeof cfg.contamination === "number" ? cfg.contamination : 0.05
    );
    setNumericImputation(cfg.numeric_imputation || "median");
    setCategoricalImputation(cfg.categorical_imputation || "most_frequent");
    setCategoricalEncoding(cfg.categorical_encoding || "onehot");
    setApplyImputationNow(cfg.imputation_mode === "eager_dataset_level");
    setAuditLog(nextPj.outlier_summary || null);
    setPreprocessedUrl(nextPj.preprocessed_storage_url || null);
    setPreview(null);
    setVerifyResult(null);
    setError(null);
  }, [dataset?.id]);

  const buildOutlierPayload = () => ({
    method,
    iqr_multiplier: Number(iqrMultiplier),
    zscore_threshold: Number(zscoreThreshold),
    contamination: useAutoContamination ? "auto" : Number(contamination),
  });

  const handleScan = async () => {
    if (!dataset?.id) return;
    setScanning(true);
    setError(null);
    try {
      const res = await fetch(
        `${apiBase}/api/datasets/${dataset.id}/outliers-preview`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildOutlierPayload()),
        }
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Outlier scan failed.");
      setPreview(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setScanning(false);
    }
  };

  const handleApply = async () => {
    if (!dataset?.id) return;
    setApplying(true);
    setError(null);
    try {
      const res = await fetch(
        `${apiBase}/api/datasets/${dataset.id}/outliers-apply`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ...buildOutlierPayload(),
            action,
            numeric_imputation: numericImputation,
            categorical_imputation: categoricalImputation,
            categorical_encoding: categoricalEncoding,
            apply_imputation_now: applyImputationNow,
          }),
        }
      );
      const data = await res.json();
      if (!res.ok)
        throw new Error(data.detail || "Failed to apply preprocessing.");

      setAuditLog(data.audit_log);
      setPreprocessedUrl(data.preprocessed_storage_url);
      setVerifyResult(null);
      if (onPreprocessComplete) {
        await onPreprocessComplete(data);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setApplying(false);
    }
  };

  const handleVerifyPipeline = async () => {
    if (!dataset?.id) return;
    setVerifying(true);
    setError(null);
    try {
      const res = await fetch(
        `${apiBase}/api/datasets/${dataset.id}/pipeline-verify`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            test_size: Number(testSize),
            scaler,
          }),
        }
      );
      const data = await res.json();
      if (!res.ok)
        throw new Error(data.detail || "Pipeline verification failed.");
      setVerifyResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setVerifying(false);
    }
  };

  const previewRows = auditLog?.preview || [];
  const previewCols = previewRows.length > 0 ? Object.keys(previewRows[0]) : [];

  return (
    <div className="space-y-6">
      {/* Header & Outlier Scan Controls */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-xl font-bold text-slate-900">
              Outliers &amp; Leakage-Free Preprocessing
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Dataset:{" "}
              <span className="font-semibold text-slate-800">
                {dataset?.filename}
              </span>{" "}
              · Target:{" "}
              <span className="rounded bg-blue-50 px-2 py-0.5 font-mono text-xs font-medium text-blue-700">
                {dataset?.target_column || "Not set"}
              </span>
              {excludedColumns.length > 0 && (
                <>
                  {" "}
                  · Excluding:{" "}
                  <span className="font-mono text-xs text-slate-700">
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
              className="rounded-xl border border-slate-200 px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              ← Back to Clean &amp; Resolve
            </button>
          )}
        </div>

        {/* Detection Method & Parameter Controls */}
        <div className="mt-5 grid gap-5 md:grid-cols-3">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
              Outlier Detection Method
            </label>
            <div className="mt-2 grid grid-cols-3 gap-1.5">
              {[
                { id: "iqr", label: "IQR" },
                { id: "zscore", label: "Z-Score" },
                { id: "isolation_forest", label: "IsoForest" },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setMethod(opt.id)}
                  className={`rounded-lg border px-2.5 py-2 text-xs font-semibold transition ${
                    method === opt.id
                      ? "border-blue-600 bg-blue-50 text-blue-700"
                      : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Method-specific sensitivity */}
          <div>
            {method === "iqr" && (
              <>
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    IQR Multiplier
                  </label>
                  <span className="rounded bg-blue-50 px-2 py-0.5 text-xs font-bold text-blue-700">
                    {iqrMultiplier}× IQR
                  </span>
                </div>
                <input
                  type="range"
                  min="0.5"
                  max="3.5"
                  step="0.1"
                  value={iqrMultiplier}
                  onChange={(e) => setIqrMultiplier(Number(e.target.value))}
                  className="mt-3 w-full accent-blue-600"
                />
                <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                  <span>0.5 (Strict)</span>
                  <span>1.5 (Tukey Std)</span>
                  <span>3.5 (Loose)</span>
                </div>
              </>
            )}

            {method === "zscore" && (
              <>
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Z-Score Threshold
                  </label>
                  <span className="rounded bg-blue-50 px-2 py-0.5 text-xs font-bold text-blue-700">
                    |z| &gt; {zscoreThreshold}
                  </span>
                </div>
                <input
                  type="range"
                  min="1.5"
                  max="5.0"
                  step="0.1"
                  value={zscoreThreshold}
                  onChange={(e) => setZscoreThreshold(Number(e.target.value))}
                  className="mt-3 w-full accent-blue-600"
                />
                <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                  <span>1.5σ</span>
                  <span>3.0σ (Standard)</span>
                  <span>5.0σ</span>
                </div>
              </>
            )}

            {method === "isolation_forest" && (
              <>
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Contamination
                  </label>
                  <label className="flex items-center gap-1.5 text-xs text-slate-600">
                    <input
                      type="checkbox"
                      checked={useAutoContamination}
                      onChange={(e) =>
                        setUseAutoContamination(e.target.checked)
                      }
                      className="rounded accent-blue-600"
                    />
                    Auto
                  </label>
                </div>
                {!useAutoContamination ? (
                  <>
                    <input
                      type="range"
                      min="0.01"
                      max="0.30"
                      step="0.01"
                      value={contamination}
                      onChange={(e) => setContamination(Number(e.target.value))}
                      className="mt-3 w-full accent-blue-600"
                    />
                    <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                      <span>1%</span>
                      <span className="font-semibold text-blue-700">
                        {Math.round(contamination * 100)}% expected
                      </span>
                      <span>30%</span>
                    </div>
                  </>
                ) : (
                  <p className="mt-2.5 text-xs text-slate-500">
                    Isolation Forest automatically estimates the anomaly score
                    offset.
                  </p>
                )}
              </>
            )}
          </div>

          <div className="flex items-end justify-end">
            <button
              type="button"
              onClick={handleScan}
              disabled={scanning}
              className="w-full rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-blue-700 disabled:opacity-50 md:w-auto"
            >
              {scanning ? "Scanning..." : "Scan Outliers & Nulls"}
            </button>
          </div>
        </div>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* Preview Diagnostics */}
      {preview && (
        <div className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs font-medium text-slate-500">Source Rows</p>
              <p className="mt-1 text-2xl font-bold text-slate-900">
                {preview.row_count}
              </p>
              <p className="mt-0.5 text-xs text-slate-400">
                Bucket: {preview.source_bucket}
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs font-medium text-slate-500">
                Flagged Outlier Rows
              </p>
              <p className="mt-1 text-2xl font-bold text-amber-600">
                {preview.total_outlier_rows}
              </p>
              <p className="mt-0.5 text-xs text-slate-400">
                {preview.outlier_row_pct}% of dataset ({preview.method})
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs font-medium text-slate-500">
                Missing Feature Cells
              </p>
              <p className="mt-1 text-2xl font-bold text-violet-600">
                {preview.total_missing_cells}
              </p>
              <p className="mt-0.5 text-xs text-slate-400">
                Across {preview.missing_columns.length} column(s)
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <p className="text-xs font-medium text-slate-500">
                Active Features
              </p>
              <p className="mt-1 text-2xl font-bold text-slate-900">
                {preview.numeric_feature_count +
                  preview.categorical_feature_count}
              </p>
              <p className="mt-0.5 text-xs text-slate-400">
                {preview.numeric_feature_count} numeric ·{" "}
                {preview.categorical_feature_count} categorical
              </p>
            </div>
          </div>

          {/* Per-Column Outlier Table */}
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="text-base font-bold text-slate-900">
              Numeric Column Outlier Breakdown
            </h3>
            {preview.outlier_columns.length === 0 ? (
              <p className="mt-2 text-sm text-slate-500">
                No numeric feature columns detected.
              </p>
            ) : (
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr className="border-b border-slate-200 text-xs uppercase text-slate-500">
                      <th className="pb-2 pr-4">Column</th>
                      <th className="pb-2 pr-4">Outliers</th>
                      <th className="pb-2 pr-4">Valid Range (Bounds)</th>
                      <th className="pb-2 pr-4">Observed Min / Max</th>
                      <th className="pb-2">Sample Anomalies</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {preview.outlier_columns.map((col) => (
                      <tr key={col.column}>
                        <td className="py-2.5 pr-4 font-mono text-xs font-semibold text-slate-800">
                          {col.column}
                        </td>
                        <td className="py-2.5 pr-4">
                          {col.skipped ? (
                            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs text-slate-500">
                              Skipped
                            </span>
                          ) : col.outlier_count > 0 ? (
                            <span className="rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700">
                              {col.outlier_count} ({col.outlier_pct}%)
                            </span>
                          ) : (
                            <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700">
                              0
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 pr-4 font-mono text-xs text-slate-600">
                          {col.skipped
                            ? col.skip_reason || "—"
                            : `[${col.lower_bound ?? "—"}, ${col.upper_bound ?? "—"}]`}
                        </td>
                        <td className="py-2.5 pr-4 font-mono text-xs text-slate-600">
                          {col.min_val ?? "—"} / {col.max_val ?? "—"}
                        </td>
                        <td className="py-2.5 font-mono text-xs text-slate-600">
                          {col.sample_outliers?.length > 0
                            ? col.sample_outliers.join(", ")
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Missing Values Pills */}
            {preview.missing_columns.length > 0 && (
              <div className="mt-5 border-t border-slate-100 pt-4">
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Columns with Missing Values
                </p>
                <div className="mt-2 flex flex-wrap gap-2">
                  {preview.missing_columns.map((m) => (
                    <span
                      key={m.column}
                      className="rounded-full border border-violet-200 bg-violet-50 px-3 py-1 text-xs font-medium text-violet-800"
                    >
                      <span className="font-mono font-semibold">{m.column}</span>{" "}
                      ({m.feature_type}): {m.null_count} nulls ({m.null_pct}%)
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Action, Imputation & Encoding Configuration */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="text-base font-bold text-slate-900">
          Handling Action, Imputation &amp; Encoding Rules
        </h3>
        <p className="mt-1 text-sm text-slate-500">
          Choose how anomalies are treated now and how Scikit-Learn imputes and
          encodes features inside train-only pipelines.
        </p>

        <div className="mt-5 grid gap-5 md:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
              Outlier Action
            </label>
            <select
              value={action}
              onChange={(e) => setAction(e.target.value)}
              className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800 focus:border-blue-500 focus:outline-none"
            >
              <option value="winsorize">Winsorize (Cap)</option>
              <option value="drop">Drop Outlier Rows</option>
              <option value="retain">Retain (Keep All)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
              Numeric Imputation
            </label>
            <select
              value={numericImputation}
              onChange={(e) => setNumericImputation(e.target.value)}
              className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800 focus:border-blue-500 focus:outline-none"
            >
              <option value="median">Median (Robust)</option>
              <option value="mean">Mean</option>
              <option value="most_frequent">Most Frequent (Mode)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
              Categorical Imputation
            </label>
            <select
              value={categoricalImputation}
              onChange={(e) => setCategoricalImputation(e.target.value)}
              className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800 focus:border-blue-500 focus:outline-none"
            >
              <option value="most_frequent">Most Frequent (Mode)</option>
              <option value="constant">Constant (&quot;Missing&quot;)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
              Categorical Encoding
            </label>
            <select
              value={categoricalEncoding}
              onChange={(e) => setCategoricalEncoding(e.target.value)}
              className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800 focus:border-blue-500 focus:outline-none"
            >
              <option value="onehot">One-Hot Encoding</option>
              <option value="ordinal">Ordinal Encoding</option>
            </select>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-4">
          <label className="flex items-start gap-2.5 text-sm text-slate-700">
            <input
              type="checkbox"
              checked={!applyImputationNow}
              onChange={(e) => setApplyImputationNow(!e.target.checked)}
              className="mt-1 rounded accent-blue-600"
            />
            <span>
              <span className="font-semibold text-slate-900">
                Defer imputation to train-only Scikit-Learn Pipeline
              </span>{" "}
              <span className="rounded bg-emerald-50 px-2 py-0.5 text-xs font-medium text-emerald-700">
                Recommended · Zero Leakage
              </span>
              <span className="block text-xs text-slate-500">
                Uncheck only if you want missing values eagerly filled in the
                saved preprocessed CSV.
              </span>
            </span>
          </label>

          <button
            type="button"
            onClick={handleApply}
            disabled={applying}
            className="rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-blue-700 disabled:opacity-50"
          >
            {applying ? "Saving..." : "Apply & Save Preprocessed CSV"}
          </button>
        </div>
      </div>

      {/* Saved Audit Summary */}
      {auditLog && (
        <div className="rounded-2xl border border-emerald-200 bg-emerald-50/50 p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-emerald-900">
                Preprocessed Dataset Saved
              </h3>
              <p className="mt-0.5 text-xs text-emerald-800">
                Method:{" "}
                <span className="font-semibold">{auditLog.outlier_method}</span>{" "}
                · Action:{" "}
                <span className="font-semibold">{auditLog.outlier_action}</span>{" "}
                · Rows: {auditLog.rows_before} → {auditLog.rows_after} ·
                Winsorized: {auditLog.cells_winsorized} · Dropped:{" "}
                {auditLog.rows_dropped_outliers} · Imputed Now:{" "}
                {auditLog.cells_imputed_now} (
                {auditLog.imputation_deferred_to_pipeline
                  ? "Deferred to Pipeline"
                  : "Applied to CSV"}
                )
              </p>
            </div>
            {preprocessedUrl && (
              <a
                href={preprocessedUrl}
                target="_blank"
                rel="noreferrer"
                className="rounded-lg border border-emerald-300 bg-white px-3 py-1.5 text-xs font-semibold text-emerald-800 hover:bg-emerald-50"
              >
                Download Preprocessed CSV
              </a>
            )}
          </div>

          {previewRows.length > 0 && (
            <div className="mt-4 overflow-x-auto rounded-xl border border-emerald-200 bg-white">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    {previewCols.map((c) => (
                      <th key={c} className="px-3 py-2 font-mono font-semibold">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {previewRows.map((row, idx) => (
                    <tr key={idx}>
                      {previewCols.map((c) => (
                        <td
                          key={c}
                          className="whitespace-nowrap px-3 py-2 text-slate-700"
                        >
                          {String(row[c])}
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

      {/* Leakage-Free Pipeline Verification Panel */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4 lg:flex-nowrap">
          <div className="min-w-0 flex-1">
            <h3 className="text-base font-bold text-slate-900">
              Leakage-Free Scikit-Learn Pipeline Dry-Run
            </h3>
            <p className="mt-1 text-sm text-slate-500">
              Splits train/test first, fits the{" "}
              <code className="rounded bg-slate-100 px-1 py-0.5 text-xs">
                ColumnTransformer
              </code>{" "}
              strictly on <code className="text-xs">X_train</code>, and verifies
              zero remaining nulls before model training.
            </p>
          </div>
          {onNext && (
            <button
              type="button"
              onClick={onNext}
              className="shrink-0 whitespace-nowrap rounded-xl border border-slate-200 px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50"
            >
              Continue to Train &amp; Benchmark →
            </button>
          )}
        </div>

        {!dataset?.target_column && (
          <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-800">
            Select and save a target column in Step 1 before running pipeline
            verification.
          </div>
        )}

        <div className="mt-4 grid gap-4 md:grid-cols-3">
          <div>
            <div className="flex items-center justify-between">
              <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Test Split Size
              </label>
              <span className="rounded bg-blue-50 px-2 py-0.5 text-xs font-bold text-blue-700">
                {Math.round(testSize * 100)}% test /{" "}
                {Math.round((1 - testSize) * 100)}% train
              </span>
            </div>
            <input
              type="range"
              min="0.1"
              max="0.5"
              step="0.05"
              value={testSize}
              onChange={(e) => setTestSize(Number(e.target.value))}
              className="mt-3 w-full accent-blue-600"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
              Test Scaler Preview
            </label>
            <select
              value={scaler}
              onChange={(e) => setScaler(e.target.value)}
              className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800 focus:border-blue-500 focus:outline-none"
            >
              <option value="none">None (Raw Numeric Scale)</option>
              <option value="standard">StandardScaler (Z-Score)</option>
              <option value="minmax">MinMaxScaler ([0, 1])</option>
            </select>
          </div>

          <div className="flex items-end justify-end">
            <button
              type="button"
              onClick={handleVerifyPipeline}
              disabled={verifying || !dataset?.target_column}
              className="w-full rounded-xl bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-slate-800 disabled:opacity-50 md:w-auto"
            >
              {verifying ? "Verifying..." : "Verify Pipeline Split"}
            </button>
          </div>
        </div>

        {verifyResult && (
          <div className="mt-5 rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-full bg-emerald-100 px-3 py-1 text-xs font-bold text-emerald-800">
                Leakage-Free Verified
              </span>
              <span className="rounded-full bg-blue-100 px-3 py-1 text-xs font-semibold text-blue-800">
                Task: {verifyResult.task_type} ({verifyResult.task_detail})
              </span>
              <span className="rounded-full bg-slate-200 px-3 py-1 text-xs font-medium text-slate-700">
                Split: {verifyResult.train_rows} train /{" "}
                {verifyResult.test_rows} test
                {verifyResult.stratified ? " (Stratified)" : ""}
              </span>
              <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
                Nulls Left: {verifyResult.train_nulls_remaining} train ·{" "}
                {verifyResult.test_nulls_remaining} test
              </span>
            </div>

            <div className="mt-3">
              <p className="text-xs font-semibold text-slate-600">
                Transformed Output Matrix ({verifyResult.transformed_feature_count}{" "}
                features):
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {verifyResult.transformed_feature_names.map((name) => (
                  <span
                    key={name}
                    className="rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700"
                  >
                    {name}
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}