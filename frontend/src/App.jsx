import { useEffect, useMemo, useRef, useState } from "react";
import CleanResolveStep from "./components/CleanResolveStep";
import PreprocessOutliersStep from "./components/PreprocessOutliersStep";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const PIPELINE_STEPS = [
  { id: 1, name: "Profile & Configure" },
  { id: 2, name: "Clean & Resolve" },
  { id: 3, name: "Outliers & Preprocess" },
  { id: 4, name: "Train & Benchmark" },
  { id: 5, name: "Leaderboard & Export" },
];

const SAMPLE_CSV_CONTENT = `customer_id,constant_flag,country,age,monthly_spend,churn
CUST-1001,ACTIVE,India,28,1200.50,0
CUST-1002,ACTIVE,ind,34,850.00,1
CUST-1003,ACTIVE,Indai,,4300.75,0
CUST-1004,ACTIVE,Bharath,45,2100.00,0
CUST-1005,ACTIVE,USA,23,620.25,1
CUST-1006,ACTIVE,U.S.A,51,,0
CUST-1007,ACTIVE,United States,39,1750.00,0
CUST-1008,ACTIVE,INDIA,29,940.80,1
CUST-1009,ACTIVE,uk,42,3120.40,0
CUST-1010,ACTIVE,United Kingdom,,1590.00,1
CUST-1011,ACTIVE,U.K.,31,780.60,1
CUST-1012,ACTIVE,India,37,2640.00,0`;

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function inferTaskType(col) {
  if (!col) return null;
  if ((col.unique_count ?? 0) < 2) {
    return { label: "Invalid Target", detail: "Zero Variance", tone: "rose" };
  }
  const isNumeric = col.inferred_type === "numeric";
  if (!isNumeric) {
    return col.unique_count === 2
      ? { label: "Classification", detail: "Binary", tone: "indigo" }
      : { label: "Classification", detail: "Multiclass", tone: "indigo" };
  }
  const isFloat = String(col.dtype || "").toLowerCase().includes("float");
  if (!isFloat && col.unique_count <= 10) {
    return col.unique_count === 2
      ? { label: "Classification", detail: "Binary", tone: "indigo" }
      : { label: "Classification", detail: "Multiclass", tone: "indigo" };
  }
  return { label: "Regression", detail: "Continuous", tone: "sky" };
}

function sameStringSet(a, b) {
  if (a.length !== b.length) return false;
  const sortedA = [...a].sort();
  const sortedB = [...b].sort();
  return sortedA.every((val, idx) => val === sortedB[idx]);
}

export default function App() {
  const [activeStep, setActiveStep] = useState(1);
  const [file, setFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [profile, setProfile] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [loadingDatasets, setLoadingDatasets] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copiedId, setCopiedId] = useState(false);

  // Sidebar delete confirmation state
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  // Module 1 interactive configuration state
  const [targetColumn, setTargetColumn] = useState("");
  const [excludedColumns, setExcludedColumns] = useState([]);
  const [savedConfig, setSavedConfig] = useState({
    targetColumn: "",
    excludedColumns: [],
    isPersisted: false,
  });
  const [savingConfig, setSavingConfig] = useState(false);
  const [saveMessage, setSaveMessage] = useState("");

  // Column Health filter & search state
  const [columnFilter, setColumnFilter] = useState("all");
  const [columnSearch, setColumnSearch] = useState("");

  const fileInputRef = useRef(null);

  const fetchDatasets = async () => {
    setLoadingDatasets(true);
    try {
      const res = await fetch(`${API_BASE}/api/datasets`);
      if (!res.ok) throw new Error("Failed to fetch dataset history");
      const data = await res.json();
      setDatasets(Array.isArray(data) ? data : data?.datasets || []);
    } catch {
      // Non-blocking if backend is not started yet
    } finally {
      setLoadingDatasets(false);
    }
  };

  useEffect(() => {
    fetchDatasets();
  }, []);

  const handleFileChange = (selectedFile) => {
    if (!selectedFile) return;
    setFile(selectedFile);
    setError("");
  };

  const handleClearFile = (e) => {
    e.stopPropagation();
    setFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const profileCsvFile = async (csvFile) => {
    if (!csvFile) return;
    setLoading(true);
    setError("");
    setSaveMessage("");
    setConfirmDeleteId(null);

    const formData = new FormData();
    formData.append("file", csvFile);

    try {
      const res = await fetch(`${API_BASE}/api/profile`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to profile CSV.");
      }

      const defaultExcluded = (data.columns || [])
        .filter((c) => c.is_toxic)
        .map((c) => c.name);

      setProfile({
        ...data,
        target_column: null,
        excluded_columns: [],
        cleaned_storage_path: null,
        cleaned_storage_url: null,
        preprocessed_storage_path: null,
        preprocessed_storage_url: null,
        profile_json: data,
      });
      setActiveStep(1);
      setTargetColumn("");
      setExcludedColumns(defaultExcluded);
      setSavedConfig({
        targetColumn: "",
        excludedColumns: [],
        isPersisted: false,
      });
      setColumnFilter("all");
      setColumnSearch("");
      fetchDatasets();
    } catch (err) {
      setError(
        err.message || "Upload failed. Ensure FastAPI is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = async (e) => {
    e.preventDefault();
    await profileCsvFile(file);
  };

  const handleTrySample = async (e) => {
    if (e) e.stopPropagation();
    const sampleFile = new File(
      [SAMPLE_CSV_CONTENT],
      "sample_messy_customers.csv",
      { type: "text/csv" }
    );
    setFile(sampleFile);
    await profileCsvFile(sampleFile);
  };

  const handleSelectRecent = (item) => {
    setConfirmDeleteId(null);
    const pj = item.profile_json;
    if (!pj || !Array.isArray(pj.columns)) {
      setActiveStep(1);
      setError(
        `"${item.filename}" was uploaded before profile snapshots were enabled. Delete this legacy entry or upload a fresh CSV.`
      );
      return;
    }

    setError("");
    setCopiedId(false);
    setSaveMessage("");
    setColumnFilter("all");
    setColumnSearch("");

    const savedTarget = item.target_column || "";
    const hasSavedExclusions = Array.isArray(pj.excluded_columns);
    const initialExcluded = hasSavedExclusions
      ? pj.excluded_columns.filter((col) => col !== savedTarget)
      : pj.columns
          .filter((c) => c.is_toxic && c.name !== savedTarget)
          .map((c) => c.name);

    const cleanedPath =
      item.cleaned_storage_path || pj.cleaned_storage_path || null;
    const cleanedUrl =
      item.cleaned_storage_url || pj.cleaned_storage_url || null;
    const preprocessedPath = pj.preprocessed_storage_path || null;
    const preprocessedUrl = pj.preprocessed_storage_url || null;
    const hasCleaning = Boolean(cleanedUrl || pj.cleaning_summary);
    const hasPreprocessing = Boolean(preprocessedUrl || pj.outlier_summary);

    setProfile({
      dataset_id: item.id,
      filename: item.filename,
      row_count: item.row_count,
      col_count: item.col_count,
      columns: pj.columns || [],
      toxic_columns: pj.toxic_columns || item.toxic_columns || [],
      preview: pj.preview || [],
      target_column: savedTarget || null,
      excluded_columns: hasSavedExclusions ? initialExcluded : [],
      cleaned_storage_path: cleanedPath,
      cleaned_storage_url: cleanedUrl,
      preprocessed_storage_path: preprocessedPath,
      preprocessed_storage_url: preprocessedUrl,
      profile_json: pj,
    });
    setTargetColumn(savedTarget);
    setExcludedColumns(initialExcluded);
    setSavedConfig({
      targetColumn: savedTarget,
      excludedColumns: hasSavedExclusions ? initialExcluded : [],
      isPersisted: Boolean(savedTarget || hasSavedExclusions),
    });

    if (!savedTarget && !hasCleaning) {
      setActiveStep(1);
    } else if (activeStep >= 3 && !hasCleaning && !hasPreprocessing) {
      setActiveStep(2);
    }
  };

  const handleDeleteDataset = async (dsId) => {
    setDeletingId(dsId);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/datasets/${dsId}`, {
        method: "DELETE",
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Failed to delete dataset.");
      }

      setDatasets((prev) => prev.filter((item) => item.id !== dsId));
      if (profile?.dataset_id === dsId) {
        setProfile(null);
        setActiveStep(1);
        setTargetColumn("");
        setExcludedColumns([]);
        setSavedConfig({
          targetColumn: "",
          excludedColumns: [],
          isPersisted: false,
        });
        setSaveMessage("");
      }
    } catch (err) {
      setError(err.message || "Could not delete dataset.");
    } finally {
      setDeletingId(null);
      setConfirmDeleteId(null);
    }
  };

  const handleToggleInclude = (colName) => {
    if (colName === targetColumn) return;
    setSaveMessage("");
    setExcludedColumns((prev) =>
      prev.includes(colName)
        ? prev.filter((name) => name !== colName)
        : [...prev, colName]
    );
  };

  const handleTargetChange = (newTarget) => {
    setSaveMessage("");
    setTargetColumn(newTarget);
    if (newTarget && excludedColumns.includes(newTarget)) {
      setExcludedColumns((prev) => prev.filter((name) => name !== newTarget));
    }
  };

  const handleResetExclusions = () => {
    if (!profile?.columns) return;
    setSaveMessage("");
    const toxicDefaults = profile.columns
      .filter((c) => c.is_toxic && c.name !== targetColumn)
      .map((c) => c.name);
    setExcludedColumns(toxicDefaults);
  };

  const handleCopyId = async () => {
    if (!profile?.dataset_id) return;
    try {
      await navigator.clipboard.writeText(profile.dataset_id);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 1800);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  // Derived metrics & configuration guardrails
  const totalCells = (profile?.row_count || 0) * (profile?.col_count || 0);
  const totalNulls = (profile?.columns || []).reduce(
    (sum, col) => sum + (col.null_count || 0),
    0
  );
  const completenessPct =
    totalCells > 0
      ? Number((((totalCells - totalNulls) / totalCells) * 100).toFixed(1))
      : 100;

  const previewColumns =
    profile?.columns?.length > 0
      ? profile.columns.map((c) => c.name)
      : profile?.preview?.[0]
      ? Object.keys(profile.preview[0])
      : [];

  const selectedTargetObj = useMemo(
    () => (profile?.columns || []).find((c) => c.name === targetColumn) || null,
    [profile, targetColumn]
  );

  const inferredTask = useMemo(
    () => inferTaskType(selectedTargetObj),
    [selectedTargetObj]
  );

  const includedFeatureCount = useMemo(() => {
    if (!profile?.columns) return 0;
    return profile.columns.filter(
      (c) => c.name !== targetColumn && !excludedColumns.includes(c.name)
    ).length;
  }, [profile, targetColumn, excludedColumns]);

  const hasUnsavedChanges = useMemo(() => {
    if (!profile) return false;
    if (!savedConfig.isPersisted) return true;
    return (
      targetColumn !== savedConfig.targetColumn ||
      !sameStringSet(excludedColumns, savedConfig.excludedColumns)
    );
  }, [profile, targetColumn, excludedColumns, savedConfig]);

  const hasZeroFeatures = Boolean(profile && includedFeatureCount === 0);
  const targetHasNulls = Boolean(
    selectedTargetObj && (selectedTargetObj.null_count || 0) > 0
  );
  const targetHasZeroVariance = Boolean(
    selectedTargetObj && (selectedTargetObj.unique_count ?? 0) < 2
  );

  const nonNullTargetRows = selectedTargetObj
    ? Math.max((profile?.row_count || 0) - (selectedTargetObj.null_count || 0), 0)
    : 0;
  const targetLooksLikeId = Boolean(
    selectedTargetObj &&
      !targetHasZeroVariance &&
      ((selectedTargetObj.is_toxic &&
        String(selectedTargetObj.toxic_reason || "")
          .toLowerCase()
          .includes("unique")) ||
        (selectedTargetObj.inferred_type !== "numeric" &&
          nonNullTargetRows > 2 &&
          selectedTargetObj.unique_count >= nonNullTargetRows))
  );

  const isSaveBlocked = hasZeroFeatures || targetHasZeroVariance;

  const isReadyForStep2 = Boolean(
    profile &&
      targetColumn &&
      !isSaveBlocked &&
      savedConfig.isPersisted &&
      !hasUnsavedChanges
  );

  const isCleaned = Boolean(
    profile?.cleaned_storage_url || profile?.profile_json?.cleaning_summary
  );
  const isPreprocessed = Boolean(
    profile?.preprocessed_storage_url ||
      profile?.profile_json?.preprocessed_storage_url ||
      profile?.profile_json?.outlier_summary
  );
  const canAccessStep2 = Boolean(profile && (isReadyForStep2 || isCleaned));
  const canAccessStep3 = Boolean(profile && (isCleaned || isPreprocessed));
  const canAccessStep4 = Boolean(profile && (isPreprocessed || isCleaned));

  const step2StatusText = !targetColumn
    ? "Select a target column and save configuration to unlock Step 2."
    : targetHasZeroVariance
    ? "Selected target has zero variance. Choose a target with at least 2 unique values."
    : hasZeroFeatures
    ? "Keep at least one non-target feature column included to proceed."
    : hasUnsavedChanges
    ? "Save your configuration to lock settings before data cleaning."
    : "Configuration locked in PostgreSQL. Ready for data cleaning and entity resolution.";

  const handleSaveConfig = async () => {
    if (!profile?.dataset_id || isSaveBlocked) return;
    setSavingConfig(true);
    setError("");
    setSaveMessage("");

    try {
      const res = await fetch(
        `${API_BASE}/api/datasets/${profile.dataset_id}/config`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_column: targetColumn || null,
            excluded_columns: excludedColumns,
          }),
        }
      );
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to save configuration.");
      }

      setProfile((prev) =>
        prev
          ? {
              ...prev,
              target_column: targetColumn || null,
              excluded_columns: [...excludedColumns],
              profile_json: {
                ...(prev.profile_json || {}),
                excluded_columns: [...excludedColumns],
              },
            }
          : prev
      );
      setSavedConfig({
        targetColumn,
        excludedColumns: [...excludedColumns],
        isPersisted: true,
      });
      setSaveMessage("Configuration saved to PostgreSQL.");
      fetchDatasets();
    } catch (err) {
      setError(err.message || "Could not save dataset configuration.");
    } finally {
      setSavingConfig(false);
    }
  };

  const handleCleanComplete = (result) => {
    setProfile((prev) =>
      prev
        ? {
            ...prev,
            cleaned_storage_path: result.cleaned_storage_path,
            cleaned_storage_url: result.cleaned_storage_url,
            profile_json: {
              ...(prev.profile_json || {}),
              cleaned_storage_path: result.cleaned_storage_path,
              cleaned_storage_url: result.cleaned_storage_url,
              cleaning_summary: result.audit_log,
            },
          }
        : prev
    );
    fetchDatasets();
  };

  const handlePreprocessComplete = (result) => {
    setProfile((prev) =>
      prev
        ? {
            ...prev,
            preprocessed_storage_path: result.preprocessed_storage_path,
            preprocessed_storage_url: result.preprocessed_storage_url,
            profile_json: {
              ...(prev.profile_json || {}),
              preprocessed_storage_path: result.preprocessed_storage_path,
              preprocessed_storage_url: result.preprocessed_storage_url,
              preprocessing_config: result.preprocessing_config,
              outlier_summary: result.audit_log,
            },
          }
        : prev
    );
    fetchDatasets();
  };

  // Column Health filter counts & filtered list
  const columnCounts = useMemo(() => {
    const cols = profile?.columns || [];
    return {
      all: cols.length,
      toxic: cols.filter((c) => c.is_toxic).length,
      nulls: cols.filter((c) => (c.null_count || 0) > 0).length,
      excluded: cols.filter((c) => excludedColumns.includes(c.name)).length,
    };
  }, [profile, excludedColumns]);

  const filteredColumns = useMemo(() => {
    const cols = profile?.columns || [];
    const query = columnSearch.trim().toLowerCase();

    return cols.filter((c) => {
      if (columnFilter === "toxic" && !c.is_toxic) return false;
      if (columnFilter === "nulls" && (c.null_count || 0) === 0) return false;
      if (columnFilter === "excluded" && !excludedColumns.includes(c.name)) {
        return false;
      }
      if (query) {
        const nameMatch = c.name.toLowerCase().includes(query);
        const typeMatch = String(c.inferred_type || c.dtype || "")
          .toLowerCase()
          .includes(query);
        if (!nameMatch && !typeMatch) return false;
      }
      return true;
    });
  }, [profile, columnFilter, columnSearch, excludedColumns]);

  const FILTER_TABS = [
    { id: "all", label: "All", count: columnCounts.all },
    { id: "toxic", label: "Toxic", count: columnCounts.toxic },
    { id: "nulls", label: "Has Nulls", count: columnCounts.nulls },
    { id: "excluded", label: "Excluded", count: columnCounts.excluded },
  ];

  const latestExportUrl =
    profile?.preprocessed_storage_url ||
    profile?.profile_json?.preprocessed_storage_url ||
    profile?.cleaned_storage_url ||
    null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 antialiased">
      {/* Sticky Top Navbar & 5-Step Pipeline Stepper */}
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-4 px-6 py-4 lg:flex-row lg:items-center">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600 text-sm font-bold text-white shadow-xs">
                AM
              </span>
              <h1 className="text-xl font-bold tracking-tight text-slate-900">
                AutoML Studio
              </h1>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              SQL-Backed Data Cleaning, Entity Resolution &amp; Algorithm Benchmarking Pipeline
            </p>
          </div>

          <nav
            aria-label="Pipeline Progress"
            className="flex flex-wrap items-center gap-2"
          >
            {PIPELINE_STEPS.map((step, idx) => {
              const isCurrent = activeStep === step.id;
              const isCompleted =
                (step.id === 1 && isReadyForStep2 && !isCurrent) ||
                (step.id === 2 && isCleaned && !isCurrent) ||
                (step.id === 3 && isPreprocessed && !isCurrent);
              const isEnabled =
                step.id === 1 ||
                (step.id === 2 && canAccessStep2) ||
                (step.id === 3 && canAccessStep3) ||
                (step.id === 4 && canAccessStep4);

              return (
                <div key={step.id} className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={!isEnabled}
                    onClick={() => isEnabled && setActiveStep(step.id)}
                    className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition focus:outline-none ${
                      isCurrent
                        ? "bg-blue-600 text-white shadow-xs"
                        : isCompleted
                        ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200 hover:bg-emerald-100"
                        : isEnabled
                        ? "bg-slate-100 text-slate-700 hover:bg-slate-200"
                        : "cursor-not-allowed bg-slate-100 text-slate-400"
                    }`}
                  >
                    <span className="font-bold">
                      {isCompleted ? "✓" : `${step.id}.`}
                    </span>
                    <span>{step.name}</span>
                  </button>
                  {idx < PIPELINE_STEPS.length - 1 && (
                    <span className="hidden text-slate-300 md:inline">
                      &rarr;
                    </span>
                  )}
                </div>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Two-Column Workspace */}
      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-8 lg:grid-cols-12">
        {/* Left Sidebar: Recent Datasets */}
        <aside className="lg:col-span-3">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-800">
                Recent Datasets
              </h2>
              <button
                type="button"
                onClick={fetchDatasets}
                className="text-xs font-medium text-blue-600 transition hover:text-blue-700 focus:outline-none"
              >
                Refresh
              </button>
            </div>

            {loadingDatasets ? (
              <p className="py-4 text-xs text-slate-400">Loading history...</p>
            ) : datasets.length === 0 ? (
              <p className="py-4 text-xs text-slate-400">
                No datasets profiled yet. Upload a CSV to begin.
              </p>
            ) : (
              <ul className="max-h-[calc(100vh-14rem)] space-y-2 overflow-y-auto pr-1">
                {datasets.map((ds) => {
                  const isSelected = profile?.dataset_id === ds.id;
                  const hasSnapshot = Boolean(ds.profile_json?.columns);
                  const dsCleaned = Boolean(
                    ds.cleaned_storage_url || ds.profile_json?.cleaning_summary
                  );
                  const dsPreprocessed = Boolean(
                    ds.profile_json?.preprocessed_storage_url ||
                      ds.profile_json?.outlier_summary
                  );
                  const timestamp = formatTimestamp(ds.created_at);
                  const isConfirming = confirmDeleteId === ds.id;
                  const isDeleting = deletingId === ds.id;

                  return (
                    <li key={ds.id} className="group relative">
                      <button
                        type="button"
                        onClick={() => handleSelectRecent(ds)}
                        className={`w-full rounded-lg border p-2.5 pr-8 text-left transition focus:outline-none ${
                          isSelected
                            ? "border-blue-500 bg-blue-50/60 ring-1 ring-blue-500/20"
                            : "border-slate-200 hover:border-slate-300 hover:bg-slate-50"
                        }`}
                      >
                        <div className="truncate text-xs font-semibold text-slate-800">
                          {ds.filename}
                        </div>
                        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1.5 text-[11px] text-slate-500">
                          <span className="truncate tabular-nums">
                            {ds.row_count} &times; {ds.col_count}
                            {timestamp ? ` · ${timestamp}` : ""}
                          </span>
                          <div className="flex shrink-0 flex-wrap items-center gap-1">
                            {dsCleaned && (
                              <span className="rounded bg-blue-50 px-1.5 py-0.5 font-medium text-blue-700">
                                Cleaned
                              </span>
                            )}
                            {dsPreprocessed && (
                              <span className="rounded bg-violet-50 px-1.5 py-0.5 font-medium text-violet-700">
                                Preprocessed
                              </span>
                            )}
                            {ds.target_column ? (
                              <span className="rounded bg-emerald-50 px-1.5 py-0.5 font-medium text-emerald-700">
                                Target: {ds.target_column}
                              </span>
                            ) : !hasSnapshot ? (
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-500">
                                Legacy
                              </span>
                            ) : null}
                          </div>
                        </div>
                      </button>

                      {/* Hover Delete Trigger */}
                      {!isConfirming && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setConfirmDeleteId(ds.id);
                          }}
                          title="Delete dataset"
                          aria-label={`Delete ${ds.filename}`}
                          className="absolute right-2 top-2 rounded p-1 text-slate-400 opacity-0 transition hover:bg-rose-50 hover:text-rose-600 focus:opacity-100 focus:outline-none group-hover:opacity-100"
                        >
                          <svg
                            className="h-3.5 w-3.5"
                            fill="none"
                            viewBox="0 0 24 24"
                            stroke="currentColor"
                            strokeWidth={2}
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6M9 7V4a1 1 0 011-1h4a1 1 0 011 1v3m-7 0h8"
                            />
                          </svg>
                        </button>
                      )}

                      {/* Inline Delete Confirmation Bar */}
                      {isConfirming && (
                        <div className="mt-1.5 flex items-center justify-between rounded-md border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px]">
                          <span className="font-medium text-rose-700">
                            Delete dataset?
                          </span>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={isDeleting}
                              onClick={() => setConfirmDeleteId(null)}
                              className="rounded px-1.5 py-0.5 font-medium text-slate-600 transition hover:bg-white focus:outline-none"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              disabled={isDeleting}
                              onClick={() => handleDeleteDataset(ds.id)}
                              className="rounded bg-rose-600 px-2 py-0.5 font-semibold text-white transition hover:bg-rose-700 focus:outline-none disabled:opacity-50"
                            >
                              {isDeleting ? "..." : "Delete"}
                            </button>
                          </div>
                        </div>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </aside>

        {/* Right Workspace: Step Views */}
        <section className="space-y-6 lg:col-span-9">
          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
              {error}
            </div>
          )}

          {/* STEP 1: Profile & Configure */}
          {activeStep === 1 && (
            <>
              {/* Interactive CSV Dropzone Card */}
              <form
                onSubmit={handleUpload}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  if (e.dataTransfer.files?.[0]) {
                    handleFileChange(e.dataTransfer.files[0]);
                  }
                }}
                className={`cursor-pointer rounded-xl border-2 border-dashed p-6 transition ${
                  dragActive
                    ? "border-blue-500 bg-blue-50/50"
                    : "border-slate-300 bg-white hover:border-slate-400"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv"
                  onClick={(e) => e.stopPropagation()}
                  onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
                  className="hidden"
                />

                <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
                  <div className="flex items-start gap-3.5">
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
                      <svg
                        className="h-5 w-5"
                        fill="none"
                        viewBox="0 0 24 24"
                        stroke="currentColor"
                        strokeWidth={2}
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          d="M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2M12 4v12m0-12L8 8m4-4l4 4"
                        />
                      </svg>
                    </div>

                    <div>
                      <h2 className="text-base font-semibold text-slate-900">
                        Upload &amp; Profile Dataset
                      </h2>
                      <p className="mt-0.5 text-xs text-slate-500">
                        Drag and drop a CSV file here,{" "}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            fileInputRef.current?.click();
                          }}
                          className="font-semibold text-blue-600 underline-offset-2 hover:underline focus:outline-none"
                        >
                          browse from disk
                        </button>
                        , or{" "}
                        <button
                          type="button"
                          disabled={loading}
                          onClick={handleTrySample}
                          className="font-semibold text-slate-700 underline decoration-slate-300 underline-offset-2 transition hover:text-blue-600 hover:decoration-blue-400 focus:outline-none disabled:opacity-50"
                        >
                          try a sample CSV
                        </button>
                        .
                      </p>

                      {file && (
                        <div
                          onClick={(e) => e.stopPropagation()}
                          className="mt-3 inline-flex items-center gap-2 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs"
                        >
                          <span className="font-medium text-slate-800">
                            {file.name}
                          </span>
                          <span className="tabular-nums text-slate-400">
                            ({formatBytes(file.size)})
                          </span>
                          <button
                            type="button"
                            onClick={handleClearFile}
                            aria-label="Remove selected file"
                            className="ml-1 rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 focus:outline-none"
                          >
                            &times;
                          </button>
                        </div>
                      )}
                    </div>
                  </div>

                  <button
                    type="submit"
                    onClick={(e) => e.stopPropagation()}
                    disabled={!file || loading}
                    className="shrink-0 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-300"
                  >
                    {loading ? "Profiling CSV..." : "Upload & Profile CSV"}
                  </button>
                </div>
              </form>

              {/* Profile Results & Configuration Card */}
              {profile && (
                <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <h3 className="text-lg font-bold text-slate-900">
                        {profile.filename}
                      </h3>
                      {profile.dataset_id && (
                        <button
                          type="button"
                          onClick={handleCopyId}
                          title="Click to copy full Dataset ID"
                          className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-600 transition hover:border-slate-300 hover:bg-slate-100 focus:outline-none"
                        >
                          <span>
                            {copiedId
                              ? "Copied ID"
                              : `ID: ${profile.dataset_id.slice(0, 8)}…`}
                          </span>
                        </button>
                      )}
                    </div>

                    {targetColumn && (
                      <span
                        className={`rounded-full px-3 py-1 text-xs font-semibold ring-1 ring-inset ${
                          targetHasZeroVariance
                            ? "bg-rose-50 text-rose-700 ring-rose-600/20"
                            : "bg-emerald-50 text-emerald-700 ring-emerald-600/20"
                        }`}
                      >
                        Target: {targetColumn}
                      </span>
                    )}
                  </div>

                  {/* 4-Card KPI Stat Bar */}
                  <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 px-3.5 py-2.5">
                      <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                        Rows
                      </div>
                      <div className="mt-0.5 text-lg font-bold tabular-nums text-slate-900">
                        {profile.row_count?.toLocaleString()}
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 px-3.5 py-2.5">
                      <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                        Columns
                      </div>
                      <div className="mt-0.5 text-lg font-bold tabular-nums text-slate-900">
                        {profile.col_count}
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 px-3.5 py-2.5">
                      <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                        Completeness
                      </div>
                      <div className="mt-0.5 text-lg font-bold tabular-nums text-emerald-700">
                        {completenessPct}%
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 px-3.5 py-2.5">
                      <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                        Toxic Columns
                      </div>
                      <div
                        className={`mt-0.5 text-lg font-bold tabular-nums ${
                          (profile.toxic_columns?.length || 0) > 0
                            ? "text-rose-600"
                            : "text-slate-900"
                        }`}
                      >
                        {profile.toxic_columns?.length || 0}
                      </div>
                    </div>
                  </div>

                  {/* Target Column & Pipeline Configuration Bar */}
                  <div className="mt-5 rounded-lg border border-slate-200 bg-slate-50/80 p-4">
                    <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
                      <div className="flex flex-1 flex-col gap-3 sm:flex-row sm:items-end">
                        <div className="w-full sm:max-w-xs">
                          <label
                            htmlFor="target-column-select"
                            className="block text-xs font-semibold text-slate-700"
                          >
                            Target Column (Prediction Variable)
                          </label>
                          <select
                            id="target-column-select"
                            value={targetColumn}
                            onChange={(e) => handleTargetChange(e.target.value)}
                            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-2xs transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 focus:outline-none"
                          >
                            <option value="">-- Select target column --</option>
                            {profile.columns.map((c) => {
                              const isExcluded = excludedColumns.includes(
                                c.name
                              );
                              return (
                                <option
                                  key={c.name}
                                  value={c.name}
                                  disabled={isExcluded}
                                >
                                  {c.name} ({c.inferred_type || c.dtype})
                                  {isExcluded ? " — Excluded" : ""}
                                </option>
                              );
                            })}
                          </select>
                        </div>

                        {inferredTask ? (
                          <div className="flex flex-col">
                            <span className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                              Inferred ML Task
                            </span>
                            <span
                              className={`mt-1 inline-flex w-fit items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ring-1 ring-inset ${
                                inferredTask.tone === "rose"
                                  ? "bg-rose-50 text-rose-700 ring-rose-600/20"
                                  : inferredTask.tone === "indigo"
                                  ? "bg-indigo-50 text-indigo-700 ring-indigo-600/20"
                                  : "bg-sky-50 text-sky-700 ring-sky-600/20"
                              }`}
                            >
                              {inferredTask.label}
                              <span className="opacity-70">
                                · {inferredTask.detail}
                              </span>
                            </span>
                          </div>
                        ) : (
                          <p className="pb-2 text-xs text-slate-500">
                            Choose a target column to infer classification or regression.
                          </p>
                        )}
                      </div>

                      <div className="flex items-center gap-3">
                        {hasUnsavedChanges && !isSaveBlocked && (
                          <span className="text-xs font-medium text-amber-600">
                            Unsaved changes
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={handleSaveConfig}
                          disabled={
                            savingConfig || !hasUnsavedChanges || isSaveBlocked
                          }
                          className="shrink-0 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-slate-800 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-300"
                        >
                          {savingConfig ? "Saving..." : "Save Configuration"}
                        </button>
                      </div>
                    </div>

                    {/* ML Readiness & Target Validity Guardrail Notices */}
                    {targetHasZeroVariance && (
                      <div className="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                        Target column{" "}
                        <strong className="font-semibold">
                          {selectedTargetObj.name}
                        </strong>{" "}
                        has only {selectedTargetObj.unique_count} unique{" "}
                        {selectedTargetObj.unique_count === 1
                          ? "value"
                          : "values"}{" "}
                        (zero variance). Supervised ML requires at least 2
                        distinct target values—select a different target column
                        before saving.
                      </div>
                    )}

                    {hasZeroFeatures && (
                      <div className="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                        At least one non-target feature column must remain
                        included to train models. Re-enable a column below
                        before saving.
                      </div>
                    )}

                    {targetLooksLikeId && (
                      <div className="mt-3 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                        Target column{" "}
                        <strong className="font-semibold">
                          {selectedTargetObj.name}
                        </strong>{" "}
                        has {selectedTargetObj.unique_count} unique values
                        across {nonNullTargetRows} non-null rows and looks like
                        a unique identifier. Training on an ID column produces
                        unusable models—consider selecting a true outcome
                        column.
                      </div>
                    )}

                    {targetHasNulls && !targetHasZeroVariance && (
                      <div className="mt-3 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                        Target column{" "}
                        <strong className="font-semibold">
                          {selectedTargetObj.name}
                        </strong>{" "}
                        has {selectedTargetObj.null_count} missing{" "}
                        {selectedTargetObj.null_count === 1
                          ? "value"
                          : "values"}{" "}
                        ({selectedTargetObj.null_pct ?? 0}%). Rows with null
                        targets will be dropped automatically during Step 2
                        cleaning.
                      </div>
                    )}

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/80 pt-2.5 text-xs text-slate-500">
                      <span className="tabular-nums">
                        <strong className="font-semibold text-slate-700">
                          {includedFeatureCount}
                        </strong>{" "}
                        features included &middot;{" "}
                        <strong className="font-semibold text-slate-700">
                          {excludedColumns.length}
                        </strong>{" "}
                        excluded
                        {targetColumn ? (
                          <>
                            {" "}
                            &middot;{" "}
                            <strong className="font-semibold text-emerald-700">
                              1
                            </strong>{" "}
                            target
                          </>
                        ) : null}
                      </span>

                      {saveMessage && (
                        <span className="font-medium text-emerald-700">
                          {saveMessage}
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Column Health & Feature Selection Table */}
                  <div className="mt-6">
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                      <h4 className="text-sm font-semibold text-slate-800">
                        Column Health &amp; Feature Selection
                      </h4>
                      <button
                        type="button"
                        onClick={handleResetExclusions}
                        className="text-xs font-medium text-slate-500 transition hover:text-blue-600 focus:outline-none"
                      >
                        Reset to Auto-Detected Defaults
                      </button>
                    </div>

                    {/* Filter Pills & Quick Search Toolbar */}
                    <div className="mb-3 flex flex-col justify-between gap-2.5 sm:flex-row sm:items-center">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {FILTER_TABS.map((tab) => {
                          const active = columnFilter === tab.id;
                          return (
                            <button
                              key={tab.id}
                              type="button"
                              onClick={() => setColumnFilter(tab.id)}
                              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition focus:outline-none ${
                                active
                                  ? "bg-slate-900 text-white shadow-2xs"
                                  : "bg-slate-100 text-slate-600 hover:bg-slate-200/80"
                              }`}
                            >
                              <span>{tab.label}</span>
                              <span
                                className={`rounded-full px-1.5 py-0.2 text-[10px] tabular-nums ${
                                  active
                                    ? "bg-white/20 text-white"
                                    : "bg-white text-slate-500"
                                }`}
                              >
                                {tab.count}
                              </span>
                            </button>
                          );
                        })}
                      </div>

                      <div className="relative w-full sm:w-56">
                        <input
                          type="text"
                          value={columnSearch}
                          onChange={(e) => setColumnSearch(e.target.value)}
                          placeholder="Search columns..."
                          className="w-full rounded-md border border-slate-200 bg-white py-1.5 pl-3 pr-7 text-xs text-slate-700 placeholder:text-slate-400 focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 focus:outline-none"
                        />
                        {columnSearch && (
                          <button
                            type="button"
                            onClick={() => setColumnSearch("")}
                            aria-label="Clear column search"
                            className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600 focus:outline-none"
                          >
                            &times;
                          </button>
                        )}
                      </div>
                    </div>

                    <div className="overflow-x-auto rounded-lg border border-slate-200">
                      <table className="w-full border-collapse text-left text-sm">
                        <thead className="bg-slate-100/80 text-xs font-semibold uppercase tracking-wider text-slate-600">
                          <tr>
                            <th className="w-16 px-3.5 py-2.5 text-center">
                              Include
                            </th>
                            <th className="px-3.5 py-2.5">Column</th>
                            <th className="px-3.5 py-2.5">Inferred Type</th>
                            <th className="px-3.5 py-2.5 text-center">Nulls</th>
                            <th className="px-3.5 py-2.5 text-right">Unique</th>
                            <th className="px-3.5 py-2.5">Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-200">
                          {filteredColumns.length === 0 ? (
                            <tr>
                              <td
                                colSpan={6}
                                className="px-4 py-8 text-center text-xs text-slate-500"
                              >
                                No columns match the current filter.{" "}
                                <button
                                  type="button"
                                  onClick={() => {
                                    setColumnFilter("all");
                                    setColumnSearch("");
                                  }}
                                  className="font-semibold text-blue-600 hover:underline focus:outline-none"
                                >
                                  Clear filters
                                </button>
                              </td>
                            </tr>
                          ) : (
                            filteredColumns.map((c) => {
                              const nullPct = c.null_pct ?? 0;
                              const isTarget = c.name === targetColumn;
                              const isExcluded = excludedColumns.includes(
                                c.name
                              );
                              const isOverriddenToxic =
                                c.is_toxic && !isExcluded;

                              return (
                                <tr
                                  key={c.name}
                                  className={`transition ${
                                    isTarget
                                      ? "bg-emerald-50/40 hover:bg-emerald-50/70"
                                      : isExcluded
                                      ? "bg-slate-50/80 opacity-65 hover:opacity-90"
                                      : c.is_toxic
                                      ? "bg-rose-50/40 hover:bg-rose-50/70"
                                      : "bg-white hover:bg-slate-50/80"
                                  }`}
                                >
                                  <td className="px-3.5 py-2.5 text-center">
                                    <input
                                      type="checkbox"
                                      checked={!isExcluded}
                                      disabled={isTarget}
                                      onChange={() =>
                                        handleToggleInclude(c.name)
                                      }
                                      title={
                                        isTarget
                                          ? "Target column cannot be excluded"
                                          : isExcluded
                                          ? "Click to include this column"
                                          : "Click to exclude this column"
                                      }
                                      className="h-4 w-4 cursor-pointer rounded border-slate-300 accent-blue-600 disabled:cursor-not-allowed disabled:accent-emerald-600"
                                    />
                                  </td>

                                  <td className="px-3.5 py-2.5 font-semibold text-slate-900">
                                    <span
                                      className={
                                        isExcluded
                                          ? "line-through text-slate-500"
                                          : ""
                                      }
                                    >
                                      {c.name}
                                    </span>
                                  </td>

                                  <td className="px-3.5 py-2.5 capitalize text-slate-600">
                                    {c.inferred_type || c.dtype}
                                  </td>

                                  <td className="px-3.5 py-2.5 tabular-nums text-slate-600">
                                    <div className="flex items-center justify-center gap-2.5">
                                      <span className="w-16 text-right">
                                        {c.null_count} ({nullPct}%)
                                      </span>
                                      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-200/80">
                                        <div
                                          className={`h-full rounded-full ${
                                            nullPct > 20
                                              ? "bg-rose-500"
                                              : nullPct > 0
                                              ? "bg-amber-500"
                                              : "bg-transparent"
                                          }`}
                                          style={{
                                            width:
                                              nullPct > 0
                                                ? `${Math.min(
                                                    Math.max(nullPct, 12),
                                                    100
                                                  )}%`
                                                : "0%",
                                          }}
                                        />
                                      </div>
                                    </div>
                                  </td>

                                  <td className="px-3.5 py-2.5 text-right tabular-nums text-slate-600">
                                    {c.unique_count}
                                  </td>

                                  <td className="px-3.5 py-2.5 text-xs font-semibold">
                                    <div className="flex flex-wrap items-center gap-1.5">
                                      {isTarget && (
                                        <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-emerald-800">
                                          Target
                                        </span>
                                      )}

                                      {c.is_toxic ? (
                                        <span className="rounded-full bg-rose-100 px-2.5 py-0.5 text-rose-700">
                                          Toxic
                                          {c.toxic_reason
                                            ? ` (${c.toxic_reason})`
                                            : ""}
                                        </span>
                                      ) : !isTarget ? (
                                        <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-emerald-800">
                                          Healthy
                                        </span>
                                      ) : null}

                                      {isExcluded && (
                                        <span className="rounded-full bg-slate-200 px-2 py-0.5 text-slate-700">
                                          Excluded
                                        </span>
                                      )}

                                      {isOverriddenToxic && !isTarget && (
                                        <span className="rounded-full bg-amber-100 px-2 py-0.5 text-amber-800">
                                          Override Kept
                                        </span>
                                      )}
                                    </div>
                                  </td>
                                </tr>
                              );
                            })
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Live-Synced Dataset Preview (First 5 Rows) */}
                  {profile.preview && profile.preview.length > 0 && (
                    <div className="mt-6">
                      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                        <h4 className="text-sm font-semibold text-slate-800">
                          Dataset Preview (First 5 Rows)
                        </h4>
                        <div className="flex items-center gap-3 text-[11px] text-slate-500">
                          {targetColumn && (
                            <span className="inline-flex items-center gap-1.5">
                              <span className="h-2 w-2 rounded-full bg-emerald-500" />
                              Target column
                            </span>
                          )}
                          {excludedColumns.length > 0 && (
                            <span className="inline-flex items-center gap-1.5">
                              <span className="h-2 w-2 rounded-full bg-slate-300" />
                              Dimmed = Excluded
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="overflow-x-auto rounded-lg border border-slate-200">
                        <table className="w-full border-collapse text-left text-xs">
                          <thead className="bg-slate-100/80 font-semibold text-slate-600">
                            <tr>
                              {previewColumns.map((col) => {
                                const isTarget = col === targetColumn;
                                const isExcluded =
                                  excludedColumns.includes(col);
                                return (
                                  <th
                                    key={col}
                                    className={`px-3.5 py-2.5 transition ${
                                      isTarget
                                        ? "bg-emerald-50 text-emerald-800"
                                        : isExcluded
                                        ? "text-slate-400 line-through opacity-50"
                                        : ""
                                    }`}
                                  >
                                    <div className="inline-flex items-center gap-1.5">
                                      <span>{col}</span>
                                      {isTarget && (
                                        <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-emerald-800">
                                          Target
                                        </span>
                                      )}
                                    </div>
                                  </th>
                                );
                              })}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-200">
                            {profile.preview.map((row, idx) => (
                              <tr
                                key={idx}
                                className="transition hover:bg-slate-50/80"
                              >
                                {previewColumns.map((col) => {
                                  const val = row[col];
                                  const isTarget = col === targetColumn;
                                  const isExcluded =
                                    excludedColumns.includes(col);
                                  return (
                                    <td
                                      key={col}
                                      className={`px-3.5 py-2 tabular-nums transition ${
                                        isTarget
                                          ? "bg-emerald-50/40 font-medium text-emerald-950"
                                          : isExcluded
                                          ? "text-slate-400 opacity-40"
                                          : ""
                                      }`}
                                    >
                                      {val === "NULL" ||
                                      val === null ||
                                      val === undefined ? (
                                        <span className="rounded bg-rose-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-rose-700">
                                          NULL
                                        </span>
                                      ) : (
                                        String(val)
                                      )}
                                    </td>
                                  );
                                })}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {/* Step 2 Pipeline Handoff Footer */}
                  <div className="mt-6 flex flex-col justify-between gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center">
                    <div className="flex items-center gap-2 text-xs">
                      <span
                        className={`h-2 w-2 shrink-0 rounded-full ${
                          isReadyForStep2 ? "bg-emerald-500" : "bg-slate-300"
                        }`}
                      />
                      <span
                        className={
                          isReadyForStep2
                            ? "font-medium text-emerald-700"
                            : "text-slate-500"
                        }
                      >
                        {step2StatusText}
                      </span>
                    </div>

                    <button
                      type="button"
                      disabled={!isReadyForStep2}
                      onClick={() => setActiveStep(2)}
                      className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400"
                    >
                      <span>Proceed to Clean &amp; Resolve</span>
                      <span aria-hidden="true">&rarr;</span>
                    </button>
                  </div>
                </div>
              )}

              {/* Initial Empty State with One-Click Sample CSV */}
              {!profile && !loading && (
                <div className="rounded-xl border border-dashed border-slate-200 bg-white/60 px-6 py-12 text-center">
                  <p className="text-sm font-medium text-slate-700">
                    No dataset loaded yet
                  </p>
                  <p className="mt-1 text-xs text-slate-400">
                    Upload a CSV file above, pick a previously profiled dataset
                    from the sidebar, or test the pipeline with built-in sample
                    data.
                  </p>
                  <button
                    type="button"
                    onClick={handleTrySample}
                    className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 shadow-2xs transition hover:border-blue-300 hover:bg-blue-50/50 hover:text-blue-700 focus:outline-none"
                  >
                    Try Sample CSV (12 rows)
                  </button>
                </div>
              )}
            </>
          )}

          {/* STEP 2: Clean & Resolve */}
          {activeStep === 2 && (
            <CleanResolveStep
              dataset={profile}
              apiBase={API_BASE}
              onBack={() => setActiveStep(1)}
              onComplete={handleCleanComplete}
              onProceedToTrain={() => setActiveStep(3)}
            />
          )}

          {/* STEP 3: Outliers & Preprocess */}
          {activeStep === 3 && profile && (
            <PreprocessOutliersStep
              dataset={{ ...profile, id: profile.dataset_id }}
              apiBase={API_BASE}
              onBack={() => setActiveStep(2)}
              onNext={() => setActiveStep(4)}
              onPreprocessComplete={handlePreprocessComplete}
            />
          )}

          {/* STEP 4: Placeholder until Module 4 (Train & Benchmark) is implemented */}
          {activeStep === 4 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-8 shadow-xs">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900">
                    Train &amp; Benchmark (Module 4 Next)
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    <strong className="font-medium text-slate-700">
                      {profile?.filename}
                    </strong>{" "}
                    is cleaned, preprocessed, and saved in Supabase Storage. The
                    A/B feature scaling comparator and Scikit-Learn benchmarking
                    pipeline will connect here next.
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => setActiveStep(3)}
                    className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    ← Back to 3. Outliers &amp; Preprocess
                  </button>
                  {latestExportUrl && (
                    <a
                      href={latestExportUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
                    >
                      Download Latest CSV
                    </a>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}