import { useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const PIPELINE_STEPS = [
  { id: 1, name: "Profile & Configure", status: "current" },
  { id: 2, name: "Clean & Resolve", status: "upcoming" },
  { id: 3, name: "Train & Benchmark", status: "upcoming" },
  { id: 4, name: "Leaderboard & Export", status: "upcoming" },
];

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

export default function App() {
  const [file, setFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [profile, setProfile] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [loadingDatasets, setLoadingDatasets] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copiedId, setCopiedId] = useState(false);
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

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/api/profile`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to profile CSV.");
      }
      setProfile(data);
      fetchDatasets();
    } catch (err) {
      setError(
        err.message || "Upload failed. Ensure FastAPI is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleSelectRecent = (item) => {
    const pj = item.profile_json;
    if (!pj || !Array.isArray(pj.columns)) {
      setError(
        `"${item.filename}" was uploaded before profile snapshots were enabled. Upload a fresh CSV to view its stored profile.`
      );
      return;
    }
    setError("");
    setCopiedId(false);
    setProfile({
      dataset_id: item.id,
      filename: item.filename,
      row_count: item.row_count,
      col_count: item.col_count,
      columns: pj.columns || [],
      toxic_columns: pj.toxic_columns || item.toxic_columns || [],
      preview: pj.preview || [],
      target_column: item.target_column || null,
    });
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

  // Compute dataset completeness % and preserve original CSV column order for preview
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

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 antialiased">
      {/* Sticky Top Navbar & 4-Step Pipeline Stepper */}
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
            {PIPELINE_STEPS.map((step, idx) => (
              <div key={step.id} className="flex items-center gap-2">
                <div
                  className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium ${
                    step.status === "current"
                      ? "bg-blue-600 text-white shadow-xs"
                      : "bg-slate-100 text-slate-500"
                  }`}
                >
                  <span className="font-bold">{step.id}.</span>
                  <span>{step.name}</span>
                </div>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <span className="hidden text-slate-300 md:inline">&rarr;</span>
                )}
              </div>
            ))}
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
                  const timestamp = formatTimestamp(ds.created_at);

                  return (
                    <li key={ds.id}>
                      <button
                        type="button"
                        onClick={() => handleSelectRecent(ds)}
                        className={`w-full rounded-lg border p-2.5 text-left transition focus:outline-none ${
                          isSelected
                            ? "border-blue-500 bg-blue-50/60 ring-1 ring-blue-500/20"
                            : "border-slate-200 hover:border-slate-300 hover:bg-slate-50"
                        }`}
                      >
                        <div className="truncate text-xs font-semibold text-slate-800">
                          {ds.filename}
                        </div>
                        <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] text-slate-500">
                          <span className="truncate tabular-nums">
                            {ds.row_count} &times; {ds.col_count}
                            {timestamp ? ` · ${timestamp}` : ""}
                          </span>
                          {ds.target_column ? (
                            <span className="shrink-0 rounded bg-emerald-50 px-1.5 py-0.5 font-medium text-emerald-700">
                              Target: {ds.target_column}
                            </span>
                          ) : !hasSnapshot ? (
                            <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 text-slate-500">
                              Legacy
                            </span>
                          ) : null}
                        </div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </aside>

        {/* Right Workspace: Upload + Profile Display */}
        <section className="space-y-6 lg:col-span-9">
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
                    Drag and drop a CSV file here, or{" "}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        fileInputRef.current?.click();
                      }}
                      className="font-semibold text-blue-600 underline-offset-2 hover:underline focus:outline-none"
                    >
                      browse from disk
                    </button>{" "}
                    to inspect schema, missing values, and toxic features.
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

          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
              {error}
            </div>
          )}

          {/* Profile Results Card */}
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

                {profile.target_column && (
                  <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                    Target: {profile.target_column}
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

              {/* Column Health Table */}
              <div className="mt-6">
                <h4 className="mb-2.5 text-sm font-semibold text-slate-800">
                  Column Health Summary
                </h4>
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full border-collapse text-left text-sm">
                    <thead className="bg-slate-100/80 text-xs font-semibold uppercase tracking-wider text-slate-600">
                      <tr>
                        <th className="px-3.5 py-2.5">Column</th>
                        <th className="px-3.5 py-2.5">Inferred Type</th>
                        <th className="px-3.5 py-2.5 text-center">Nulls</th>
                        <th className="px-3.5 py-2.5 text-right">Unique</th>
                        <th className="px-3.5 py-2.5">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {profile.columns.map((c) => {
                        const nullPct = c.null_pct ?? 0;
                        return (
                          <tr
                            key={c.name}
                            className={
                              c.is_toxic
                                ? "bg-rose-50/40 transition hover:bg-rose-50/70"
                                : "bg-white transition hover:bg-slate-50/80"
                            }
                          >
                            <td className="px-3.5 py-2.5 font-semibold text-slate-900">
                              {c.name}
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
              ? `${Math.min(Math.max(nullPct, 12), 100)}%`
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
                              {c.is_toxic ? (
                                <span className="rounded-full bg-rose-100 px-2.5 py-0.5 text-rose-700">
                                  Toxic
                                  {c.toxic_reason ? ` (${c.toxic_reason})` : ""}
                                </span>
                              ) : (
                                <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-emerald-800">
                                  Healthy
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* First 5 Rows Preview (Preserving Original CSV Column Order) */}
              {profile.preview && profile.preview.length > 0 && (
                <div className="mt-6">
                  <h4 className="mb-2.5 text-sm font-semibold text-slate-800">
                    Dataset Preview (First 5 Rows)
                  </h4>
                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead className="bg-slate-100/80 font-semibold text-slate-600">
                        <tr>
                          {previewColumns.map((col) => (
                            <th key={col} className="px-3.5 py-2.5">
                              {col}
                            </th>
                          ))}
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
                              return (
                                <td
                                  key={col}
                                  className="px-3.5 py-2 tabular-nums"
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
            </div>
          )}

          {/* Initial Empty State */}
          {!profile && !loading && (
            <div className="rounded-xl border border-dashed border-slate-200 bg-white/60 px-6 py-12 text-center">
              <p className="text-sm font-medium text-slate-600">
                No dataset loaded yet
              </p>
              <p className="mt-1 text-xs text-slate-400">
                Upload a CSV file above or pick a previously profiled dataset from the sidebar.
              </p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}