import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const CLASSIFICATION_ALGORITHMS = [
  {
    value: "logistic_regression",
    label: "Logistic Regression",
    hint: "Gradient-based — usually benefits from feature scaling",
  },
  {
    value: "knn",
    label: "K-Nearest Neighbors (KNN)",
    hint: "Distance-based — strongly sensitive to feature scales",
  },
  {
    value: "decision_tree",
    label: "Decision Tree",
    hint: "Split-threshold model — typically scale-invariant",
  },
  {
    value: "random_forest",
    label: "Random Forest",
    hint: "Ensemble of 100 trees — strong nonlinear baseline, scale-invariant",
  },
];

const REGRESSION_ALGORITHMS = [
  {
    value: "linear_regression",
    label: "Linear Regression",
    hint: "Linear model — scaling stabilizes feature magnitudes",
  },
  {
    value: "knn",
    label: "K-Nearest Neighbors (KNN)",
    hint: "Distance-based — strongly sensitive to feature scales",
  },
  {
    value: "decision_tree",
    label: "Decision Tree",
    hint: "Split-threshold model — typically scale-invariant",
  },
  {
    value: "random_forest",
    label: "Random Forest",
    hint: "Ensemble of 100 trees — strong nonlinear baseline, scale-invariant",
  },
];

const SHORT_SCALER_NAMES = {
  none: "No Scaling",
  standard: "StandardScaler",
  minmax: "MinMaxScaler",
};

const SCALER_OPTIONS = [
  { value: "standard", label: "StandardScaler (Z-Score)" },
  { value: "minmax", label: "MinMaxScaler (0–1)" },
  { value: "none", label: "No Scaling (Raw)" },
];

const ALGORITHM_LABELS = {
  logistic_regression: "Logistic Regression",
  linear_regression: "Linear Regression",
  knn: "K-Nearest Neighbors",
  decision_tree: "Decision Tree",
  random_forest: "Random Forest",
};

const STAGE_FILTERS = [
  { id: "all", label: "All Runs" },
  { id: "benchmark", label: "Benchmark" },
  { id: "scaling_compare", label: "Scaling Compare" },
  { id: "baseline_train", label: "Baseline Train" },
];

const STAGE_BADGES = {
  benchmark: {
    label: "Benchmark",
    tone: "bg-violet-50 text-violet-700 ring-violet-600/20",
  },
  scaling_compare: {
    label: "Scaling Compare",
    tone: "bg-indigo-50 text-indigo-700 ring-indigo-600/20",
  },
  baseline_train: {
    label: "Baseline Train",
    tone: "bg-sky-50 text-sky-700 ring-sky-600/20",
  },
};

function formatRunTimestamp(isoString) {
  if (!isoString) return "—";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function formatMetric(value, decimals = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return Number(value).toFixed(decimals);
}

function formatDelta(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  const num = Number(value);
  if (num === 0) return "0.0000";
  return `${num > 0 ? "+" : ""}${num.toFixed(4)}`;
}

export default function TrainBenchmarkStep({
  dataset,
  apiBase,
  inferredTask,
  latestExportUrl,
  onBack,
}) {
  const isRegression = inferredTask?.label === "Regression";
  const algorithmOptions = isRegression
    ? REGRESSION_ALGORITHMS
    : CLASSIFICATION_ALGORITHMS;

  const [algorithm, setAlgorithm] = useState(
    isRegression ? "linear_regression" : "logistic_regression"
  );
  const [testSize, setTestSize] = useState(0.2);
  const [logToDb, setLogToDb] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [comparison, setComparison] = useState(null);

  const [activeMode, setActiveMode] = useState("scaling");
  const [benchmarkScaler, setBenchmarkScaler] = useState("standard");
  const [benchmarkTestSize, setBenchmarkTestSize] = useState(0.2);
  const [benchmarkLogToDb, setBenchmarkLogToDb] = useState(true);
  const [benchmarkLoading, setBenchmarkLoading] = useState(false);
  const [benchmarkError, setBenchmarkError] = useState("");
  const [benchmark, setBenchmark] = useState(null);

  const [experiments, setExperiments] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [stageFilter, setStageFilter] = useState("all");

  const fetchExperiments = useCallback(async () => {
    if (!dataset?.dataset_id) return;
    setHistoryLoading(true);
    setHistoryError("");

    try {
      const query =
        stageFilter !== "all"
          ? `?experiment_stage=${encodeURIComponent(stageFilter)}`
          : "";
      const res = await fetch(
        `${apiBase}/api/datasets/${dataset.dataset_id}/experiments${query}`
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Failed to load experiment history.");
      }
      setExperiments(Array.isArray(data.experiments) ? data.experiments : []);
    } catch (err) {
      setHistoryError(
        err.message || "Could not load experiment history from backend."
      );
    } finally {
      setHistoryLoading(false);
    }
  }, [apiBase, dataset?.dataset_id, stageFilter]);

  useEffect(() => {
    fetchExperiments();
  }, [fetchExperiments]);

  // Reset form state cleanly if user selects a different dataset or target type
  useEffect(() => {
    setAlgorithm(isRegression ? "linear_regression" : "logistic_regression");
    setComparison(null);
    setError("");
    setBenchmark(null);
    setBenchmarkError("");
  }, [dataset?.dataset_id, isRegression]);

  const selectedAlgoInfo = useMemo(
    () => algorithmOptions.find((opt) => opt.value === algorithm),
    [algorithmOptions, algorithm]
  );

  const handleRunComparison = async () => {
    if (!dataset?.dataset_id) return;
    setLoading(true);
    setError("");

    try {
      const res = await fetch(
        `${apiBase}/api/datasets/${dataset.dataset_id}/scaling-compare`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            algorithm,
            test_size: Number(testSize),
            log_to_db: logToDb,
          }),
        }
      );

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Scaling comparison failed.");
      }

      setComparison(data);
      if (data.logged_runs > 0) {
        fetchExperiments();
      }
    } catch (err) {
      setError(
        err.message ||
          "Could not run scaling comparison. Ensure FastAPI is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleRunBenchmark = async () => {
    if (!dataset?.dataset_id) return;
    setBenchmarkLoading(true);
    setBenchmarkError("");

    try {
      const res = await fetch(
        `${apiBase}/api/datasets/${dataset.dataset_id}/benchmark`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scaler: benchmarkScaler,
            test_size: Number(benchmarkTestSize),
            log_to_db: benchmarkLogToDb,
          }),
        }
      );

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Algorithm benchmarking failed.");
      }

      setBenchmark(data);
      if (data.logged_runs > 0) {
        fetchExperiments();
      }
    } catch (err) {
      setBenchmarkError(
        err.message ||
          "Could not run algorithm benchmark. Ensure FastAPI is running on port 8000."
      );
    } finally {
      setBenchmarkLoading(false);
    }
  };

  const benchmarkChartData = useMemo(() => {
    if (!benchmark?.results) return [];
    return benchmark.results.map((run) => ({
      name: run.algorithm_label,
      algorithm: run.algorithm,
      f1: run.metrics?.f1 ?? null,
      accuracy: run.metrics?.accuracy ?? null,
      r2: run.metrics?.r2 ?? null,
      rmse: run.metrics?.rmse ?? null,
      elapsed_ms: run.elapsed_ms,
    }));
  }, [benchmark]);

  const isBenchmarkClassification = benchmark?.task_type === "classification";
  const benchmarkUsesRmse = benchmark?.primary_metric === "rmse";

  const bestBenchmarkScore = useMemo(() => {
    if (!benchmark) return null;
    if (benchmarkUsesRmse) {
      const bestRow = benchmark.results?.find((r) => r.is_best);
      return bestRow?.metrics?.rmse ?? null;
    }
    return benchmark.best_primary_score;
  }, [benchmark, benchmarkUsesRmse]);

  const fastestBenchmarkRun = useMemo(() => {
    if (!benchmark?.results?.length) return null;
    return benchmark.results.reduce((fastest, run) =>
      run.elapsed_ms < fastest.elapsed_ms ? run : fastest
    );
  }, [benchmark]);

  const chartData = useMemo(() => {
    if (!comparison?.results) return [];
    return comparison.results.map((run) => ({
      name: SHORT_SCALER_NAMES[run.scaler] || run.scaler_label,
      scaler: run.scaler,
      f1: run.metrics?.f1 ?? null,
      accuracy: run.metrics?.accuracy ?? null,
      r2: run.metrics?.r2 ?? null,
      rmse: run.metrics?.rmse ?? null,
      mae: run.metrics?.mae ?? null,
      elapsed_ms: run.elapsed_ms,
    }));
  }, [comparison]);

  const isClassificationResult = comparison?.task_type === "classification";
  const usesRmseFallback = comparison?.primary_metric === "rmse";

  const bestDisplayedScore = useMemo(() => {
    if (!comparison) return null;
    if (usesRmseFallback) {
      const bestRow = comparison.results?.find((r) => r.is_best);
      return bestRow?.metrics?.rmse ?? null;
    }
    return comparison.best_primary_score;
  }, [comparison, usesRmseFallback]);

  return (
    <div className="space-y-6">
      {/* Step 4 Mode Switcher */}
      <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-xs">
        <button
          type="button"
          onClick={() => setActiveMode("scaling")}
          className={`rounded-lg px-4 py-2 text-xs font-semibold transition focus:outline-none ${
            activeMode === "scaling"
              ? "bg-blue-600 text-white shadow-xs"
              : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
          }`}
        >
          A/B Scaling Comparator
        </button>
        <button
          type="button"
          onClick={() => setActiveMode("benchmark")}
          className={`rounded-lg px-4 py-2 text-xs font-semibold transition focus:outline-none ${
            activeMode === "benchmark"
              ? "bg-blue-600 text-white shadow-xs"
              : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
          }`}
        >
          Multi-Algorithm Benchmark (4 Models)
        </button>
      </div>

      {/* MODE 1: A/B Feature Scaling Comparator */}
      {activeMode === "scaling" && (
        <>
          {/* Main Control Card */}
          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-lg font-bold text-slate-900">
                    4. Train &amp; A/B Feature Scaling Comparator
                  </h2>
                  <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 ring-1 ring-inset ring-indigo-600/20">
                    Leakage-Free Pipeline
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-500">
                  Compare <strong className="text-slate-700">No Scaling</strong>,{" "}
                  <strong className="text-slate-700">StandardScaler</strong>, and{" "}
                  <strong className="text-slate-700">MinMaxScaler</strong> on one
                  shared train/test split for{" "}
                  <strong className="font-semibold text-slate-700">
                    {dataset?.filename}
                  </strong>
                  {dataset?.target_column ? (
                    <>
                      {" "}
                      (target:{" "}
                      <span className="font-mono font-semibold text-emerald-700">
                        {dataset.target_column}
                      </span>
                      )
                    </>
                  ) : null}
                  .
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={onBack}
                  className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 focus:outline-none"
                >
                  &larr; Back to Step 3
                </button>
                {latestExportUrl && (
                  <a
                    href={latestExportUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
                  >
                    Download Latest CSV
                  </a>
                )}
              </div>
            </div>

            {/* Experiment Controls */}
            <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-12 md:items-end">
              <div className="md:col-span-5">
                <label
                  htmlFor="scaling-algorithm-select"
                  className="block text-xs font-semibold text-slate-700"
                >
                  Algorithm ({isRegression ? "Regression" : "Classification"})
                </label>
                <select
                  id="scaling-algorithm-select"
                  value={algorithm}
                  onChange={(e) => setAlgorithm(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-2xs transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 focus:outline-none"
                >
                  {algorithmOptions.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                {selectedAlgoInfo && (
                  <p className="mt-1 text-[11px] text-slate-500">
                    {selectedAlgoInfo.hint}
                  </p>
                )}
              </div>

              <div className="md:col-span-3">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="test-size-range"
                    className="text-xs font-semibold text-slate-700"
                  >
                    Test Split
                  </label>
                  <span className="font-mono text-xs font-semibold tabular-nums text-blue-700">
                    {Math.round(testSize * 100)}% test /{" "}
                    {Math.round((1 - testSize) * 100)}% train
                  </span>
                </div>
                <input
                  id="test-size-range"
                  type="range"
                  min="0.1"
                  max="0.5"
                  step="0.05"
                  value={testSize}
                  onChange={(e) => setTestSize(Number(e.target.value))}
                  className="mt-2.5 w-full cursor-pointer accent-blue-600"
                />
                <div className="mt-0.5 flex justify-between text-[10px] tabular-nums text-slate-400">
                  <span>10%</span>
                  <span>30%</span>
                  <span>50%</span>
                </div>
              </div>

              <div className="flex flex-col justify-between gap-2.5 md:col-span-4 md:items-end">
                <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
                  <input
                    type="checkbox"
                    checked={logToDb}
                    onChange={(e) => setLogToDb(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 accent-blue-600"
                  />
                  <span>Log 3 runs to Supabase</span>
                </label>

                <button
                  type="button"
                  onClick={handleRunComparison}
                  disabled={loading || !dataset?.target_column}
                  className="w-full rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-300 md:w-auto"
                >
                  {loading
                    ? "Running A/B Comparison..."
                    : "Run A/B Scaling Comparison"}
                </button>
              </div>
            </div>

            {!dataset?.target_column && (
              <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-800">
                Save a target column in Step 1 before running scaling comparisons.
              </div>
            )}

            {error && (
              <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
                {error}
              </div>
            )}
          </div>

          {/* Results Area */}
          {comparison ? (
            <div className="space-y-6">
              {/* Split & Logging Metadata Bar */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs shadow-xs">
                <div className="flex flex-wrap items-center gap-2 text-slate-600">
                  <span className="rounded-md bg-slate-100 px-2 py-0.5 font-semibold text-slate-800">
                    {comparison.algorithm_label}
                  </span>
                  <span className="capitalize text-slate-500">
                    {comparison.task_type} &middot; {comparison.task_detail}
                  </span>
                  <span className="tabular-nums text-slate-500">
                    &middot; {comparison.train_rows} train /{" "}
                    {comparison.test_rows} test rows
                    {comparison.stratified ? " (stratified)" : ""}
                  </span>
                  <span className="text-slate-400">
                    &middot; Source: {comparison.source_bucket}
                  </span>
                </div>

                <div>
                  {comparison.logging_warning ? (
                    <span className="rounded-full bg-amber-50 px-2.5 py-0.5 font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                      {comparison.logging_warning}
                    </span>
                  ) : comparison.logged_runs > 0 ? (
                    <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                      Logged {comparison.logged_runs} runs to experiment_logs
                    </span>
                  ) : (
                    <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-600">
                      Dry run (not logged)
                    </span>
                  )}
                </div>
              </div>

              {/* 3 Summary KPI Cards */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-emerald-700">
                    Recommended Scaler
                  </div>
                  <div className="mt-1 text-lg font-bold text-slate-900">
                    {comparison.best_scaler_label || "—"}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-600">
                    {comparison.all_tied
                      ? "All 3 scalers tied — defaulting to simplest pipeline."
                      : `Highest ${comparison.primary_metric?.toUpperCase()} on the shared test split.`}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    Best {comparison.primary_metric?.toUpperCase()}
                  </div>
                  <div className="mt-1 text-2xl font-bold tabular-nums text-blue-700">
                    {formatMetric(bestDisplayedScore)}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Evaluated strictly on held-out test rows (no leakage).
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    Score Spread (Max &minus; Min)
                  </div>
                  <div className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
                    {formatMetric(comparison.score_spread)}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">
                    {comparison.all_tied
                      ? "Zero variance across scalers on this split."
                      : "Performance gap caused purely by feature scaling."}
                  </p>
                </div>
              </div>

              {/* Recharts Bar Chart Card */}
              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Scaling Impact Chart
                    </h3>
                    <p className="text-xs text-slate-500">
                      {isClassificationResult
                        ? "Weighted F1 and Accuracy across all three scaling strategies (0.0 – 1.0)"
                        : usesRmseFallback
                        ? "RMSE across all three scaling strategies (lower is better)"
                        : "R² score across all three scaling strategies (higher is better)"}
                    </p>
                  </div>
                  <span className="font-mono text-[11px] text-slate-400">
                    Comparison ID: {comparison.comparison_id?.slice(0, 8)}…
                  </span>
                </div>

                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={chartData}
                      margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="name"
                        tick={{ fontSize: 12, fill: "#475569" }}
                      />
                      <YAxis
                        domain={
                          isClassificationResult ? [0, 1] : ["auto", "auto"]
                        }
                        tick={{ fontSize: 12, fill: "#475569" }}
                      />
                      <Tooltip
                        formatter={(val, name) => [formatMetric(val), name]}
                        contentStyle={{
                          borderRadius: "0.75rem",
                          borderColor: "#e2e8f0",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />

                      {isClassificationResult ? (
                        <>
                          <Bar
                            dataKey="f1"
                            name="Weighted F1"
                            fill="#2563eb"
                            radius={[6, 6, 0, 0]}
                            maxBarSize={56}
                          />
                          <Bar
                            dataKey="accuracy"
                            name="Accuracy"
                            fill="#10b981"
                            radius={[6, 6, 0, 0]}
                            maxBarSize={56}
                          />
                        </>
                      ) : usesRmseFallback ? (
                        <Bar
                          dataKey="rmse"
                          name="RMSE"
                          fill="#0284c7"
                          radius={[6, 6, 0, 0]}
                          maxBarSize={64}
                        />
                      ) : (
                        <Bar
                          dataKey="r2"
                          name="R² Score"
                          fill="#2563eb"
                          radius={[6, 6, 0, 0]}
                          maxBarSize={64}
                        />
                      )}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Side-by-Side Metrics Table */}
              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
                <h3 className="mb-3 text-sm font-semibold text-slate-900">
                  Detailed Metric Breakdown
                </h3>
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="bg-slate-100/80 font-semibold uppercase tracking-wider text-slate-600">
                      <tr>
                        <th className="px-4 py-2.5">Scaler</th>
                        {isClassificationResult ? (
                          <>
                            <th className="px-4 py-2.5 text-right">F1</th>
                            <th className="px-4 py-2.5 text-right">Accuracy</th>
                            <th className="px-4 py-2.5 text-right">Precision</th>
                            <th className="px-4 py-2.5 text-right">Recall</th>
                          </>
                        ) : (
                          <>
                            <th className="px-4 py-2.5 text-right">R²</th>
                            <th className="px-4 py-2.5 text-right">RMSE</th>
                            <th className="px-4 py-2.5 text-right">MAE</th>
                          </>
                        )}
                        <th className="px-4 py-2.5 text-right">Delta vs None</th>
                        <th className="px-4 py-2.5 text-right">Fit Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {comparison.results.map((run) => {
                        const delta = run.delta_vs_none;
                        const deltaTone =
                          delta > 0
                            ? "text-emerald-700 font-semibold"
                            : delta < 0
                            ? "text-rose-600 font-semibold"
                            : "text-slate-500";

                        return (
                          <tr
                            key={run.scaler}
                            className={
                              run.is_best
                                ? "bg-emerald-50/40 font-medium"
                                : "bg-white hover:bg-slate-50/70"
                            }
                          >
                            <td className="px-4 py-3 text-slate-900">
                              <div className="flex items-center gap-2">
                                <span className="font-semibold">
                                  {run.scaler_label}
                                </span>
                                {run.is_best && (
                                  <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                                    Best
                                  </span>
                                )}
                              </div>
                            </td>

                            {isClassificationResult ? (
                              <>
                                <td className="px-4 py-3 text-right font-semibold tabular-nums text-slate-900">
                                  {formatMetric(run.metrics?.f1)}
                                </td>
                                <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                  {formatMetric(run.metrics?.accuracy)}
                                </td>
                                <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                  {formatMetric(run.metrics?.precision)}
                                </td>
                                <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                  {formatMetric(run.metrics?.recall)}
                                </td>
                              </>
                            ) : (
                              <>
                                <td className="px-4 py-3 text-right font-semibold tabular-nums text-slate-900">
                                  {formatMetric(run.metrics?.r2)}
                                </td>
                                <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                  {formatMetric(run.metrics?.rmse)}
                                </td>
                                <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                  {formatMetric(run.metrics?.mae)}
                                </td>
                              </>
                            )}

                            <td
                              className={`px-4 py-3 text-right tabular-nums ${deltaTone}`}
                            >
                              {run.scaler === "none"
                                ? "Baseline"
                                : formatDelta(delta)}
                            </td>
                            <td className="px-4 py-3 text-right tabular-nums text-slate-500">
                              {run.elapsed_ms} ms
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-200 bg-white/70 px-6 py-10 text-center">
              <p className="text-sm font-medium text-slate-700">
                Ready to benchmark feature scaling
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Pick an algorithm above and click{" "}
                <strong className="font-semibold text-slate-700">
                  Run A/B Scaling Comparison
                </strong>{" "}
                to fit all three scalers on the same split and chart the results.
              </p>
            </div>
          )}
        </>
      )}

      {/* MODE 2: Multi-Algorithm Benchmark */}
      {activeMode === "benchmark" && (
        <>
          {/* Multi-Algorithm Benchmark Control Card */}
          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-lg font-bold text-slate-900">
                    4. Multi-Algorithm Benchmark
                  </h2>
                  <span className="rounded-full bg-violet-50 px-2.5 py-0.5 text-[11px] font-semibold text-violet-700 ring-1 ring-inset ring-violet-600/20">
                    4 Algorithms &middot; Shared Split
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-500">
                  Train and rank all 4{" "}
                  {isRegression ? "regression" : "classification"} models (
                  {isRegression ? "Linear Regression" : "Logistic Regression"},
                  KNN, Decision Tree, and Random Forest) on identical train/test
                  splits for{" "}
                  <strong className="font-semibold text-slate-700">
                    {dataset?.filename}
                  </strong>
                  .
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={onBack}
                  className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 focus:outline-none"
                >
                  &larr; Back to Step 3
                </button>
                {latestExportUrl && (
                  <a
                    href={latestExportUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
                  >
                    Download Latest CSV
                  </a>
                )}
              </div>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-12 md:items-end">
              <div className="md:col-span-5">
                <label
                  htmlFor="benchmark-scaler-select"
                  className="block text-xs font-semibold text-slate-700"
                >
                  Feature Scaler (Applied Uniformly)
                </label>
                <select
                  id="benchmark-scaler-select"
                  value={benchmarkScaler}
                  onChange={(e) => setBenchmarkScaler(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-2xs transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 focus:outline-none"
                >
                  {SCALER_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <p className="mt-1 text-[11px] text-slate-500">
                  Tip: pick the winning scaler you discovered in the A/B Scaling
                  Comparator tab.
                </p>
              </div>

              <div className="md:col-span-3">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="benchmark-test-size"
                    className="text-xs font-semibold text-slate-700"
                  >
                    Test Split
                  </label>
                  <span className="font-mono text-xs font-semibold tabular-nums text-blue-700">
                    {Math.round(benchmarkTestSize * 100)}% test /{" "}
                    {Math.round((1 - benchmarkTestSize) * 100)}% train
                  </span>
                </div>
                <input
                  id="benchmark-test-size"
                  type="range"
                  min="0.1"
                  max="0.5"
                  step="0.05"
                  value={benchmarkTestSize}
                  onChange={(e) => setBenchmarkTestSize(Number(e.target.value))}
                  className="mt-2.5 w-full cursor-pointer accent-blue-600"
                />
                <div className="mt-0.5 flex justify-between text-[10px] tabular-nums text-slate-400">
                  <span>10%</span>
                  <span>30%</span>
                  <span>50%</span>
                </div>
              </div>

              <div className="flex flex-col justify-between gap-2.5 md:col-span-4 md:items-end">
                <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
                  <input
                    type="checkbox"
                    checked={benchmarkLogToDb}
                    onChange={(e) => setBenchmarkLogToDb(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 accent-blue-600"
                  />
                  <span>Log all 4 runs to Supabase</span>
                </label>

                <button
                  type="button"
                  onClick={handleRunBenchmark}
                  disabled={benchmarkLoading || !dataset?.target_column}
                  className="w-full rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-300 md:w-auto"
                >
                  {benchmarkLoading
                    ? "Benchmarking 4 Models..."
                    : "Run Multi-Algorithm Benchmark"}
                </button>
              </div>
            </div>

            {!dataset?.target_column && (
              <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-800">
                Save a target column in Step 1 before benchmarking algorithms.
              </div>
            )}

            {benchmarkError && (
              <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
                {benchmarkError}
              </div>
            )}
          </div>

          {/* Benchmark Results */}
          {benchmark ? (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs shadow-xs">
                <div className="flex flex-wrap items-center gap-2 text-slate-600">
                  <span className="rounded-md bg-slate-100 px-2 py-0.5 font-semibold text-slate-800">
                    {benchmark.scaler_label}
                  </span>
                  <span className="capitalize text-slate-500">
                    {benchmark.task_type} &middot; {benchmark.task_detail}
                  </span>
                  <span className="tabular-nums text-slate-500">
                    &middot; {benchmark.train_rows} train /{" "}
                    {benchmark.test_rows} test rows
                    {benchmark.stratified ? " (stratified)" : ""}
                  </span>
                </div>

                <div>
                  {benchmark.logging_warning ? (
                    <span className="rounded-full bg-amber-50 px-2.5 py-0.5 font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                      {benchmark.logging_warning}
                    </span>
                  ) : benchmark.logged_runs > 0 ? (
                    <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                      Logged {benchmark.logged_runs} runs to experiment_logs
                    </span>
                  ) : (
                    <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-600">
                      Dry run (not logged)
                    </span>
                  )}
                </div>
              </div>

              {/* 3 Benchmark KPI Cards */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-emerald-700">
                    Top Ranked Model
                  </div>
                  <div className="mt-1 text-lg font-bold text-slate-900">
                    {benchmark.best_algorithm_label || "—"}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-600">
                    {benchmark.all_tied
                      ? "All 4 models tied — fastest fit ranked #1."
                      : `Ranked #1 by ${benchmark.primary_metric?.toUpperCase()} on the shared test split.`}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    Best {benchmark.primary_metric?.toUpperCase()}
                  </div>
                  <div className="mt-1 text-2xl font-bold tabular-nums text-blue-700">
                    {formatMetric(bestBenchmarkScore)}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Spread across 4 models: {formatMetric(benchmark.score_spread)}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    Fastest Fit
                  </div>
                  <div className="mt-1 text-lg font-bold text-slate-900">
                    {fastestBenchmarkRun
                      ? fastestBenchmarkRun.algorithm_label
                      : "—"}
                  </div>
                  <p className="mt-1 text-[11px] tabular-nums text-slate-500">
                    {fastestBenchmarkRun
                      ? `${fastestBenchmarkRun.elapsed_ms} ms total fit + predict`
                      : "—"}
                  </p>
                </div>
              </div>

              {/* Algorithm Comparison Recharts Chart */}
              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Algorithm Benchmark Chart
                    </h3>
                    <p className="text-xs text-slate-500">
                      {isBenchmarkClassification
                        ? "Weighted F1 and Accuracy across all 4 algorithms (ranked best to worst)"
                        : benchmarkUsesRmse
                        ? "RMSE across all 4 algorithms (lower is better)"
                        : "R² score across all 4 algorithms (higher is better)"}
                    </p>
                  </div>
                  <span className="font-mono text-[11px] text-slate-400">
                    Benchmark ID: {benchmark.benchmark_id?.slice(0, 8)}…
                  </span>
                </div>

                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={benchmarkChartData}
                      margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="name"
                        tick={{ fontSize: 12, fill: "#475569" }}
                      />
                      <YAxis
                        domain={
                          isBenchmarkClassification ? [0, 1] : ["auto", "auto"]
                        }
                        tick={{ fontSize: 12, fill: "#475569" }}
                      />
                      <Tooltip
                        formatter={(val, name) => [formatMetric(val), name]}
                        contentStyle={{
                          borderRadius: "0.75rem",
                          borderColor: "#e2e8f0",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />

                      {isBenchmarkClassification ? (
                        <>
                          <Bar
                            dataKey="f1"
                            name="Weighted F1"
                            fill="#7c3aed"
                            radius={[6, 6, 0, 0]}
                            maxBarSize={52}
                          />
                          <Bar
                            dataKey="accuracy"
                            name="Accuracy"
                            fill="#10b981"
                            radius={[6, 6, 0, 0]}
                            maxBarSize={52}
                          />
                        </>
                      ) : benchmarkUsesRmse ? (
                        <Bar
                          dataKey="rmse"
                          name="RMSE"
                          fill="#0284c7"
                          radius={[6, 6, 0, 0]}
                          maxBarSize={56}
                        />
                      ) : (
                        <Bar
                          dataKey="r2"
                          name="R² Score"
                          fill="#7c3aed"
                          radius={[6, 6, 0, 0]}
                          maxBarSize={56}
                        />
                      )}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Ranked Algorithm Table */}
              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
                <h3 className="mb-3 text-sm font-semibold text-slate-900">
                  Ranked Model Leaderboard
                </h3>
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="bg-slate-100/80 font-semibold uppercase tracking-wider text-slate-600">
                      <tr>
                        <th className="w-16 px-4 py-2.5 text-center">Rank</th>
                        <th className="px-4 py-2.5">Algorithm</th>
                        {isBenchmarkClassification ? (
                          <>
                            <th className="px-4 py-2.5 text-right">F1</th>
                            <th className="px-4 py-2.5 text-right">Accuracy</th>
                            <th className="px-4 py-2.5 text-right">Precision</th>
                            <th className="px-4 py-2.5 text-right">Recall</th>
                          </>
                        ) : (
                          <>
                            <th className="px-4 py-2.5 text-right">R²</th>
                            <th className="px-4 py-2.5 text-right">RMSE</th>
                            <th className="px-4 py-2.5 text-right">MAE</th>
                          </>
                        )}
                        <th className="px-4 py-2.5 text-right">Fit Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {benchmark.results.map((run) => (
                        <tr
                          key={run.algorithm}
                          className={
                            run.is_best
                              ? "bg-emerald-50/40 font-medium"
                              : "bg-white hover:bg-slate-50/70"
                          }
                        >
                          <td className="px-4 py-3 text-center font-bold tabular-nums text-slate-700">
                            #{run.rank}
                          </td>
                          <td className="px-4 py-3 text-slate-900">
                            <div className="flex items-center gap-2">
                              <span className="font-semibold">
                                {run.algorithm_label}
                              </span>
                              {run.is_best && (
                                <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                                  Winner
                                </span>
                              )}
                            </div>
                          </td>

                          {isBenchmarkClassification ? (
                            <>
                              <td className="px-4 py-3 text-right font-semibold tabular-nums text-slate-900">
                                {formatMetric(run.metrics?.f1)}
                              </td>
                              <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                {formatMetric(run.metrics?.accuracy)}
                              </td>
                              <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                {formatMetric(run.metrics?.precision)}
                              </td>
                              <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                {formatMetric(run.metrics?.recall)}
                              </td>
                            </>
                          ) : (
                            <>
                              <td className="px-4 py-3 text-right font-semibold tabular-nums text-slate-900">
                                {formatMetric(run.metrics?.r2)}
                              </td>
                              <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                {formatMetric(run.metrics?.rmse)}
                              </td>
                              <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                                {formatMetric(run.metrics?.mae)}
                              </td>
                            </>
                          )}

                          <td className="px-4 py-3 text-right tabular-nums text-slate-500">
                            {run.elapsed_ms} ms
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-200 bg-white/70 px-6 py-10 text-center">
              <p className="text-sm font-medium text-slate-700">
                Ready to benchmark all 4 algorithms
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Choose a scaler above and click{" "}
                <strong className="font-semibold text-slate-700">
                  Run Multi-Algorithm Benchmark
                </strong>{" "}
                to train, rank, and log every model on the same split.
              </p>
            </div>
          )}
        </>
      )}

      {/* Persisted Experiment History (Supabase experiment_logs) */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Experiment History
              </h3>
              <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-slate-600">
                {experiments.length} {experiments.length === 1 ? "run" : "runs"}
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Persisted runs in PostgreSQL (
              <code className="font-mono text-[11px]">experiment_logs</code>)
              for{" "}
              <strong className="font-medium text-slate-700">
                {dataset?.filename}
              </strong>
              .
            </p>
          </div>

          <button
            type="button"
            onClick={fetchExperiments}
            disabled={historyLoading}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 focus:outline-none disabled:opacity-50"
          >
            {historyLoading ? "Refreshing..." : "Refresh"}
          </button>
        </div>

        {/* Stage Filter Pills */}
        <div className="mt-4 flex flex-wrap items-center gap-1.5">
          {STAGE_FILTERS.map((tab) => {
            const active = stageFilter === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setStageFilter(tab.id)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition focus:outline-none ${
                  active
                    ? "bg-slate-900 text-white shadow-2xs"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200/80"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        {historyError && (
          <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
            {historyError}
          </div>
        )}

        <div className="mt-4 overflow-x-auto rounded-lg border border-slate-200">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-slate-100/80 font-semibold uppercase tracking-wider text-slate-600">
              <tr>
                <th className="px-4 py-2.5">Logged At</th>
                <th className="px-4 py-2.5">Stage</th>
                <th className="px-4 py-2.5">Algorithm</th>
                <th className="px-4 py-2.5">Scaler</th>
                <th className="px-4 py-2.5 text-right">Primary Score</th>
                <th className="px-4 py-2.5 text-right">Delta vs None</th>
                <th className="px-4 py-2.5 text-right">Fit Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {historyLoading && experiments.length === 0 ? (
                <tr>
                  <td
                    colSpan={7}
                    className="px-4 py-8 text-center text-xs text-slate-400"
                  >
                    Loading persisted experiment logs...
                  </td>
                </tr>
              ) : experiments.length === 0 ? (
                <tr>
                  <td
                    colSpan={7}
                    className="px-4 py-8 text-center text-xs text-slate-500"
                  >
                    No logged runs found for this filter yet. Run a comparison
                    above with Supabase logging enabled.
                  </td>
                </tr>
              ) : (
                experiments.map((row) => {
                  const stageKey = row.metrics?.experiment_stage || "unknown";
                  const stageMeta = STAGE_BADGES[stageKey] || {
                    label: stageKey.replace(/_/g, " "),
                    tone: "bg-slate-100 text-slate-600 ring-slate-500/20",
                  };
                  const primaryMetric =
                    row.metrics?.primary_metric ||
                    (row.task_type === "regression" ? "r2" : "f1");
                  const displayedScore =
                    primaryMetric === "rmse"
                      ? row.metrics?.rmse
                      : row.primary_score;
                  const delta = row.metrics?.delta_vs_none;
                  const isBestRun = Boolean(
                    row.metrics?.is_best_scaler ||
                      row.metrics?.is_best_algorithm
                  );

                  return (
                    <tr
                      key={row.id}
                      className="bg-white transition hover:bg-slate-50/80"
                    >
                      <td className="whitespace-nowrap px-4 py-2.5 tabular-nums text-slate-500">
                        {formatRunTimestamp(row.created_at)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5">
                        <span
                          className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium capitalize ring-1 ring-inset ${stageMeta.tone}`}
                        >
                          {stageMeta.label}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-semibold text-slate-800">
                        {ALGORITHM_LABELS[row.algorithm] || row.algorithm}
                      </td>
                      <td className="px-4 py-2.5 text-slate-700">
                        <div className="inline-flex items-center gap-1.5">
                          <span>
                            {SHORT_SCALER_NAMES[row.scaler] || row.scaler}
                          </span>
                          {isBestRun && (
                            <span className="rounded-full bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
                              Best
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right tabular-nums">
                        <span className="font-semibold text-slate-900">
                          {formatMetric(displayedScore)}
                        </span>
                        <span className="ml-1 text-[10px] uppercase text-slate-400">
                          {primaryMetric}
                        </span>
                      </td>
                      <td
                        className={`whitespace-nowrap px-4 py-2.5 text-right tabular-nums ${
                          delta > 0
                            ? "font-semibold text-emerald-700"
                            : delta < 0
                            ? "font-semibold text-rose-600"
                            : "text-slate-400"
                        }`}
                      >
                        {stageKey === "scaling_compare" &&
                        row.scaler === "none"
                          ? "Baseline"
                          : delta !== undefined && delta !== null
                          ? formatDelta(delta)
                          : "—"}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right tabular-nums text-slate-500">
                        {row.metrics?.elapsed_ms !== undefined
                          ? `${row.metrics.elapsed_ms} ms`
                          : "—"}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}