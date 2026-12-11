import { ArrowDownRight, ArrowUpRight, BarChart3, Eye, EyeOff } from "lucide-react";

const METRIC_DEFINITIONS = [
  {
    key: "psnr",
    label: "PSNR",
    unit: "dB",
    direction: "higher",
    decimals: 2,
    description: "Peak Signal-to-Noise Ratio",
  },
  {
    key: "ssim",
    label: "SSIM",
    unit: "[0, 1]",
    direction: "higher",
    decimals: 4,
    description: "Structural Similarity Index",
  },
  {
    key: "mse",
    label: "MSE",
    unit: "norm [0, 1]",
    direction: "lower",
    decimals: 6,
    description: "Mean Squared Error",
  },
  {
    key: "mae",
    label: "MAE",
    unit: "norm [0, 1]",
    direction: "lower",
    decimals: 6,
    description: "Mean Absolute Error",
  },
];

function computeDeltaLabel(metricKey, direction, noisyVal, restoredVal, backendImprovements) {
  if (noisyVal === undefined || restoredVal === undefined) return null;

  if (backendImprovements) {
    if (metricKey === "psnr" && typeof backendImprovements.psnr_gain_db === "number") {
      const val = backendImprovements.psnr_gain_db;
      return {
        text: `${val >= 0 ? "+" : ""}${val.toFixed(2)} dB`,
        improved: val > 0,
        direction,
      };
    }
    if (metricKey === "ssim" && typeof backendImprovements.ssim_gain === "number") {
      const val = backendImprovements.ssim_gain;
      return {
        text: `${val >= 0 ? "+" : ""}${val.toFixed(4)}`,
        improved: val > 0,
        direction,
      };
    }
    if (metricKey === "mse" && typeof backendImprovements.mse_reduction_pct === "number") {
      const val = backendImprovements.mse_reduction_pct;
      return {
        text: `${val >= 0 ? "-" : "+"}${Math.abs(val).toFixed(1)}% error`,
        improved: val > 0,
        direction,
      };
    }
    if (metricKey === "mae" && typeof backendImprovements.mae_reduction_pct === "number") {
      const val = backendImprovements.mae_reduction_pct;
      return {
        text: `${val >= 0 ? "-" : "+"}${Math.abs(val).toFixed(1)}% error`,
        improved: val > 0,
        direction,
      };
    }
  }

  if (metricKey === "psnr") {
    const diff = restoredVal - noisyVal;
    return {
      text: `${diff >= 0 ? "+" : ""}${diff.toFixed(2)} dB`,
      improved: diff > 0,
      direction,
    };
  }
  if (metricKey === "ssim") {
    const diff = restoredVal - noisyVal;
    return {
      text: `${diff >= 0 ? "+" : ""}${diff.toFixed(4)}`,
      improved: diff > 0,
      direction,
    };
  }
  if (noisyVal > 1e-12) {
    const reductionPct = ((noisyVal - restoredVal) / noisyVal) * 100;
    return {
      text: `${reductionPct >= 0 ? "-" : "+"}${Math.abs(reductionPct).toFixed(1)}% error`,
      improved: reductionPct > 0,
      direction,
    };
  }
  return null;
}

function MetricCards({
  activeMetrics,
  improvements,
  isIllustrativeDemo,
  onToggleDemo,
  hasLiveResult,
}) {
  return (
    <section className="space-y-3">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              Quantitative Restoration Metrics
            </h2>
            {hasLiveResult ? (
              <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700">
                Live Backend Metrics
              </span>
            ) : isIllustrativeDemo ? (
              <span className="rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                ILLUSTRATIVE DEMO DATA (Not Live Inference)
              </span>
            ) : (
              <span className="rounded-full border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600">
                Awaiting Inference
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500">
            Noisy baseline versus restored output evaluated against the clean
            reference image.
          </p>
        </div>

        {!hasLiveResult && (
          <button
            type="button"
            onClick={onToggleDemo}
            className="inline-flex items-center gap-1.5 self-start rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition hover:bg-slate-50 cursor-pointer"
          >
            {isIllustrativeDemo ? (
              <>
                <EyeOff className="h-3.5 w-3.5 text-slate-500" />
                <span>Hide Illustrative Demo</span>
              </>
            ) : (
              <>
                <Eye className="h-3.5 w-3.5 text-blue-600" />
                <span>Preview Illustrative Demo</span>
              </>
            )}
          </button>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {METRIC_DEFINITIONS.map((def) => {
          const noisyVal = activeMetrics?.noisy?.[def.key];
          const restoredVal = activeMetrics?.restored?.[def.key];
          const delta = computeDeltaLabel(
            def.key,
            def.direction,
            noisyVal,
            restoredVal,
            hasLiveResult ? improvements : null
          );

          return (
            <div
              key={def.key}
              className={`rounded-xl border bg-white p-4 shadow-xs ${
                isIllustrativeDemo && !hasLiveResult
                  ? "border-amber-200/90"
                  : "border-slate-200"
              }`}
            >
              <div className="flex items-start justify-between">
                <div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-sm font-semibold text-slate-900">
                      {def.label}
                    </span>
                    <span className="text-[11px] font-medium text-slate-400">
                      ({def.unit})
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-500">{def.description}</p>
                </div>

                {delta ? (
                  <span
                    className={`inline-flex items-center gap-0.5 rounded-md px-2 py-0.5 text-[11px] font-semibold ${
                      delta.improved
                        ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                        : "bg-rose-50 text-rose-700 border border-rose-200"
                    }`}
                  >
                    {def.direction === "higher" ? (
                      <ArrowUpRight className="h-3 w-3" />
                    ) : (
                      <ArrowDownRight className="h-3 w-3" />
                    )}
                    {delta.text}
                  </span>
                ) : (
                  <BarChart3 className="h-4 w-4 text-slate-300" />
                )}
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-100 pt-3">
                <div>
                  <div className="text-[11px] font-medium text-slate-500">
                    Noisy Baseline
                  </div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-slate-700">
                    {noisyVal !== undefined ? noisyVal.toFixed(def.decimals) : "—"}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] font-medium text-slate-500">
                    Restored
                  </div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-blue-700">
                    {restoredVal !== undefined
                      ? restoredVal.toFixed(def.decimals)
                      : "—"}
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default MetricCards;
