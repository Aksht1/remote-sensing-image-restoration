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
import { BarChart2 } from "lucide-react";

function MetricCharts({ activeMetrics, isIllustrativeDemo, hasLiveResult }) {
  const psnrData = activeMetrics
    ? [
        {
          metric: "PSNR (dB)",
          Noisy: Number(activeMetrics.noisy.psnr.toFixed(2)),
          Restored: Number(activeMetrics.restored.psnr.toFixed(2)),
        },
      ]
    : [];

  const normalizedData = activeMetrics
    ? [
        {
          metric: "SSIM [0-1]",
          Noisy: Number(activeMetrics.noisy.ssim.toFixed(4)),
          Restored: Number(activeMetrics.restored.ssim.toFixed(4)),
        },
        {
          metric: "MSE",
          Noisy: Number(activeMetrics.noisy.mse.toFixed(5)),
          Restored: Number(activeMetrics.restored.mse.toFixed(5)),
        },
        {
          metric: "MAE",
          Noisy: Number(activeMetrics.noisy.mae.toFixed(5)),
          Restored: Number(activeMetrics.restored.mae.toFixed(5)),
        },
      ]
    : [];

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:p-6">
      <div className="flex flex-col gap-1 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Noisy vs. Restored Metric Visualization
          </h2>
          <p className="text-xs text-slate-500">
            PSNR (dB, higher is better) separated from normalized [0, 1] metrics
            (SSIM higher is better; MSE/MAE lower is better).
          </p>
        </div>

        {isIllustrativeDemo && !hasLiveResult && (
          <span className="self-start rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1 text-[11px] font-semibold text-amber-800">
            Illustrative Reference Only
          </span>
        )}
      </div>

      {!activeMetrics ? (
        <div className="flex min-h-[240px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/60 mt-5 px-6 text-center">
          <div className="flex h-11 w-11 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-400">
            <BarChart2 className="h-5 w-5" />
          </div>
          <p className="mt-3 text-sm font-semibold text-slate-700">
            No metric comparison data available yet
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-500">
            Charts populate automatically after live backend restoration
            completes, or toggle &ldquo;Preview Illustrative Demo&rdquo; above to
            inspect the chart layout.
          </p>
        </div>
      ) : (
        <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* PSNR Chart (dB) */}
          <div className="rounded-xl border border-slate-100 bg-slate-50/50 p-4 lg:col-span-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                PSNR Comparison (dB)
              </h3>
              <span className="text-[11px] text-slate-500">Higher is better</span>
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={psnrData}
                  margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="metric" tick={{ fontSize: 12, fill: "#475569" }} />
                  <YAxis
                    tick={{ fontSize: 12, fill: "#475569" }}
                    unit=" dB"
                    width={62}
                  />
                  <Tooltip
                    formatter={(value) => [`${Number(value).toFixed(2)} dB`]}
                    contentStyle={{
                      borderRadius: "8px",
                      borderColor: "#cbd5e1",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar
                    dataKey="Noisy"
                    name="Noisy Baseline"
                    fill="#94a3b8"
                    radius={[6, 6, 0, 0]}
                    barSize={44}
                  />
                  <Bar
                    dataKey="Restored"
                    name="Restored Output"
                    fill="#2563eb"
                    radius={[6, 6, 0, 0]}
                    barSize={44}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Normalized SSIM / MSE / MAE Chart */}
          <div className="rounded-xl border border-slate-100 bg-slate-50/50 p-4 lg:col-span-7">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                Normalized Metrics [0.0 – 1.0]
              </h3>
              <span className="text-[11px] text-slate-500">
                SSIM ↑ · MSE &amp; MAE ↓
              </span>
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={normalizedData}
                  margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="metric" tick={{ fontSize: 12, fill: "#475569" }} />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fontSize: 12, fill: "#475569" }}
                    width={48}
                  />
                  <Tooltip
                    formatter={(value) => [Number(value).toFixed(5)]}
                    contentStyle={{
                      borderRadius: "8px",
                      borderColor: "#cbd5e1",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar
                    dataKey="Noisy"
                    name="Noisy Baseline"
                    fill="#94a3b8"
                    radius={[6, 6, 0, 0]}
                    barSize={36}
                  />
                  <Bar
                    dataKey="Restored"
                    name="Restored Output"
                    fill="#2563eb"
                    radius={[6, 6, 0, 0]}
                    barSize={36}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

export default MetricCharts;
