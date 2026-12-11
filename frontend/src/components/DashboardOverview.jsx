import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  ShieldCheck,
  Waves,
  XCircle,
} from "lucide-react";
import { MODEL_OPTIONS, NOISE_OPTIONS } from "../constants/models";

function DashboardOverview({
  selectedModel,
  selectedSigma,
  backendStatus,
  modelCatalog,
  onSelectModel,
  onSelectSigma,
  onOpenStudio,
}) {
  const availableCount = modelCatalog
    ? modelCatalog.filter((c) => c.available).length
    : null;

  return (
    <div className="space-y-6">
      {/* Top Research Summary Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Benchmark Dataset</span>
            <Database className="h-4 w-4 text-blue-600" />
          </div>
          <div className="mt-2 text-lg font-semibold text-slate-900">
            NWPU-RESISC45
          </div>
          <p className="mt-1 text-xs text-slate-600">
            31,500 RGB satellite scenes across 45 categories (256×256 px).
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Trained Checkpoints</span>
            <Layers className="h-4 w-4 text-blue-600" />
          </div>
          <div className="mt-2 text-lg font-semibold text-slate-900">
            {availableCount !== null
              ? `${availableCount} / ${modelCatalog.length} Available`
              : "6 Whitelisted"}
          </div>
          <p className="mt-1 text-xs text-slate-600">
            {backendStatus === "Connected"
              ? "Verified live via GET /api/models."
              : "Connect backend to verify checkpoint files on disk."}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Noise Regimes</span>
            <Waves className="h-4 w-4 text-blue-600" />
          </div>
          <div className="mt-2 text-lg font-semibold text-slate-900">
            σ ∈ {"{10, 25, 50}"}
          </div>
          <p className="mt-1 text-xs text-slate-600">
            Deterministic zero-mean Gaussian noise with Phase 4 seed parity.
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Execution Mode</span>
            <ShieldCheck className="h-4 w-4 text-blue-600" />
          </div>
          <div className="mt-2 text-lg font-semibold text-slate-900">
            Single-Model CPU
          </div>
          <p className="mt-1 text-xs text-slate-600">
            Lazy checkpoint loading keeps memory footprint minimal on laptop CPU.
          </p>
        </div>
      </section>

      {/* Architecture Cards */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-col gap-3 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Restoration Architectures
            </h2>
            <p className="text-xs text-slate-500">
              Both models predict the noise residual R(y) and return clamp(y −
              R(y), 0, 1).
            </p>
          </div>

          <button
            type="button"
            onClick={onOpenStudio}
            className="inline-flex items-center gap-2 self-start rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700 cursor-pointer"
          >
            <span>Open Restoration Studio</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
          {MODEL_OPTIONS.map((model) => {
            const isSelected = selectedModel === model.id;
            return (
              <div
                key={model.id}
                className={`rounded-xl border p-5 transition ${
                  isSelected
                    ? "border-blue-600 bg-blue-50/40"
                    : "border-slate-200 bg-slate-50/50"
                }`}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Cpu className="h-4 w-4 text-blue-600" />
                    <h3 className="text-sm font-semibold text-slate-900">
                      {model.fullName} ({model.label})
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => onSelectModel(model.id)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition cursor-pointer ${
                      isSelected
                        ? "bg-blue-600 text-white"
                        : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                    }`}
                  >
                    {isSelected ? "Selected" : "Select"}
                  </button>
                </div>

                <dl className="mt-4 space-y-2 text-xs">
                  <div className="flex justify-between gap-4">
                    <dt className="text-slate-500">Parameters</dt>
                    <dd className="font-mono font-medium text-slate-800">
                      {model.params}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-4">
                    <dt className="text-slate-500">Structure</dt>
                    <dd className="text-right text-slate-700">{model.layers}</dd>
                  </div>
                  <div className="flex justify-between gap-4">
                    <dt className="text-slate-500">Formulation</dt>
                    <dd className="text-right text-slate-700">
                      {model.residualNote}
                    </dd>
                  </div>
                </dl>
              </div>
            );
          })}
        </div>
      </section>

      {/* Live Checkpoint Catalog */}
      {modelCatalog && modelCatalog.length > 0 && (
        <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h2 className="text-base font-semibold text-slate-900">
            Backend Checkpoint Availability
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Live checkpoint status reported by GET /api/models.
          </p>

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {modelCatalog.map((ckpt) => (
              <div
                key={ckpt.checkpoint_filename}
                className="flex items-start justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 text-xs"
              >
                <div className="min-w-0">
                  <div className="font-semibold text-slate-900">
                    {ckpt.display_name} · σ = {ckpt.sigma}
                  </div>
                  <div className="mt-0.5 truncate font-mono text-[11px] text-slate-600">
                    {ckpt.checkpoint_filename}
                  </div>
                  <div className="mt-1 text-[11px] text-slate-500">
                    Size: {ckpt.file_size_mb} MB
                    {ckpt.is_loaded ? " · Active in RAM" : ""}
                  </div>
                </div>
                {ckpt.available ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                ) : (
                  <XCircle className="h-4 w-4 shrink-0 text-rose-600" />
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Noise Level Presets */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <h2 className="text-base font-semibold text-slate-900">
          Calibrated Gaussian Noise Presets
        </h2>
        <p className="mt-0.5 text-xs text-slate-500">
          Choose a preset sigma level to apply before launching restoration in
          the studio.
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          {NOISE_OPTIONS.map((opt) => {
            const isSelected = selectedSigma === opt.sigma;
            return (
              <button
                key={opt.sigma}
                type="button"
                onClick={() => onSelectSigma(opt.sigma)}
                className={`rounded-xl border p-4 text-left transition cursor-pointer ${
                  isSelected
                    ? "border-blue-600 bg-blue-50/50 ring-1 ring-blue-600"
                    : "border-slate-200 bg-slate-50/40 hover:border-slate-300"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-sm font-semibold text-slate-900">
                    {opt.label}
                  </span>
                  <span className="rounded-md bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 border border-slate-200">
                    {opt.level}
                  </span>
                </div>
                <p className="mt-1.5 text-xs text-slate-600">
                  {opt.description}
                </p>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}

export default DashboardOverview;
