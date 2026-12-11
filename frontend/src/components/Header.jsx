import { Activity, Cpu, RefreshCw, Sliders } from "lucide-react";
import { MODEL_OPTIONS } from "../constants/models";

function Header({
  activeTab,
  selectedModel,
  selectedSigma,
  backendStatus,
  backendHealth,
  isCheckingConnection,
  onRetryConnection,
}) {
  const modelMeta =
    MODEL_OPTIONS.find((item) => item.id === selectedModel) || MODEL_OPTIONS[0];
  const isConnected = backendStatus === "Connected";
  const isChecking = backendStatus === "Checking...";

  const title =
    activeTab === "dashboard"
      ? "Research Overview & Benchmarks"
      : "Image Restoration Studio";
  const subtitle =
    activeTab === "dashboard"
      ? "Architecture specifications, noise regimes, and experiment readiness for NWPU-RESISC45 satellite denoising."
      : "Upload a clean RGB remote-sensing image, inject calibrated Gaussian noise, and evaluate CNN or U-Net restoration.";

  return (
    <header className="border-b border-slate-200 bg-white px-6 py-4 lg:px-8">
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            {title}
          </h1>
          <p className="mt-0.5 text-sm text-slate-600">{subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
              isChecking
                ? "border-blue-200 bg-blue-50 text-blue-700"
                : isConnected
                ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                : "border-amber-200 bg-amber-50 text-amber-800"
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            <span>
              Backend: {backendStatus}
              {isConnected && backendHealth?.device
                ? ` (${backendHealth.device.toUpperCase()})`
                : ""}
            </span>
          </span>

          {!isConnected && (
            <button
              type="button"
              onClick={onRetryConnection}
              disabled={isCheckingConnection}
              className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50 cursor-pointer"
            >
              <RefreshCw
                className={`h-3 w-3 ${isCheckingConnection ? "animate-spin" : ""}`}
              />
              <span>Retry</span>
            </button>
          )}

          <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700">
            <Cpu className="h-3.5 w-3.5 text-blue-600" />
            <span>Model: {modelMeta.label}</span>
          </span>

          <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-xs font-medium text-blue-700">
            <Sliders className="h-3.5 w-3.5" />
            <span>Noise: σ = {selectedSigma}</span>
          </span>
        </div>
      </div>
    </header>
  );
}

export default Header;
