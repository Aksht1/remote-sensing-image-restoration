import {
  CheckCircle2,
  Cpu,
  LayoutDashboard,
  Layers,
  Loader2,
  PowerOff,
  RefreshCw,
  Satellite,
  SlidersHorizontal,
  Wifi,
  WifiOff,
  XCircle,
} from "lucide-react";
import { MODEL_OPTIONS } from "../constants/models";

function Sidebar({
  activeTab,
  onSelectTab,
  selectedModel,
  selectedSigma,
  backendStatus,
  backendHealth,
  modelCatalog,
  connectionError,
  isCheckingConnection,
  isUnloading,
  onRetryConnection,
  onUnloadModel,
}) {
  const modelMeta =
    MODEL_OPTIONS.find((item) => item.id === selectedModel) || MODEL_OPTIONS[0];
  const isConnected = backendStatus === "Connected";
  const isChecking = backendStatus === "Checking...";

  const activeCheckpointMeta = modelCatalog?.find(
    (item) => item.model_type === selectedModel && item.sigma === selectedSigma
  );
  const loadedModel = backendHealth?.loaded_model || null;

  const navItems = [
    { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
    { id: "restoration", label: "Restoration", icon: SlidersHorizontal },
  ];

  return (
    <aside className="flex w-full shrink-0 flex-col justify-between bg-[#0b1324] text-slate-200 lg:min-h-screen lg:w-72 border-b lg:border-b-0 lg:border-r border-slate-800">
      <div>
        {/* Brand Header */}
        <div className="flex items-center gap-3 px-6 py-5 border-b border-slate-800/80">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-600/20 border border-blue-500/40 text-blue-400">
            <Satellite className="h-5 w-5" />
          </div>
          <div>
            <div className="text-base font-semibold tracking-wider text-white">
              SATVISION
            </div>
            <div className="text-[11px] font-medium text-slate-400">
              Restoration Studio
            </div>
          </div>
        </div>

        {/* Navigation */}
        <div className="px-4 py-5">
          <p className="px-2 mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            Workspace
          </p>
          <nav className="space-y-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectTab(item.id)}
                  className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors cursor-pointer ${
                    isActive
                      ? "bg-blue-600 text-white shadow-sm"
                      : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Model Information Section */}
        <div className="mx-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Layers className="h-3.5 w-3.5 text-blue-400" />
            <span>Model Information</span>
          </div>
          <div className="mt-3 space-y-2.5 text-xs">
            <div>
              <div className="text-slate-400">Active Architecture</div>
              <div className="mt-0.5 font-semibold text-white">
                {modelMeta.fullName} ({modelMeta.label})
              </div>
            </div>
            <div>
              <div className="text-slate-400">Parameters</div>
              <div className="mt-0.5 font-mono text-slate-200">
                {modelMeta.params}
              </div>
            </div>
            <div>
              <div className="text-slate-400">Topology</div>
              <div className="mt-0.5 text-slate-300">{modelMeta.layers}</div>
            </div>
            <div>
              <div className="text-slate-400">Target Noise Level</div>
              <div className="mt-0.5 font-mono text-blue-300">
                Gaussian σ = {selectedSigma}
              </div>
            </div>
            {activeCheckpointMeta && (
              <div className="border-t border-slate-800 pt-2">
                <div className="text-slate-400">Selected Checkpoint</div>
                <div className="mt-1 flex items-center gap-1.5 font-mono text-[11px]">
                  {activeCheckpointMeta.available ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                  ) : (
                    <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                  )}
                  <span className="truncate text-slate-200">
                    {activeCheckpointMeta.available
                      ? `Ready (${activeCheckpointMeta.file_size_mb} MB)`
                      : "Missing on disk"}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Backend Connection Status */}
        <div className="mx-4 mt-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Backend Status
            </span>
            {isChecking ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-400" />
            ) : isConnected ? (
              <Wifi className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <WifiOff className="h-3.5 w-3.5 text-amber-400" />
            )}
          </div>

          <div className="mt-2.5 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span
                className={`h-2 w-2 rounded-full ${
                  isChecking
                    ? "bg-blue-400"
                    : isConnected
                    ? "bg-emerald-400"
                    : "bg-amber-400"
                }`}
              />
              <span className="text-xs font-medium text-slate-200">
                {backendStatus}
              </span>
            </div>

            <button
              type="button"
              onClick={onRetryConnection}
              disabled={isCheckingConnection}
              title="Refresh backend connection"
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] font-medium text-slate-300 transition hover:bg-slate-700 hover:text-white disabled:opacity-50 cursor-pointer"
            >
              <RefreshCw
                className={`h-3 w-3 ${isCheckingConnection ? "animate-spin" : ""}`}
              />
              <span>{isConnected ? "Refresh" : "Retry"}</span>
            </button>
          </div>

          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
            {isConnected
              ? `Connected (${backendHealth?.device?.toUpperCase() || "CPU"} · max ${
                  backendHealth?.max_processed_dimension || 512
                }px)`
              : connectionError || "Start the FastAPI backend to run restoration."}
          </p>

          {isConnected && loadedModel && (
            <div className="mt-3 border-t border-slate-800 pt-2.5">
              <div className="text-[11px] text-slate-400">Loaded in RAM:</div>
              <div className="mt-0.5 truncate font-mono text-[11px] text-blue-300">
                {loadedModel.checkpoint_filename}
              </div>
              <button
                type="button"
                onClick={onUnloadModel}
                disabled={isUnloading}
                className="mt-2 inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50 cursor-pointer"
              >
                <PowerOff className="h-3 w-3 text-amber-400" />
                <span>{isUnloading ? "Unloading..." : "Unload Model"}</span>
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Bottom Project Description */}
      <div className="border-t border-slate-800/80 px-5 py-4 text-[11px] leading-relaxed text-slate-400">
        <div className="flex items-center gap-1.5 font-semibold text-slate-300">
          <Cpu className="h-3.5 w-3.5 text-blue-400" />
          <span>Academic Research Project</span>
        </div>
        <p className="mt-1">
          Deep Learning Based Image Restoration for Remote Sensing Images
          (NWPU-RESISC45 benchmark, RGB 256×256).
        </p>
      </div>
    </aside>
  );
}

export default Sidebar;
