import { Clock, Cpu, HardDrive, Layers, Maximize2, Waves } from "lucide-react";
import { MODEL_OPTIONS } from "../constants/models";

function TechnicalInfo({
  selectedModel,
  selectedSigma,
  imageInfo,
  inferenceResult,
  backendHealth,
}) {
  const effectiveModelId = inferenceResult?.modelType || selectedModel;
  const effectiveSigma = inferenceResult?.sigma ?? selectedSigma;
  const modelMeta =
    MODEL_OPTIONS.find((item) => item.id === effectiveModelId) || MODEL_OPTIONS[0];

  const dimensionsLabel = inferenceResult?.processedDimensions
    ? `${inferenceResult.processedDimensions.width} × ${inferenceResult.processedDimensions.height} px` +
      (inferenceResult.wasResized && inferenceResult.originalDimensions
        ? ` (resized from ${inferenceResult.originalDimensions.width} × ${inferenceResult.originalDimensions.height})`
        : "")
    : imageInfo && imageInfo.width && imageInfo.height
    ? `${imageInfo.width} × ${imageInfo.height} px (uploaded)`
    : imageInfo
    ? "Decoded on backend"
    : "—";

  const rows = [
    {
      label: "Selected Architecture",
      value: `${modelMeta.fullName} (${modelMeta.params})`,
      icon: Layers,
    },
    {
      label: "Noise Sigma",
      value: `σ = ${effectiveSigma} (Gaussian, seed = ${
        inferenceResult?.seed ?? 42
      })`,
      icon: Waves,
    },
    {
      label: "Input Image Dimensions",
      value: dimensionsLabel,
      icon: Maximize2,
    },
    {
      label: "Inference Duration",
      value:
        typeof inferenceResult?.inferenceTimeMs === "number"
          ? `${inferenceResult.inferenceTimeMs.toFixed(1)} ms`
          : "Awaiting backend inference",
      icon: Clock,
    },
    {
      label: "Compute Device",
      value: inferenceResult?.device
        ? inferenceResult.device.toUpperCase()
        : backendHealth?.device
        ? `${backendHealth.device.toUpperCase()} (backend ready)`
        : "Supplied by backend on connection",
      icon: Cpu,
    },
    {
      label: "Checkpoint Source",
      value:
        inferenceResult?.checkpointFilename ||
        `${effectiveModelId}_sigma_${effectiveSigma}_best.pth (target)`,
      icon: HardDrive,
    },
  ];

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:p-6">
      <div className="border-b border-slate-100 pb-4">
        <h2 className="text-base font-semibold text-slate-900">
          Technical Information
        </h2>
        <p className="text-xs text-slate-500">
          Execution metadata, tensor configuration, and hardware telemetry.
        </p>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {rows.map((item) => {
          const Icon = item.icon;
          return (
            <div
              key={item.label}
              className="flex items-start gap-3 rounded-lg border border-slate-100 bg-slate-50/70 p-3.5"
            >
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-slate-200 bg-white text-blue-600">
                <Icon className="h-4 w-4" />
              </div>
              <div className="min-w-0">
                <div className="text-[11px] font-medium text-slate-500">
                  {item.label}
                </div>
                <div className="mt-0.5 break-words font-mono text-xs font-semibold text-slate-800">
                  {item.value}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default TechnicalInfo;
