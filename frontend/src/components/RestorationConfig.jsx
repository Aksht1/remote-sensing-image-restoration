import { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  FileImage,
  Loader2,
  Play,
  Trash2,
  UploadCloud,
} from "lucide-react";
import {
  ACCEPTED_EXTENSIONS,
  MAX_BACKEND_DIMENSION,
  MODEL_OPTIONS,
  NOISE_OPTIONS,
} from "../constants/models";

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function RestorationConfig({
  imageInfo,
  uploadError,
  restoreError,
  selectedModel,
  selectedSigma,
  isRestoring,
  backendStatus,
  modelCatalog,
  onFileSelect,
  onClearImage,
  onSelectModel,
  onSelectSigma,
  onRestore,
}) {
  const fileInputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = (event) => {
    event.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      onFileSelect(file);
    }
  };

  const handleInputChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      onFileSelect(file);
    }
    event.target.value = "";
  };

  const hasKnownDims =
    imageInfo &&
    typeof imageInfo.width === "number" &&
    typeof imageInfo.height === "number";
  const willBeResized =
    hasKnownDims &&
    Math.max(imageInfo.width, imageInfo.height) > MAX_BACKEND_DIMENSION;

  const selectedCheckpoint = modelCatalog?.find(
    (c) => c.model_type === selectedModel && c.sigma === selectedSigma
  );
  const checkpointUnavailable =
    backendStatus === "Connected" &&
    selectedCheckpoint &&
    !selectedCheckpoint.available;

  const acceptAttr = [
    ...ACCEPTED_EXTENSIONS,
    "image/png",
    "image/jpeg",
    "image/bmp",
    "image/tiff",
    "image/webp",
  ].join(",");

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:p-6">
      <div className="flex flex-col gap-1 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Restoration Configuration
          </h2>
          <p className="text-xs text-slate-500">
            Select a clean RGB reference image, choose an architecture, and
            configure synthetic Gaussian noise.
          </p>
        </div>
        {imageInfo && (
          <button
            type="button"
            onClick={onClearImage}
            disabled={isRestoring}
            className="inline-flex items-center gap-1.5 self-start rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900 disabled:opacity-50 cursor-pointer"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Clear Image</span>
          </button>
        )}
      </div>

      <div className="mt-5 grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Upload Zone */}
        <div className="xl:col-span-5">
          <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-600">
            1. Clean Reference Image (PNG, JPG, WEBP, BMP, TIFF)
          </label>

          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className={`flex min-h-[168px] flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-5 text-center transition cursor-pointer ${
              isDragging
                ? "border-blue-500 bg-blue-50/70"
                : imageInfo
                ? "border-slate-300 bg-slate-50/70 hover:border-blue-400"
                : "border-slate-300 bg-slate-50/50 hover:border-blue-400 hover:bg-blue-50/30"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={acceptAttr}
              onChange={handleInputChange}
              className="hidden"
            />

            {!imageInfo ? (
              <>
                <div className="flex h-11 w-11 items-center justify-center rounded-full bg-blue-50 text-blue-600 border border-blue-100">
                  <UploadCloud className="h-5 w-5" />
                </div>
                <p className="mt-3 text-sm font-medium text-slate-800">
                  Drag and drop satellite image here
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  or <span className="font-semibold text-blue-600">browse files</span>{" "}
                  (max 20 MB · min 16×16 px)
                </p>
              </>
            ) : (
              <div className="w-full space-y-2 text-left">
                <div className="flex items-start gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-blue-100 text-blue-700">
                    <FileImage className="h-5 w-5" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                      <span className="truncate text-sm font-semibold text-slate-900">
                        {imageInfo.name}
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-600">
                      <span>
                        Dimensions:{" "}
                        <strong className="font-mono text-slate-800">
                          {hasKnownDims
                            ? `${imageInfo.width} × ${imageInfo.height} px`
                            : "Decoded on backend"}
                        </strong>
                      </span>
                      <span>Size: {formatBytes(imageInfo.size)}</span>
                    </div>
                  </div>
                </div>

                {willBeResized && (
                  <p className="rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-1.5 text-[11px] text-blue-800">
                    Exceeds {MAX_BACKEND_DIMENSION}px edge; backend will downscale
                    preserving aspect ratio before inference.
                  </p>
                )}

                <p className="text-[11px] text-slate-500">
                  Click or drop another image to replace.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Model & Sigma Selectors + Action */}
        <div className="flex flex-col justify-between gap-5 xl:col-span-7">
          <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
            {/* Model Selector */}
            <div>
              <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-600">
                2. Restoration Architecture
              </label>
              <div className="grid grid-cols-1 gap-2.5">
                {MODEL_OPTIONS.map((model) => {
                  const active = selectedModel === model.id;
                  const ckptEntry = modelCatalog?.find(
                    (c) => c.model_type === model.id && c.sigma === selectedSigma
                  );
                  return (
                    <button
                      key={model.id}
                      type="button"
                      onClick={() => onSelectModel(model.id)}
                      disabled={isRestoring}
                      className={`flex flex-col rounded-xl border p-3.5 text-left transition cursor-pointer ${
                        active
                          ? "border-blue-600 bg-blue-50/70 ring-1 ring-blue-600"
                          : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                          <Cpu
                            className={`h-4 w-4 ${
                              active ? "text-blue-600" : "text-slate-400"
                            }`}
                          />
                          {model.label}
                        </span>
                        <span className="font-mono text-[11px] text-slate-500">
                          {ckptEntry?.is_loaded
                            ? "Loaded"
                            : ckptEntry
                            ? ckptEntry.available
                              ? `${ckptEntry.file_size_mb} MB`
                              : "Missing"
                            : model.params}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-600">
                        {model.summary}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Gaussian Noise Selector */}
            <div>
              <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-600">
                3. Gaussian Noise Level (σ)
              </label>
              <div className="grid grid-cols-1 gap-2">
                {NOISE_OPTIONS.map((opt) => {
                  const active = selectedSigma === opt.sigma;
                  const ckptEntry = modelCatalog?.find(
                    (c) => c.model_type === selectedModel && c.sigma === opt.sigma
                  );
                  return (
                    <button
                      key={opt.sigma}
                      type="button"
                      onClick={() => onSelectSigma(opt.sigma)}
                      disabled={isRestoring}
                      className={`flex items-center justify-between rounded-xl border px-3.5 py-2.5 text-left transition cursor-pointer ${
                        active
                          ? "border-blue-600 bg-blue-50/70 ring-1 ring-blue-600"
                          : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                      }`}
                    >
                      <div>
                        <div className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                          <span>{opt.label}</span>
                          <span className="text-xs font-medium text-slate-500">
                            · {opt.level}
                          </span>
                          {ckptEntry && !ckptEntry.available && (
                            <span className="rounded bg-rose-100 px-1.5 py-0.5 text-[10px] font-semibold text-rose-700">
                              Missing
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {opt.description}
                        </div>
                      </div>
                      <span
                        className={`h-2.5 w-2.5 rounded-full border ${
                          active
                            ? "border-blue-600 bg-blue-600"
                            : "border-slate-300 bg-white"
                        }`}
                      />
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Action Bar */}
          <div className="flex flex-col gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="text-xs text-slate-500">
              {!imageInfo
                ? "Upload a valid image (max 20 MB, min 16×16 px) to enable restoration."
                : checkpointUnavailable
                ? `Checkpoint ${selectedCheckpoint.checkpoint_filename} is missing on the backend.`
                : backendStatus !== "Connected"
                ? "Backend currently not connected — click Restore to attempt request or Retry connection."
                : `Ready to run ${selectedModel.toUpperCase()} at σ = ${selectedSigma} (seed = 42).`}
            </div>

            <button
              type="button"
              onClick={onRestore}
              disabled={!imageInfo || isRestoring || checkpointUnavailable}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300 disabled:text-slate-500 cursor-pointer"
            >
              {isRestoring ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Running Inference...</span>
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" />
                  <span>Restore Image</span>
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Upload Validation Error Banner */}
      {uploadError && (
        <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <div>
            <span className="font-semibold">Upload Error:</span> {uploadError}
          </div>
        </div>
      )}

      {/* Backend API Error Banner */}
      {restoreError && (
        <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <div>
            <span className="font-semibold">Restoration Request Failed:</span>{" "}
            {restoreError}
          </div>
        </div>
      )}
    </section>
  );
}

export default RestorationConfig;
