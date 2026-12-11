import { Download, ImageIcon, Sparkles, Waves } from "lucide-react";

function ImagePanel({
  title,
  badge,
  imageUrl,
  dimensions,
  resizeNote,
  emptyTitle,
  emptySubtitle,
  Icon,
  accentClass,
  downloadName,
}) {
  return (
    <div className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
      <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
        <div className="flex items-center gap-2">
          <Icon className={`h-4 w-4 ${accentClass}`} />
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        </div>
        <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
          {badge}
        </span>
      </div>

      <div className="relative flex aspect-square w-full items-center justify-center bg-slate-50 p-3">
        {imageUrl ? (
          <img
            src={imageUrl}
            alt={title}
            className="max-h-full max-w-full rounded-lg object-contain border border-slate-200 bg-white"
          />
        ) : (
          <div className="flex flex-col items-center px-6 text-center">
            <div className="flex h-11 w-11 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-400">
              <Icon className="h-5 w-5" />
            </div>
            <p className="mt-3 text-xs font-semibold text-slate-700">
              {emptyTitle}
            </p>
            <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
              {emptySubtitle}
            </p>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-slate-100 bg-slate-50/60 px-4 py-2.5 text-xs text-slate-600">
        <span className="truncate">
          Dimensions:{" "}
          <strong className="font-mono text-slate-800">
            {dimensions && dimensions.width && dimensions.height
              ? `${dimensions.width} × ${dimensions.height}`
              : "—"}
          </strong>
          {resizeNote ? (
            <span className="ml-1.5 text-[11px] text-slate-500">{resizeNote}</span>
          ) : null}
        </span>

        {downloadName && imageUrl ? (
          <a
            href={imageUrl}
            download={downloadName}
            className="inline-flex shrink-0 items-center gap-1 font-medium text-blue-600 hover:text-blue-700"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Download</span>
          </a>
        ) : (
          <span className="shrink-0 text-[11px] text-slate-400">RGB</span>
        )}
      </div>
    </div>
  );
}

function ImageComparison({ imageInfo, selectedSigma, inferenceResult }) {
  const originalUrl =
    inferenceResult?.cleanImageUrl || imageInfo?.previewUrl || null;
  const originalDims =
    inferenceResult?.processedDimensions ||
    (imageInfo && imageInfo.width && imageInfo.height
      ? { width: imageInfo.width, height: imageInfo.height }
      : null);

  const resizeNote =
    inferenceResult?.wasResized && inferenceResult?.originalDimensions
      ? `(from ${inferenceResult.originalDimensions.width}×${inferenceResult.originalDimensions.height})`
      : null;

  const noisyUrl = inferenceResult?.noisyImageUrl || null;
  const noisyDims = inferenceResult?.processedDimensions || null;

  const restoredUrl = inferenceResult?.restoredImageUrl || null;
  const restoredDims = inferenceResult?.processedDimensions || null;

  const displayedSigma = inferenceResult?.sigma ?? selectedSigma;

  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Visual Restoration Comparison
          </h2>
          <p className="text-xs text-slate-500">
            Side-by-side inspection of the clean reference, Gaussian-corrupted
            input, and model output.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
        <ImagePanel
          title="Original Image"
          badge="Clean Reference"
          imageUrl={originalUrl}
          dimensions={originalDims}
          resizeNote={resizeNote}
          emptyTitle={
            imageInfo
              ? "Preview available after backend conversion"
              : "No reference image uploaded"
          }
          emptySubtitle={
            imageInfo
              ? "TIFF files are decoded server-side into RGB PNG upon restoration."
              : "Upload a satellite image above to preview it here."
          }
          Icon={ImageIcon}
          accentClass="text-slate-600"
        />

        <ImagePanel
          title="Noisy Image"
          badge={`Gaussian σ = ${displayedSigma}`}
          imageUrl={noisyUrl}
          dimensions={noisyDims}
          emptyTitle="Awaiting noise generation"
          emptySubtitle={`Backend will inject reproducible σ = ${selectedSigma} Gaussian noise upon inference.`}
          Icon={Waves}
          accentClass="text-amber-600"
        />

        <ImagePanel
          title="Restored Image"
          badge={
            inferenceResult
              ? `${inferenceResult.modelType.toUpperCase()} Output`
              : "Model Output"
          }
          imageUrl={restoredUrl}
          dimensions={restoredDims}
          emptyTitle="Awaiting model restoration"
          emptySubtitle="Denoised output will appear here once backend inference completes."
          Icon={Sparkles}
          accentClass="text-blue-600"
          downloadName={
            inferenceResult
              ? `restored_${inferenceResult.modelType}_sigma_${inferenceResult.sigma}.png`
              : null
          }
        />
      </div>
    </section>
  );
}

export default ImageComparison;
