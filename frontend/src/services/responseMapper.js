/**
 * Maps snake_case FastAPI RestoreResponse payloads into the frontend component shape.
 */
export function mapRestoreResponse(data) {
  if (!data || typeof data !== "object") {
    throw new Error("Invalid response payload received from /api/restore.");
  }

  const cleanBase64 = data.images?.clean_base64 || "";
  const noisyBase64 = data.images?.noisy_base64 || "";
  const restoredBase64 = data.images?.restored_base64 || "";

  return {
    cleanImageUrl: cleanBase64 ? `data:image/png;base64,${cleanBase64}` : null,
    noisyImageUrl: noisyBase64 ? `data:image/png;base64,${noisyBase64}` : null,
    restoredImageUrl: restoredBase64 ? `data:image/png;base64,${restoredBase64}` : null,
    metrics: {
      noisy: data.noisy_metrics,
      restored: data.restored_metrics,
    },
    improvements: data.improvements || null,
    modelType: data.model_type,
    sigma: data.sigma,
    seed: data.seed,
    checkpointFilename: data.checkpoint_filename,
    inferenceTimeMs: data.inference_time_ms,
    device: data.device,
    originalDimensions: data.original_dimensions,
    processedDimensions: data.processed_dimensions,
    wasResized: Boolean(data.was_resized),
    filename: data.filename,
  };
}
