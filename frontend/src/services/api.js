const rawBaseUrl = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, { status = 0, detail = null, isNetworkError = false } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.isNetworkError = isNetworkError;
  }
}

function formatErrorDetail(detail, fallbackMessage) {
  if (typeof detail === "string" && detail.trim()) {
    return detail.trim();
  }
  if (Array.isArray(detail) && detail.length > 0) {
    return detail
      .map((item) => {
        if (typeof item === "string") return item;
        const loc = Array.isArray(item?.loc) ? item.loc.slice(1).join(".") : "";
        const msg = item?.msg || JSON.stringify(item);
        return loc ? `${loc}: ${msg}` : msg;
      })
      .join("; ");
  }
  return fallbackMessage;
}

async function requestJson(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  let response;

  try {
    response = await fetch(url, options);
  } catch {
    throw new ApiError(
      `Cannot connect to backend at ${API_BASE_URL}. Confirm the FastAPI server is running.`,
      { status: 0, isNetworkError: true }
    );
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const fallback = `Request failed with HTTP ${response.status}${
      response.statusText ? ` (${response.statusText})` : ""
    }`;
    const message = formatErrorDetail(payload?.detail, fallback);
    throw new ApiError(message, {
      status: response.status,
      detail: payload?.detail ?? null,
    });
  }

  return payload;
}

/**
 * GET /api/health
 */
export async function getHealth() {
  return requestJson("/api/health", { method: "GET" });
}

/**
 * GET /api/models
 */
export async function getModels() {
  return requestJson("/api/models", { method: "GET" });
}

/**
 * POST /api/restore
 * Sends multipart/form-data without setting Content-Type manually
 * so the browser automatically injects the multipart boundary.
 */
export async function restoreImage({ file, modelType, sigma, seed = 42 }) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_type", modelType);
  formData.append("sigma", String(sigma));
  if (seed !== undefined && seed !== null) {
    formData.append("seed", String(seed));
  }

  return requestJson("/api/restore", {
    method: "POST",
    body: formData,
  });
}

/**
 * POST /api/unload
 */
export async function unloadModel() {
  return requestJson("/api/unload", { method: "POST" });
}
