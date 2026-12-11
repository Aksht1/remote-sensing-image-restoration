import { useCallback, useEffect, useState } from "react";
import DashboardOverview from "./components/DashboardOverview";
import Header from "./components/Header";
import ImageComparison from "./components/ImageComparison";
import MetricCards from "./components/MetricCards";
import MetricCharts from "./components/MetricCharts";
import RestorationConfig from "./components/RestorationConfig";
import Sidebar from "./components/Sidebar";
import TechnicalInfo from "./components/TechnicalInfo";
import {
  ACCEPTED_EXTENSIONS,
  ACCEPTED_IMAGE_TYPES,
  BROWSER_PREVIEWABLE_EXTENSIONS,
  DEFAULT_NOISE_SEED,
  ILLUSTRATIVE_DEMO_METRICS,
  MAX_UPLOAD_BYTES,
  MIN_IMAGE_DIMENSION,
} from "./constants/models";
import {
  getHealth,
  getModels,
  restoreImage,
  unloadModel,
} from "./services/api";
import { mapRestoreResponse } from "./services/responseMapper";

function getFileExtension(filename) {
  const name = (filename || "").toLowerCase();
  const dotIdx = name.lastIndexOf(".");
  return dotIdx >= 0 ? name.slice(dotIdx) : "";
}

function isValidImageFile(file) {
  const ext = getFileExtension(file.name);
  const hasValidExt = ext ? ACCEPTED_EXTENSIONS.includes(ext) : false;
  const contentType = (file.type || "").split(";")[0].trim().toLowerCase();
  const hasValidType =
    !contentType ||
    contentType.startsWith("image/") ||
    ACCEPTED_IMAGE_TYPES.includes(contentType);
  return hasValidExt && hasValidType;
}

function App() {
  const [activeTab, setActiveTab] = useState("restoration");
  const [selectedModel, setSelectedModel] = useState("cnn");
  const [selectedSigma, setSelectedSigma] = useState(25);

  const [backendStatus, setBackendStatus] = useState("Checking...");
  const [backendHealth, setBackendHealth] = useState(null);
  const [modelCatalog, setModelCatalog] = useState(null);
  const [connectionError, setConnectionError] = useState(null);
  const [isCheckingConnection, setIsCheckingConnection] = useState(false);
  const [isUnloading, setIsUnloading] = useState(false);

  const [imageInfo, setImageInfo] = useState(null);
  const [uploadError, setUploadError] = useState(null);
  const [restoreError, setRestoreError] = useState(null);
  const [isRestoring, setIsRestoring] = useState(false);

  const [inferenceResult, setInferenceResult] = useState(null);
  const [showIllustrativeDemo, setShowIllustrativeDemo] = useState(false);

  const refreshBackendStatus = useCallback(async ({ showChecking = false } = {}) => {
    setIsCheckingConnection(true);
    if (showChecking) {
      setBackendStatus("Checking...");
    }

    try {
      const [health, catalog] = await Promise.all([getHealth(), getModels()]);
      setBackendHealth(health);
      setModelCatalog(catalog?.checkpoints || []);
      setBackendStatus(health?.status === "ok" ? "Connected" : "Not Connected");
      setConnectionError(null);
    } catch (err) {
      setBackendHealth(null);
      setModelCatalog(null);
      setBackendStatus("Not Connected");
      setConnectionError(
        err?.message || "Unable to connect to the FastAPI backend."
      );
    } finally {
      setIsCheckingConnection(false);
    }
  }, []);

  useEffect(() => {
    refreshBackendStatus({ showChecking: true });
  }, [refreshBackendStatus]);

  // Revoke previous object URL whenever imageInfo changes or component unmounts
  useEffect(() => {
    const currentUrl = imageInfo?.previewUrl;
    return () => {
      if (currentUrl) {
        URL.revokeObjectURL(currentUrl);
      }
    };
  }, [imageInfo]);

  const handleFileSelect = (file) => {
    setUploadError(null);
    setRestoreError(null);
    setInferenceResult(null);

    if (!file || file.size === 0) {
      setImageInfo(null);
      setUploadError("The selected file is empty.");
      return;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setImageInfo(null);
      setUploadError(
        `Uploaded file exceeds the ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB maximum upload limit.`
      );
      return;
    }

    if (!isValidImageFile(file)) {
      setImageInfo(null);
      setUploadError(
        `Unsupported file format. Accepted formats: ${ACCEPTED_EXTENSIONS.join(", ")}.`
      );
      return;
    }

    const ext = getFileExtension(file.name);
    if (!BROWSER_PREVIEWABLE_EXTENSIONS.includes(ext)) {
      // Formats like TIFF are validated and decoded server-side by Pillow
      setImageInfo({
        file,
        name: file.name,
        size: file.size,
        width: null,
        height: null,
        previewUrl: null,
      });
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const probe = new window.Image();

    probe.onload = () => {
      const width = probe.naturalWidth;
      const height = probe.naturalHeight;

      if (width < MIN_IMAGE_DIMENSION || height < MIN_IMAGE_DIMENSION) {
        URL.revokeObjectURL(objectUrl);
        setImageInfo(null);
        setUploadError(
          `Image resolution (${width}×${height}) is below the minimum ${MIN_IMAGE_DIMENSION}×${MIN_IMAGE_DIMENSION} px required by U-Net.`
        );
        return;
      }

      setImageInfo({
        file,
        name: file.name,
        size: file.size,
        width,
        height,
        previewUrl: objectUrl,
      });
    };

    probe.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setImageInfo(null);
      setUploadError("Could not decode image file. The file may be corrupted.");
    };

    probe.src = objectUrl;
  };

  const handleClearImage = () => {
    setImageInfo(null);
    setUploadError(null);
    setRestoreError(null);
    setInferenceResult(null);
  };

  const handleRestore = async () => {
    if (!imageInfo?.file || isRestoring) return;

    setUploadError(null);
    setRestoreError(null);
    setIsRestoring(true);

    try {
      const rawResponse = await restoreImage({
        file: imageInfo.file,
        modelType: selectedModel,
        sigma: selectedSigma,
        seed: DEFAULT_NOISE_SEED,
      });
      const mapped = mapRestoreResponse(rawResponse);
      setInferenceResult(mapped);
      await refreshBackendStatus({ showChecking: false });
    } catch (err) {
      setRestoreError(
        err?.message || "Restoration request failed. Please verify backend status."
      );
      if (err?.isNetworkError) {
        setBackendStatus("Not Connected");
        setBackendHealth(null);
        setModelCatalog(null);
        setConnectionError(err.message);
      }
    } finally {
      setIsRestoring(false);
    }
  };

  const handleUnloadModel = async () => {
    if (isUnloading) return;
    setIsUnloading(true);
    try {
      await unloadModel();
      await refreshBackendStatus({ showChecking: false });
    } catch (err) {
      setRestoreError(err?.message || "Failed to unload model from backend.");
    } finally {
      setIsUnloading(false);
    }
  };

  const hasLiveResult = Boolean(inferenceResult);
  const activeMetrics = hasLiveResult
    ? inferenceResult.metrics
    : showIllustrativeDemo
    ? ILLUSTRATIVE_DEMO_METRICS[selectedModel]?.[selectedSigma] || null
    : null;

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 lg:flex-row">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        selectedModel={selectedModel}
        selectedSigma={selectedSigma}
        backendStatus={backendStatus}
        backendHealth={backendHealth}
        modelCatalog={modelCatalog}
        connectionError={connectionError}
        isCheckingConnection={isCheckingConnection}
        isUnloading={isUnloading}
        onRetryConnection={() => refreshBackendStatus({ showChecking: true })}
        onUnloadModel={handleUnloadModel}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          activeTab={activeTab}
          selectedModel={selectedModel}
          selectedSigma={selectedSigma}
          backendStatus={backendStatus}
          backendHealth={backendHealth}
          isCheckingConnection={isCheckingConnection}
          onRetryConnection={() => refreshBackendStatus({ showChecking: true })}
        />

        <main className="mx-auto w-full max-w-7xl flex-1 space-y-6 px-4 py-6 sm:px-6 lg:px-8">
          {activeTab === "dashboard" ? (
            <DashboardOverview
              selectedModel={selectedModel}
              selectedSigma={selectedSigma}
              backendStatus={backendStatus}
              modelCatalog={modelCatalog}
              onSelectModel={setSelectedModel}
              onSelectSigma={setSelectedSigma}
              onOpenStudio={() => setActiveTab("restoration")}
            />
          ) : (
            <>
              <RestorationConfig
                imageInfo={imageInfo}
                uploadError={uploadError}
                restoreError={restoreError}
                selectedModel={selectedModel}
                selectedSigma={selectedSigma}
                isRestoring={isRestoring}
                backendStatus={backendStatus}
                modelCatalog={modelCatalog}
                onFileSelect={handleFileSelect}
                onClearImage={handleClearImage}
                onSelectModel={setSelectedModel}
                onSelectSigma={setSelectedSigma}
                onRestore={handleRestore}
              />

              <ImageComparison
                imageInfo={imageInfo}
                selectedSigma={selectedSigma}
                inferenceResult={inferenceResult}
              />

              <MetricCards
                activeMetrics={activeMetrics}
                improvements={inferenceResult?.improvements || null}
                isIllustrativeDemo={showIllustrativeDemo}
                onToggleDemo={() => setShowIllustrativeDemo((prev) => !prev)}
                hasLiveResult={hasLiveResult}
              />

              <MetricCharts
                activeMetrics={activeMetrics}
                isIllustrativeDemo={showIllustrativeDemo}
                hasLiveResult={hasLiveResult}
              />

              <TechnicalInfo
                selectedModel={selectedModel}
                selectedSigma={selectedSigma}
                imageInfo={imageInfo}
                inferenceResult={inferenceResult}
                backendHealth={backendHealth}
              />
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
