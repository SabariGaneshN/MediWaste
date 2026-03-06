import { useCallback, useEffect, useMemo, useRef, useState } from "react";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
const FALLBACK_BINS = [
  "Yellow Bin",
  "Red Bin",
  "White Bin (Sharps)",
  "Blue Bin",
];

function toPercent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function nowTime() {
  return new Date().toLocaleTimeString();
}

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  const [mode, setMode] = useState("upload");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [cameraError, setCameraError] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [autoClassify, setAutoClassify] = useState(false);
  const [captureIntervalMs, setCaptureIntervalMs] = useState(1200);
  const [triggerHardware, setTriggerHardware] = useState(false);
  const [result, setResult] = useState(null);
  const [binsGrouped, setBinsGrouped] = useState({});
  const [binCounts, setBinCounts] = useState({});
  const [history, setHistory] = useState([]);

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return;
    }

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const stopCamera = useCallback(() => {
    const stream = streamRef.current;
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
    }
    streamRef.current = null;

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }

    setCameraActive(false);
    setAutoClassify(false);
  }, []);

  useEffect(() => {
    return () => stopCamera();
  }, [stopCamera]);

  useEffect(() => {
    if (mode !== "camera") {
      stopCamera();
      setCameraError("");
    }
  }, [mode, stopCamera]);

  useEffect(() => {
    const controller = new AbortController();

    fetch(`${API_BASE_URL}/bins`, { signal: controller.signal })
      .then((res) => {
        if (!res.ok) return {};
        return res.json();
      })
      .then((body) => {
        if (body?.grouped) {
          setBinsGrouped(body.grouped);
        }
      })
      .catch(() => {});

    return () => controller.abort();
  }, []);

  const submitBlobForPrediction = useCallback(
    async (blob, filename) => {
      setLoading(true);
      setError("");

      try {
        const formData = new FormData();
        formData.append("file", blob, filename);
        formData.append("trigger_hardware", String(triggerHardware));

        const response = await fetch(`${API_BASE_URL}/predict`, {
          method: "POST",
          body: formData,
        });

        if (!response.ok) {
          const body = await response.json().catch(() => ({}));
          throw new Error(body.detail || "Prediction failed.");
        }

        const body = await response.json();
        setResult(body);

        const bin = body.recommended_bin || "General Bin";
        setBinCounts((prev) => ({ ...prev, [bin]: (prev[bin] || 0) + 1 }));
        setHistory((prev) =>
          [
            {
              time: nowTime(),
              label: body.predicted_label,
              bin,
              confidence: body.confidence,
            },
            ...prev,
          ].slice(0, 8)
        );
      } catch (err) {
        setError(err.message || "Unexpected error.");
      } finally {
        setLoading(false);
      }
    },
    [triggerHardware]
  );

  const onSubmitUpload = useCallback(
    async (event) => {
      event.preventDefault();
      if (!file) {
        setError("Choose an image first.");
        return;
      }
      await submitBlobForPrediction(file, file.name || "upload.jpg");
    },
    [file, submitBlobForPrediction]
  );

  const startCamera = useCallback(async () => {
    setCameraError("");
    setError("");

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera API is not supported in this browser.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
        audio: false,
      });
      streamRef.current = stream;

      if (!videoRef.current) {
        throw new Error("Camera element not ready.");
      }

      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setCameraActive(true);
    } catch (err) {
      setCameraError(err.message || "Could not start camera.");
      setCameraActive(false);
    }
  }, []);

  const captureFrameAndPredict = useCallback(async () => {
    if (!cameraActive || loading) return;
    if (!videoRef.current || !canvasRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (!video.videoWidth || !video.videoHeight) {
      setError("Camera stream is not ready yet.");
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      setError("Could not access camera frame buffer.");
      return;
    }

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => {
      canvas.toBlob(resolve, "image/jpeg", 0.9);
    });

    if (!blob) {
      setError("Failed to capture frame from camera.");
      return;
    }

    await submitBlobForPrediction(blob, `camera-${Date.now()}.jpg`);
  }, [cameraActive, loading, submitBlobForPrediction]);

  useEffect(() => {
    if (!autoClassify || !cameraActive || loading || mode !== "camera") return;
    const id = window.setTimeout(() => {
      void captureFrameAndPredict();
    }, captureIntervalMs);
    return () => window.clearTimeout(id);
  }, [
    autoClassify,
    cameraActive,
    loading,
    mode,
    captureIntervalMs,
    captureFrameAndPredict,
  ]);

  function onFileChange(event) {
    const nextFile = event.target.files?.[0];
    setFile(nextFile || null);
    setResult(null);
    setError("");
  }

  const allBins = useMemo(() => {
    const merged = new Set([...Object.keys(binsGrouped), ...Object.keys(binCounts)]);
    if (merged.size === 0) {
      FALLBACK_BINS.forEach((name) => merged.add(name));
    }
    return Array.from(merged);
  }, [binCounts, binsGrouped]);

  return (
    <div className="page">
      <div className="mesh" />
      <main className="container">
        <header>
          <p className="kicker">Vision Transformer Classifier</p>
          <h1>Medical Waste Sorting Assistant</h1>
          <p className="subtitle">
            Use image upload or live camera feed to classify waste and route each
            item into the recommended bin.
          </p>
        </header>

        <section className="card">
          <div className="modeSwitch">
            <button
              className={`modeButton ${mode === "upload" ? "isActive" : ""}`}
              type="button"
              onClick={() => setMode("upload")}
            >
              Image Upload
            </button>
            <button
              className={`modeButton ${mode === "camera" ? "isActive" : ""}`}
              type="button"
              onClick={() => setMode("camera")}
            >
              Live Camera
            </button>
          </div>

          <div className="form formToggles">
            <label className="toggle">
              <input
                type="checkbox"
                checked={triggerHardware}
                onChange={(event) => setTriggerHardware(event.target.checked)}
              />
              Trigger hardware webhook after prediction
            </label>
          </div>

          <div className="content">
            <div className="previewPanel">
              {mode === "upload" && (
                <>
                  <form onSubmit={onSubmitUpload} className="form">
                    <label className="upload">
                      <span>Choose image</span>
                      <input type="file" accept="image/*" onChange={onFileChange} />
                    </label>
                    <button type="submit" disabled={loading}>
                      {loading ? "Predicting..." : "Run Prediction"}
                    </button>
                  </form>
                  {previewUrl ? (
                    <img src={previewUrl} alt="Selected upload" className="preview" />
                  ) : (
                    <div className="previewPlaceholder">
                      Image preview appears here
                    </div>
                  )}
                </>
              )}

              {mode === "camera" && (
                <>
                  <div className="form cameraControls">
                    {!cameraActive ? (
                      <button type="button" onClick={startCamera}>
                        Start Camera
                      </button>
                    ) : (
                      <button type="button" onClick={stopCamera}>
                        Stop Camera
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => void captureFrameAndPredict()}
                      disabled={!cameraActive || loading}
                    >
                      {loading ? "Classifying..." : "Classify Current Frame"}
                    </button>
                  </div>
                  <div className="form cameraControls">
                    <label className="toggle">
                      <input
                        type="checkbox"
                        checked={autoClassify}
                        onChange={(event) => setAutoClassify(event.target.checked)}
                        disabled={!cameraActive}
                      />
                      Auto classify
                    </label>
                    <label className="inlineField">
                      Interval
                      <select
                        value={captureIntervalMs}
                        onChange={(event) =>
                          setCaptureIntervalMs(Number(event.target.value))
                        }
                        disabled={!cameraActive}
                      >
                        <option value={800}>0.8s</option>
                        <option value={1200}>1.2s</option>
                        <option value={2000}>2.0s</option>
                        <option value={3000}>3.0s</option>
                      </select>
                    </label>
                  </div>
                  {cameraError && <p className="error">{cameraError}</p>}
                  <p className="streamStatus">
                    Camera status: {cameraActive ? "running" : "stopped"}
                  </p>
                  <video
                    ref={videoRef}
                    className={`preview ${cameraActive ? "" : "previewHidden"}`}
                    autoPlay
                    muted
                    playsInline
                  />
                  {!cameraActive && (
                    <div className="previewPlaceholder">
                      Start camera to classify waste live.
                    </div>
                  )}
                  <canvas ref={canvasRef} className="hiddenCanvas" />
                </>
              )}
            </div>

            <div className="resultPanel">
              {result ? (
                <>
                  <h2>{result.predicted_label}</h2>
                  <p className="confidence">
                    Confidence: {toPercent(result.confidence)}
                  </p>
                  <p className="binLine">
                    Recommended bin: <strong>{result.recommended_bin}</strong>
                  </p>
                  <p className="hardwareLine">
                    Hardware: {result.hardware?.status || "unknown"}
                    {result.hardware?.reason ? ` (${result.hardware.reason})` : ""}
                  </p>
                  <ul className="bars">
                    {result.probabilities.map((item) => (
                      <li key={item.label}>
                        <div className="barHead">
                          <span>{item.label}</span>
                          <span>{toPercent(item.probability)}</span>
                        </div>
                        <div className="barBin">{item.bin}</div>
                        <div className="barTrack">
                          <div
                            className="barFill"
                            style={{ width: `${Math.max(item.probability * 100, 1)}%` }}
                          />
                        </div>
                      </li>
                    ))}
                  </ul>
                </>
              ) : (
                <p className="empty">Prediction output appears here.</p>
              )}
            </div>
          </div>

          {error && <p className="error">{error}</p>}

          <section className="binsSection">
            <h3>Segregation Bin Counts (Current Session)</h3>
            <div className="binGrid">
              {allBins.map((binName) => (
                <article className="binCard" key={binName}>
                  <p className="binName">{binName}</p>
                  <p className="binCount">{binCounts[binName] || 0}</p>
                </article>
              ))}
            </div>
          </section>

          <section className="historySection">
            <h3>Recent Classified Items</h3>
            {history.length === 0 ? (
              <p className="emptyHistory">No items classified yet.</p>
            ) : (
              <ul className="historyList">
                {history.map((item, index) => (
                  <li key={`${item.time}-${item.label}-${index}`}>
                    <span>{item.time}</span>
                    <span>{item.label}</span>
                    <span>{item.bin}</span>
                    <span>{toPercent(item.confidence)}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </section>
      </main>
    </div>
  );
}
