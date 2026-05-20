import { useCallback, useEffect, useRef, useState } from "react";
import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "@mediapipe/tasks-vision";

const CALIBRATION_POINTS = [
  { x: 0.1, y: 0.1 },
  { x: 0.5, y: 0.1 },
  { x: 0.9, y: 0.1 },
  { x: 0.1, y: 0.5 },
  { x: 0.5, y: 0.5 },
  { x: 0.9, y: 0.5 },
  { x: 0.1, y: 0.9 },
  { x: 0.5, y: 0.9 },
  { x: 0.9, y: 0.9 },
];

const TARGET_SAMPLE_HZ = 60;
const TARGET_SAMPLE_DT = 1 / TARGET_SAMPLE_HZ;

const clamp = (val, min, max) => Math.max(min, Math.min(max, val));

function solveLinearSystem(A, b) {
  const n = A.length;
  const matrix = A.map((row) => [...row]);
  const vector = [...b];

  for (let i = 0; i < n; i++) {
    let maxRow = i;
    for (let k = i + 1; k < n; k++) {
      if (Math.abs(matrix[k][i]) > Math.abs(matrix[maxRow][i])) maxRow = k;
    }

    [matrix[i], matrix[maxRow]] = [matrix[maxRow], matrix[i]];
    [vector[i], vector[maxRow]] = [vector[maxRow], vector[i]];

    const pivot = matrix[i][i];
    if (Math.abs(pivot) < 1e-10) return null;

    for (let j = i; j < n; j++) matrix[i][j] /= pivot;
    vector[i] /= pivot;

    for (let k = 0; k < n; k++) {
      if (k === i) continue;
      const factor = matrix[k][i];
      for (let j = i; j < n; j++) matrix[k][j] -= factor * matrix[i][j];
      vector[k] -= factor * vector[i];
    }
  }
  return vector;
}

function ridgeRegression(samples, getTargetLabel) {
  const numFeatures = samples[0].features.length;
  const XtX = Array.from({ length: numFeatures }, () =>
    Array(numFeatures).fill(0),
  );
  const Xty = Array(numFeatures).fill(0);

  for (let i = 0; i < samples.length; i++) {
    const x = samples[i].features;
    const y = getTargetLabel(samples[i]);

    for (let r = 0; r < numFeatures; r++) {
      Xty[r] += x[r] * y;
      for (let c = 0; c < numFeatures; c++) {
        XtX[r][c] += x[r] * x[c];
      }
    }
  }

  const lambda = 0.005;
  for (let i = 1; i < numFeatures; i++) {
    XtX[i][i] += lambda;
  }

  return solveLinearSystem(XtX, Xty);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function ransacLinear(samples, getTargetLabel, options = {}) {
  if (!samples || samples.length === 0) return null;
  const iterations = options.iterations || 200;
  const threshold = options.threshold || 0.04; // residual threshold in normalized coords
  const numFeatures = samples[0].features.length;

  let best = { coeffs: null, inliers: [] };

  const n = samples.length;
  // fallback: full-data ridge
  let fallback = ridgeRegression(samples, getTargetLabel);

  if (n < numFeatures) return fallback;

  for (let it = 0; it < iterations; it++) {
    // pick random subset of size numFeatures
    const idxs = new Set();
    while (idxs.size < numFeatures) idxs.add(Math.floor(Math.random() * n));
    const subset = Array.from(idxs).map((i) => samples[i]);
    const candidate = ridgeRegression(subset, getTargetLabel);
    if (!candidate) continue;

    const inliers = [];
    for (let i = 0; i < n; i++) {
      const y = getTargetLabel(samples[i]);
      const pred = dot(candidate, samples[i].features);
      const residual = Math.abs(pred - y);
      if (residual <= threshold) inliers.push(samples[i]);
    }

    if (inliers.length > best.inliers.length) {
      const refined = ridgeRegression(inliers, getTargetLabel) || candidate;
      best = { coeffs: refined, inliers };
    }
  }

  return best.coeffs || fallback;
}

function computeStd(buffer, idx) {
  if (!buffer || buffer.length === 0) return Infinity;
  let mean = 0;
  for (let i = 0; i < buffer.length; i++) mean += buffer[i][idx];
  mean /= buffer.length;
  let s = 0;
  for (let i = 0; i < buffer.length; i++) {
    const d = buffer[i][idx] - mean;
    s += d * d;
  }
  return Math.sqrt(s / buffer.length);
}

export default function FaceDetection({
  backgroundMedia = null,
  experimentMode = false,
  recording = false,
  onCalibrationComplete = () => {},
  onSample = () => {},
  hideUIDuringExperiment = false,
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const dotRef = useRef(null);

  const warningRef = useRef(null);
  const guideRef = useRef(null);

  const faceLandmarkerRef = useRef(null);
  const requestRef = useRef(null);
  const tfModelRef = useRef(null);
  const tfLoadingRef = useRef(false);

  const [isLoaded, setIsLoaded] = useState(false);
  const [cameraStarted, setCameraStarted] = useState(false);
  const [calibrationMode, setCalibrationMode] = useState(false);
  const [calibrationStep, setCalibrationStep] = useState(0);
  const [cameraError, setCameraError] = useState(null);

  const modelX = useRef(null);
  const modelY = useRef(null);

  const frameBuffer = useRef([]);
  const calibrationDataset = useRef([]);
  const cursor = useRef({
    x: window.innerWidth / 2,
    y: window.innerHeight / 2,
  });
  const experimentSamples = useRef([]);
  const sampleAccumulatorRef = useRef(0);
  const sampleFrameRef = useRef(0);
  const lastLoopTimeRef = useRef(null);
  const latestPredictionRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);

  // ====== PROTEÇÃO CONTRA STALE CLOSURE ======
  // Guardamos as propriedades vitais em uma Ref para que o requestAnimationFrame possa acessá-las atualizadas
  const latestProps = useRef({
    recording,
    experimentMode,
    onSample,
    backgroundMedia,
  });
  useEffect(() => {
    latestProps.current = {
      recording,
      experimentMode,
      onSample,
      backgroundMedia,
    };
  }, [recording, experimentMode, onSample, backgroundMedia]);

  useEffect(() => {
    if (recording) {
      sampleAccumulatorRef.current = 0;
      sampleFrameRef.current = 0;
      lastLoopTimeRef.current = null;
    }
  }, [recording]);
  // ==========================================

  useEffect(() => {
    const init = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm",
        );
        faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(
          vision,
          {
            baseOptions: {
              modelAssetPath:
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
              delegate: "GPU",
            },
            runningMode: "VIDEO",
            numFaces: 1,
          },
        );
        setIsLoaded(true);
      } catch (err) {
        console.error("Erro no MediaPipe:", err);
      }
    };
    init();

    return () => {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
      if (faceLandmarkerRef.current) faceLandmarkerRef.current.close();
      if (tfModelRef.current && tfModelRef.current.dispose)
        tfModelRef.current.dispose();
    };
  }, []);

  async function ensureTFModelLoaded() {
    if (tfModelRef.current || tfLoadingRef.current) return;
    tfLoadingRef.current = true;
    try {
      await import("@tensorflow/tfjs-backend-webgl");
      const fld = await import("@tensorflow-models/face-landmarks-detection");
      const tf = await import("@tensorflow/tfjs-core");
      await tf.setBackend("webgl");
      tfModelRef.current = await fld.createDetector(
        fld.SupportedModels.MediaPipeFaceMesh,
        { maxFaces: 1, refineLandmarks: true, runtime: "mediapipe" },
      );
    } catch (e) {
      console.warn("TFJS face-landmarks load failed:", e);
      tfModelRef.current = null;
    } finally {
      tfLoadingRef.current = false;
    }
  }

  async function detectWithTFJS(video) {
    try {
      await ensureTFModelLoaded();
      if (!tfModelRef.current) return null;
      const preds = await tfModelRef.current.estimateFaces(video);
      if (!preds || preds.length === 0) return null;
      const pred = preds[0];
      const landmarks = pred.landmarks || pred.keypoints || [];
      if (!landmarks || landmarks.length === 0) return null;
      const normalized = [];
      for (let i = 0; i < landmarks.length; i++) {
        const p = landmarks[i];
        const vx = video.videoWidth || video.width || 640;
        const vy = video.videoHeight || video.height || 480;
        normalized.push({ x: p.x / vx, y: p.y / vy, z: p.z || 0 });
      }
      return getEyeData(normalized);
    } catch (e) {
      console.warn("TFJS detection error", e);
      return null;
    }
  }

  const startCamera = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
      });
      videoRef.current.srcObject = stream;
      videoRef.current.play();
      setCameraStarted(true);
      setCameraError(null);
      setCalibrationMode(true);
      setCalibrationStep(0);
    } catch (err) {
      console.error("Camera error:", err);
      setCameraError(err.message || "Falha ao acessar a câmera");
    }
  }, []);

  useEffect(() => {
    if (backgroundMedia && !cameraStarted) {
      const timeoutId = window.setTimeout(() => {
        startCamera();
      }, 0);
      return () => window.clearTimeout(timeoutId);
    }
  }, [backgroundMedia, cameraStarted, startCamera]);

  const getEyeData = (landmarks) => {
    const rOuter = landmarks[33],
      rInner = landmarks[133],
      rIris = landmarks[468];
    const lOuter = landmarks[263],
      lInner = landmarks[362],
      lIris = landmarks[473];
    const rTop = landmarks[159],
      rBottom = landmarks[145];
    const lTop = landmarks[386],
      lBottom = landmarks[374];

    const rCenter = {
      x: (rOuter.x + rInner.x) / 2,
      y: (rOuter.y + rInner.y) / 2,
    };
    const lCenter = {
      x: (lOuter.x + lInner.x) / 2,
      y: (lOuter.y + lInner.y) / 2,
    };

    const rWidth = Math.max(
      1e-6,
      Math.hypot(rOuter.x - rInner.x, rOuter.y - rInner.y),
    );
    const lWidth = Math.max(
      1e-6,
      Math.hypot(lOuter.x - lInner.x, lOuter.y - lInner.y),
    );
    const rHeight = Math.max(
      1e-6,
      Math.hypot(rTop.x - rBottom.x, rTop.y - rBottom.y),
    );
    const lHeight = Math.max(
      1e-6,
      Math.hypot(lTop.x - lBottom.x, lTop.y - lBottom.y),
    );

    const rEAR = rHeight / rWidth;
    const lEAR = lHeight / lWidth;

    const rX = (rIris.x - rCenter.x) / rWidth;
    const rY = (rIris.y - rCenter.y) / rHeight;
    const lX = (lIris.x - lCenter.x) / lWidth;
    const lY = (lIris.y - lCenter.y) / lHeight;

    const avgX = (rX + lX) / 2;
    const avgY = (rY + lY) / 2;
    const avgEAR = (rEAR + lEAR) / 2;

    const nose = landmarks[1];
    const eyeCenter = landmarks[168];
    const faceWidth = Math.hypot(
      landmarks[234].x - landmarks[454].x,
      landmarks[234].y - landmarks[454].y,
    );

    const headYaw = (lOuter.z - rOuter.z) * 10;
    const headPitch = (nose.y - eyeCenter.y) / faceWidth;
    const roll = Math.atan2(lCenter.y - rCenter.y, lCenter.x - rCenter.x);

    const normYaw = headYaw * 0.01;
    const normPitch = headPitch;
    const normRoll = roll;

    return [
      1,
      avgX,
      avgY,
      avgEAR,
      avgX * avgY,
      avgX * avgX,
      avgY * avgY,
      normYaw,
      normPitch,
      normRoll,
    ];
  };

  useEffect(() => {
    if (!cameraStarted) return;

    let cancelled = false;

    const predictLoop = async () => {
      const nowSec = performance.now() / 1000;
      if (lastLoopTimeRef.current == null) lastLoopTimeRef.current = nowSec;
      const loopDt = nowSec - lastLoopTimeRef.current;
      lastLoopTimeRef.current = nowSec;

      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        if (!cancelled) {
          requestRef.current = requestAnimationFrame(predictLoop);
        }
        return;
      }

      if (video.currentTime !== lastVideoTimeRef.current) {
        lastVideoTimeRef.current = video.currentTime;
        const results = faceLandmarkerRef.current.detectForVideo(
          video,
          performance.now(),
        );

        const ctx = canvasRef.current.getContext("2d");
        canvasRef.current.width = video.videoWidth;
        canvasRef.current.height = video.videoHeight;
        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);

        if (results.faceLandmarks && results.faceLandmarks.length > 0) {
          const landmarks = results.faceLandmarks[0];

          const faceWidth = Math.abs(landmarks[234].x - landmarks[454].x);

          const currentProps = latestProps.current;
          const nose = landmarks[1];
          const isCenteredX = nose.x > 0.35 && nose.x < 0.65;
          const isCenteredY = nose.y > 0.35 && nose.y < 0.75;
          const isRightDistance = faceWidth > 0.25 && faceWidth < 0.55;

          const isHeadValid = currentProps.experimentMode
            ? faceWidth > 0.15 && faceWidth < 0.8
            : isCenteredX && isCenteredY && isRightDistance;

          if (guideRef.current && warningRef.current) {
            if (!isHeadValid) {
              guideRef.current.style.borderColor = "red";
              warningRef.current.style.opacity = "1";
            } else {
              guideRef.current.style.borderColor = "rgba(0, 255, 0, 0.6)";
              warningRef.current.style.opacity = "0";
            }
          }

          const utils = new DrawingUtils(ctx);
          utils.drawConnectors(
            landmarks,
            FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS,
            { color: "#00FF00" },
          );
          utils.drawConnectors(
            landmarks,
            FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS,
            { color: "#00FF00" },
          );

          if (isHeadValid) {
            const features = getEyeData(landmarks);

            frameBuffer.current.push(features);
            if (frameBuffer.current.length > 30) frameBuffer.current.shift();

            const faceScore = Math.max(
              0,
              Math.min(1, (faceWidth - 0.25) / (0.55 - 0.25)),
            );
            const mediapipeConf =
              (isHeadValid ? 0.75 : 0.4) * 0.6 + faceScore * 0.4;

            let tfFeatures = null;
            const point = CALIBRATION_POINTS[calibrationStep] || {
              x: 0.5,
              y: 0.5,
            };
            const isCornerPoint =
              calibrationMode &&
              (point.x < 0.2 || point.x > 0.8) &&
              (point.y < 0.2 || point.y > 0.8);

            const useTF =
              !currentProps.experimentMode &&
              (mediapipeConf < 0.7 || isCornerPoint);
            if (useTF) {
              tfFeatures = await detectWithTFJS(video);
            }

            if (!calibrationMode && modelX.current && modelY.current) {
              let predXm = dot(modelX.current, features);
              let predYm = dot(modelY.current, features);

              let finalPredX = predXm;
              let finalPredY = predYm;

              if (tfFeatures) {
                const predXt = dot(modelX.current, tfFeatures);
                const predYt = dot(modelY.current, tfFeatures);
                const tfConf = 0.8;
                const wM = mediapipeConf;
                const wT = tfConf;
                finalPredX = (wM * predXm + wT * predXt) / (wM + wT);
                finalPredY = (wM * predYm + wT * predYt) / (wM + wT);
              }

              finalPredX = clamp(finalPredX, 0, 1);
              finalPredY = clamp(finalPredY, 0, 1);

              latestPredictionRef.current = {
                x: finalPredX,
                y: finalPredY,
                screenWidth: window.innerWidth,
                screenHeight: window.innerHeight,
                imageName: currentProps.backgroundMedia ? "user_media" : "",
              };

              const targetX = clamp(
                finalPredX * window.innerWidth,
                0,
                window.innerWidth,
              );
              const targetY = clamp(
                finalPredY * window.innerHeight,
                0,
                window.innerHeight,
              );

              const alpha = 0.18;
              cursor.current.x =
                alpha * targetX + (1 - alpha) * cursor.current.x;
              cursor.current.y =
                alpha * targetY + (1 - alpha) * cursor.current.y;

              if (dotRef.current && !hideUIDuringExperiment) {
                dotRef.current.style.transform = `translate(${cursor.current.x}px, ${cursor.current.y}px)`;
                dotRef.current.style.opacity = 1;
              }
            }
          }
        }
      }

      const currentProps = latestProps.current;
      if (
        currentProps.recording &&
        latestPredictionRef.current &&
        Number.isFinite(loopDt) &&
        loopDt >= 0
      ) {
        sampleAccumulatorRef.current += loopDt;
        while (sampleAccumulatorRef.current >= TARGET_SAMPLE_DT) {
          sampleAccumulatorRef.current -= TARGET_SAMPLE_DT;
          const frameIndex = sampleFrameRef.current;
          sampleFrameRef.current += 1;

          const sample = {
            frameIndex,
            timeSec: frameIndex / TARGET_SAMPLE_HZ,
            timestamp: Date.now(),
            ...latestPredictionRef.current,
          };

          experimentSamples.current.push(sample);
          try {
            currentProps.onSample(sample);
          } catch (e) {
            console.error("onSample error:", e);
          }
        }
      }

      if (!cancelled) {
        requestRef.current = requestAnimationFrame(predictLoop);
      }
    };

    requestRef.current = requestAnimationFrame(predictLoop);

    return () => {
      cancelled = true;
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, [cameraStarted, calibrationMode, calibrationStep, hideUIDuringExperiment]);

  const handleCalibrationClick = () => {
    if (frameBuffer.current.length === 0) {
      alert("Mantenha o rosto dentro do círculo verde para calibrar!");
      return;
    }

    const point = CALIBRATION_POINTS[calibrationStep];

    // Verifica estabilidade (fixation) antes de aceitar amostras
    const stdX = computeStd(frameBuffer.current, 1); // avgX index
    const stdY = computeStd(frameBuffer.current, 2); // avgY index
    const stdEAR = computeStd(frameBuffer.current, 3);
    const stable = stdX < 0.025 && stdY < 0.025 && stdEAR < 0.02;

    if (!stable) {
      alert(
        "Mantenha o olhar fixo no ponto por mais um instante antes de confirmar.",
      );
      return;
    }

    // add frames from buffer to dataset
    frameBuffer.current.forEach((feat) => {
      calibrationDataset.current.push({
        features: feat,
        targetX: point.x,
        targetY: point.y,
      });
    });

    if (calibrationStep === CALIBRATION_POINTS.length - 1) {
      // Use RANSAC robust linear fit
      modelX.current = ransacLinear(
        calibrationDataset.current,
        (s) => s.targetX,
        { iterations: 300, threshold: 0.05 },
      );
      modelY.current = ransacLinear(
        calibrationDataset.current,
        (s) => s.targetY,
        { iterations: 300, threshold: 0.05 },
      );

      setCalibrationMode(false);
      if (dotRef.current) dotRef.current.style.opacity = 0;
      try {
        onCalibrationComplete();
      } catch (err) {
        console.warn("onCalibrationComplete error:", err);
      }
    } else {
      setCalibrationStep((prev) => prev + 1);
    }
  };

  // --- LÓGICA DA CÂMERA INTELIGENTE ---
  // Verifica se o ponto atual da calibração está no quadrante inferior direito
  const currentPoint = CALIBRATION_POINTS[calibrationStep] || {
    x: 0.5,
    y: 0.5,
  };
  const isBottomRight =
    calibrationMode && currentPoint.x > 0.6 && currentPoint.y > 0.6;

  return (
    <div
      style={{
        width: "100vw",
        height: "100vh",
        overflow: "hidden",
        position: "relative",
        background: experimentMode ? "transparent" : "#f8f9fa",
      }}
    >
      <div
        ref={dotRef}
        style={{
          position: "absolute",
          width: 30,
          height: 30,
          borderRadius: "50%",
          background: "rgba(255, 0, 0, 0.8)",
          top: -15,
          left: -15,
          pointerEvents: "none",
          zIndex: 9998,
          boxShadow: "0 0 15px rgba(255,0,0,0.5)",
          willChange: "transform",
          opacity: 0,
          transition: "opacity 0.3s",
        }}
      />

      {calibrationMode && cameraStarted && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            background: "rgba(255,255,255,1)",
            zIndex: 99999,
          }}
        >
          <h2 style={{ textAlign: "center", marginTop: "30px", color: "#333" }}>
            Mantenha o rosto na marcação, olhe para o ponto azul e clique. (
            {calibrationStep + 1}/{CALIBRATION_POINTS.length})
          </h2>

          <button
            onClick={handleCalibrationClick}
            style={{
              position: "absolute",
              left: `${CALIBRATION_POINTS[calibrationStep].x * 100}%`,
              top: `${CALIBRATION_POINTS[calibrationStep].y * 100}%`,
              transform: "translate(-50%, -50%)",
              width: 50,
              height: 50,
              borderRadius: "50%",
              border: "none",
              background: "#007bff",
              cursor: "pointer",
              boxShadow: "0 0 20px rgba(0, 123, 255, 0.6)",
            }}
          />
        </div>
      )}

      {!cameraStarted && (
        <div
          style={{
            position: "absolute",
            top: "50%",
            left: "50%",
            transform: "translate(-50%, -50%)",
            zIndex: 10,
            textAlign: "center",
          }}
        >
          {cameraError && (
            <div
              style={{
                background: "#f8d7da",
                color: "#721c24",
                padding: "16px",
                borderRadius: 8,
                marginBottom: "16px",
                maxWidth: 400,
              }}
            >
              ⚠️ {cameraError}
              <p style={{ fontSize: 12, marginTop: 8 }}>
                Verifique as permissões da câmera no navegador
              </p>
            </div>
          )}
          <button
            disabled={!isLoaded}
            onClick={startCamera}
            style={{
              padding: "16px 32px",
              fontSize: 18,
              borderRadius: 8,
              border: "none",
              cursor: cameraError ? "pointer" : "default",
              background:
                isLoaded && !cameraError
                  ? "#28a745"
                  : cameraError
                    ? "#ffc107"
                    : "#6c757d",
              color: "white",
            }}
          >
            {isLoaded ? "Iniciar Calibração" : "Carregando..."}
          </button>
        </div>
      )}

      {/* CAIXA DA WEBCAM (COM POSIÇÃO DINÂMICA E PROTEÇÃO DE CLIQUE) */}
      <div
        style={{
          position: "absolute",
          // Mágica CSS: se o ponto for embaixo-direita, a câmera vai pro topo-esquerda
          top: isBottomRight ? 20 : "calc(100vh - 260px)",
          left: isBottomRight ? 20 : "calc(100vw - 340px)",
          width: 320,
          height: 240,
          borderRadius: 12,
          overflow: "hidden",
          background: "#000",
          boxShadow: "0 4px 12px rgba(0,0,0,0.4)",
          opacity: cameraStarted ? 1 : 0,
          transition:
            "top 0.4s ease-in-out, left 0.4s ease-in-out, opacity 0.5s",
          zIndex: 999999,
          pointerEvents: "none", // GARANTE que você sempre consiga clicar através da câmera caso o mouse passe por cima dela
        }}
      >
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            position: "absolute",
            transform: "scaleX(-1)",
          }}
        />
        <canvas
          ref={canvasRef}
          style={{
            width: "100%",
            height: "100%",
            position: "absolute",
            pointerEvents: "none",
            transform: "scaleX(-1)",
          }}
        />

        <div
          ref={guideRef}
          style={{
            position: "absolute",
            top: "15%",
            left: "25%",
            width: "50%",
            height: "70%",
            borderRadius: "50%",
            border: "4px solid rgba(255,255,255,0.4)",
            boxSizing: "border-box",
            pointerEvents: "none",
            transition: "border-color 0.2s",
          }}
        />

        <div
          ref={warningRef}
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            width: "100%",
            padding: "8px",
            background: "rgba(255, 0, 0, 0.8)",
            color: "white",
            textAlign: "center",
            fontWeight: "bold",
            fontSize: "14px",
            boxSizing: "border-box",
            opacity: 0,
            transition: "opacity 0.2s",
            pointerEvents: "none",
          }}
        >
          Centralize e aproxime o rosto!
        </div>
      </div>
    </div>
  );
}
