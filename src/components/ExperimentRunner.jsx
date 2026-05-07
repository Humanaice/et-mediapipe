import { useEffect, useRef, useState, useCallback } from "react";
import FaceDetection from "./FaceDetection";
import ExperimentResult from "./ExperimentResult";

export default function ExperimentRunner({ fileData, duration, onBack }) {
  const [recording, setRecording] = useState(false);
  const [collected, setCollected] = useState([]);
  const [finished, setFinished] = useState(false);
  const [timeLeft, setTimeLeft] = useState(duration);

  const timerRef = useRef(null);
  const startTimeRef = useRef(null);
  const tickRef = useRef(null);

  // A MÁGICA AQUI: O Ref fura o Stale Closure do React
  const isRecordingRef = useRef(false);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
      if (tickRef.current) clearInterval(tickRef.current);
    };
  }, []);

  const handleCalibrationDone = () => {
    // Inicia o experimento após a calibração
    setRecording(true);
    isRecordingRef.current = true; // Atualiza a Ref síncrona
    setCollected([]);
    startTimeRef.current = Date.now();
    setTimeLeft(duration);

    // Atualiza o display do tempo
    tickRef.current = setInterval(() => {
      const elapsed = (Date.now() - startTimeRef.current) / 1000;
      const remaining = Math.max(0, duration - elapsed);
      setTimeLeft(remaining);

      if (remaining <= 0) {
        clearInterval(tickRef.current);
        setRecording(false);
        isRecordingRef.current = false;
        setFinished(true);
      }
    }, 100);

    // Backup
    timerRef.current = setTimeout(() => {
      setRecording(false);
      isRecordingRef.current = false;
      setFinished(true);
    }, duration * 1000);
  };

  const handleSample = useCallback((sample) => {
    // Lemos a Ref em vez do State para não ficarmos presos no falso do primeiro render
    if (!isRecordingRef.current) return;
    setCollected((s) => {
      const updated = [...s, sample];
      if (updated.length % 10 === 0)
        console.log(`Coletadas ${updated.length} amostras`);
      return updated;
    });
  }, []);

  if (finished) {
    return (
      <ExperimentResult data={collected} onBack={onBack} duration={duration} />
    );
  }

  return (
    <div style={{ position: "relative", width: "100vw", height: "100vh" }}>
      {/* Mídia de Fundo */}
      {fileData && (
        <div
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            width: "100%",
            height: "100%",
            backgroundImage: fileData.startsWith("data:video")
              ? "none"
              : `url(${fileData})`,
            backgroundSize: "cover",
            backgroundPosition: "center",
            zIndex: 0,
          }}
        >
          {fileData.startsWith("data:video") && (
            <video
              src={fileData}
              autoPlay
              loop
              muted
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
              }}
            />
          )}
        </div>
      )}

      <FaceDetection
        backgroundMedia={fileData}
        experimentMode={true}
        recording={recording}
        onCalibrationComplete={handleCalibrationDone}
        onSample={handleSample}
        hideUIDuringExperiment={true}
      />
    </div>
  );
}
