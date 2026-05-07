import { useEffect, useRef, useState } from "react";
import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "@mediapipe/tasks-vision";

export default function FaceDetection() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const faceLandmarkerRef = useRef(null);
  const requestRef = useRef(null);

  const [isLoaded, setIsLoaded] = useState(false);
  const [hasCameraPermission, setHasCameraPermission] = useState(false);

  // Passo 1: Inicializar o Face Landmarker
  useEffect(() => {
    const initializeModel = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm",
        );

        faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(
          vision,
          {
            baseOptions: {
              // Usando o modelo padrão hospedado pelo Google
              modelAssetPath:
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
              delegate: "GPU",
            },
            outputFaceBlendshapes: true,
            runningMode: "VIDEO",
            numFaces: 1,
          },
        );

        setIsLoaded(true);
      } catch (error) {
        console.error("Erro ao carregar o modelo do MediaPipe:", error);
      }
    };

    initializeModel();

    // Cleanup caso o componente seja desmontado
    return () => {
      if (faceLandmarkerRef.current) {
        faceLandmarkerRef.current.close();
      }
      if (requestRef.current) {
        cancelAnimationFrame(requestRef.current);
      }
    };
  }, []);

  // Passo 2: Ligar a Câmera e Iniciar o Loop de Predição
  const startCamera = async () => {
    if (!faceLandmarkerRef.current) return;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.addEventListener("loadeddata", predictWebcam);
        setHasCameraPermission(true);
      }
    } catch (error) {
      console.error("Erro ao acessar a câmera:", error);
    }
  };

  // Passo 3: O Loop de Processamento (Render Loop)
  let lastVideoTime = -1;
  const predictWebcam = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const faceLandmarker = faceLandmarkerRef.current;

    if (!video || !canvas || !faceLandmarker) return;

    const ctx = canvas.getContext("2d");
    const drawingUtils = new DrawingUtils(ctx);

    // Ajusta o tamanho do canvas para corresponder ao vídeo
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // Detecta o rosto apenas se o tempo do vídeo avançou
    let startTimeMs = performance.now();
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;

      const results = faceLandmarker.detectForVideo(video, startTimeMs);

      // Limpa o frame anterior do canvas
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Desenha os resultados
      if (results.faceLandmarks) {
        for (const landmarks of results.faceLandmarks) {
          drawingUtils.drawConnectors(
            landmarks,
            FaceLandmarker.FACE_LANDMARKS_TESSELATION,
            { color: "#C0C0C070", lineWidth: 1 },
          );
          drawingUtils.drawConnectors(
            landmarks,
            FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
            { color: "#FF3030" },
          );
          drawingUtils.drawConnectors(
            landmarks,
            FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
            { color: "#30FF30" },
          );
          drawingUtils.drawConnectors(
            landmarks,
            FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
            { color: "#E0E0E0" },
          );
          drawingUtils.drawConnectors(
            landmarks,
            FaceLandmarker.FACE_LANDMARKS_LIPS,
            { color: "#E0E0E0" },
          );
        }
      }
    }

    // Chama o próximo frame
    requestRef.current = requestAnimationFrame(predictWebcam);
  };

  return (
    <div
      style={{
        position: "relative",
        width: "640px",
        height: "480px",
        margin: "0 auto",
      }}
    >
      {!hasCameraPermission && (
        <button
          onClick={startCamera}
          disabled={!isLoaded}
          style={{ position: "absolute", zIndex: 10, padding: "10px 20px" }}
        >
          {isLoaded ? "Ativar Câmera" : "Carregando Modelo..."}
        </button>
      )}

      {/* Vídeo rodando no fundo */}
      <video
        ref={videoRef}
        autoPlay
        playsInline
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          width: "100%",
          height: "100%",
          objectFit: "cover",
        }}
      />

      {/* Canvas transparente onde os landmarks são desenhados por cima do vídeo */}
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          width: "100%",
          height: "100%",
          pointerEvents: "none",
        }}
      />
    </div>
  );
}
