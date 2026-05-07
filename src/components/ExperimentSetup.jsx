import { useState } from "react";

export default function ExperimentSetup({ onStart }) {
  const [fileData, setFileData] = useState(null);
  const [duration, setDuration] = useState(10);

  const handleFile = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => setFileData(reader.result);
    reader.readAsDataURL(f);
  };

  return (
    <div style={{ padding: 24 }}>
      <h2>Configurar Experimento</h2>
      <div style={{ marginBottom: 12 }}>
        <label>
          Escolher imagem ou vídeo de fundo:
          <input type="file" accept="image/*,video/*" onChange={handleFile} />
        </label>
      </div>
      <div style={{ marginBottom: 12 }}>
        <label>
          Duração (segundos):
          <input
            type="number"
            min={5}
            max={600}
            value={duration}
            onChange={(e) => setDuration(Number(e.target.value))}
            style={{ marginLeft: 8, width: 80 }}
          />
        </label>
      </div>
      <div>
        <button
          disabled={!fileData}
          onClick={() => onStart({ fileData, duration })}
          style={{ padding: "8px 16px" }}
        >
          Começar Experimento
        </button>
      </div>
    </div>
  );
}
