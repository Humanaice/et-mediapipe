import { exportTestsToCSV } from "../utils/csv";

export default function ExperimentResult({ data, onBack, duration }) {
  const handleDownload = () => {
    const csv = exportTestsToCSV(data);
    // store aggregated tests in localStorage
    const key = "eyetracking_tests_csv";
    const existing = localStorage.getItem(key);
    let out = csv;
    if (existing) {
      const parts = csv.split("\n");
      if (parts.length > 1) {
        const rows = parts.slice(1).join("\n");
        out = existing + "\n" + rows;
      }
    }
    localStorage.setItem(key, out);

    const blob = new Blob([out], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `eyetracking_runs.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      style={{
        width: "100vw",
        height: "100vh",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        background: "#f8f9fa",
        padding: 24,
      }}
    >
      <h1>Experimento Concluído</h1>
      <div style={{ marginBottom: 24, textAlign: "center" }}>
        <p>
          <strong>Duração:</strong> {duration}s
        </p>
        <p>
          <strong>Amostras coletadas:</strong> {data.length}
        </p>
        <p>
          <strong>Taxa:</strong> {(data.length / duration).toFixed(2)} Hz
        </p>
      </div>
      <div style={{ display: "flex", gap: 12 }}>
        <button
          onClick={onBack}
          style={{
            padding: "12px 24px",
            fontSize: 16,
            borderRadius: 8,
            border: "none",
            background: "#6c757d",
            color: "white",
            cursor: "pointer",
          }}
        >
          Voltar ao Início
        </button>
        <button
          onClick={handleDownload}
          style={{
            padding: "12px 24px",
            fontSize: 16,
            borderRadius: 8,
            border: "none",
            background: "#28a745",
            color: "white",
            cursor: "pointer",
          }}
        >
          Baixar CSV
        </button>
      </div>
    </div>
  );
}
