export function exportTestsToCSV(samples) {
  // Produce a CSV with a single test row using similar format to provided example
  // Header: Id,Ip,Data-Hora,Nome,Etapas,Amostra,Et,Tempo,Eixo X,Eixo Y,Altura Tela,Largura Tela,Imagen Sorteada
  const header = [
    "Id",
    "Ip",
    "Data-Hora",
    "Nome",
    "Etapas",
    "Amostra",
    "Et",
    "Tempo",
    "Eixo X",
    "Eixo Y",
    "Altura Tela",
    "Largura Tela",
    "Imagen Sorteada",
  ];

  const safeSamples = Array.isArray(samples) ? samples : [];
  const now = new Date();
  const dateStr = now.toISOString().replace("T", " ").split(".")[0];
  const eixoX = safeSamples.map((s) => Number(s.x || 0).toFixed(6)).join(";");
  const eixoY = safeSamples.map((s) => Number(s.y || 0).toFixed(6)).join(";");
  const altura = safeSamples
    .map((s) => s.screenHeight || window.innerHeight)
    .join(";");
  const largura = safeSamples
    .map((s) => s.screenWidth || window.innerWidth)
    .join(";");
  const tempoSegundos = safeSamples
    .map((s, i) => {
      if (typeof s.timeSec === "number" && Number.isFinite(s.timeSec)) {
        return s.timeSec.toFixed(6);
      }
      return (i / 60).toFixed(6);
    })
    .join(";");

  const row = [
    1,
    "desativado",
    dateStr,
    "participant",
    1,
    "",
    1,
    tempoSegundos,
    eixoX,
    eixoY,
    altura,
    largura,
    safeSamples[0] && safeSamples[0].imageName ? safeSamples[0].imageName : "",
  ];

  const csv =
    header.join(",") +
    "\n" +
    row.map((cell) => '"' + String(cell).replace(/"/g, '""') + '"').join(",");
  return csv;
}
