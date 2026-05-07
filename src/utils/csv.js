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

  const now = new Date();
  const dateStr = now.toISOString().replace("T", " ").split(".")[0];
  const eixoX = samples.map((s) => s.x.toFixed(3)).join(";");
  const eixoY = samples.map((s) => s.y.toFixed(3)).join(";");
  const altura = samples
    .map((s) => s.screenHeight || window.innerHeight)
    .join(";");
  const largura = samples
    .map((s) => s.screenWidth || window.innerWidth)
    .join(";");

  const row = [
    1,
    "desativado",
    dateStr,
    "participant",
    1,
    "",
    1,
    samples.map((s) => s.timestamp).join(";"),
    eixoX,
    eixoY,
    altura,
    largura,
    samples[0] && samples[0].imageName ? samples[0].imageName : "",
  ];

  const csv =
    header.join(",") +
    "\n" +
    row.map((cell) => '"' + String(cell).replace(/"/g, '""') + '"').join(",");
  return csv;
}
