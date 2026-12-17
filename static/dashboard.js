const dashboard = window.dashboardData || {};

Chart.defaults.font.family = "Manrope, system-ui, sans-serif";
Chart.defaults.color = "#98a4bd";

const sentiment = dashboard.sentiment_counts || { Positive: 0, Negative: 0, Neutral: 0 };
new Chart(document.getElementById("sentimentChart"), {
  type: "doughnut",
  data: {
    labels: ["Positive", "Negative", "Neutral"],
    datasets: [{
      data: [sentiment.Positive, sentiment.Negative, sentiment.Neutral],
      backgroundColor: ["#42d5a1", "#ff7287", "#f2bc64"],
      borderColor: "#151d35",
      borderWidth: 5,
      hoverOffset: 5,
    }],
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    cutout: "68%",
    plugins: {
      legend: { position: "bottom", labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 7, boxHeight: 7, padding: 16, font: { size: 10, weight: 700 } } },
      tooltip: { backgroundColor: "#0b1024", borderColor: "#27324c", borderWidth: 1, padding: 10 },
    },
  },
});

const modelMetrics = dashboard.model_metrics || {};
const modelNames = Object.keys(modelMetrics);
new Chart(document.getElementById("modelChart"), {
  type: "bar",
  data: {
    labels: modelNames,
    datasets: [
      { label: "Accuracy", data: modelNames.map((name) => modelMetrics[name].accuracy), backgroundColor: "#8b7cf6", borderRadius: 5, borderSkipped: false },
      { label: "Macro F1", data: modelNames.map((name) => modelMetrics[name].f1_macro), backgroundColor: "#38c6c8", borderRadius: 5, borderSkipped: false },
      { label: "Weighted F1", data: modelNames.map((name) => modelMetrics[name].f1_weighted), backgroundColor: "#ff7287", borderRadius: 5, borderSkipped: false },
    ],
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      x: { grid: { display: false }, border: { display: false }, ticks: { font: { size: 9, weight: 700 } } },
      y: { beginAtZero: true, max: 1, grid: { color: "rgba(156,169,211,.08)" }, border: { display: false }, ticks: { callback: (value) => `${Math.round(value * 100)}%`, font: { size: 9 } } },
    },
    plugins: { legend: { position: "bottom", labels: { usePointStyle: true, boxWidth: 7, boxHeight: 7, padding: 14, font: { size: 9, weight: 700 } } }, tooltip: { callbacks: { label: (context) => `${context.dataset.label}: ${(context.raw * 100).toFixed(1)}%` } } },
  },
});

const confusionMatrices = dashboard.confusion_matrices || {};
const confusionLabels = ["Negative", "Neutral", "Positive"];

function renderHeatmap(modelName) {
  const matrix = confusionMatrices[modelName] || [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const table = document.getElementById("confusionHeatmap");
  const allValues = matrix.flat();
  const maxValue = Math.max(...allValues, 1);

  let html = '<thead><tr><th></th>' + confusionLabels.map((label) => `<th>Pred. ${label}</th>`).join("") + "</tr></thead><tbody>";
  matrix.forEach((row, rowIndex) => {
    html += `<tr><th>Actual ${confusionLabels[rowIndex]}</th>`;
    row.forEach((value) => {
      const intensity = value / maxValue;
      const red = Math.round(78 + (255 - 78) * intensity);
      const green = Math.round(136 + (114 - 136) * intensity);
      const blue = Math.round(255 + (135 - 255) * intensity);
      html += `<td style="background:rgba(${red},${green},${blue},${0.18 + intensity * 0.72})">${value}</td>`;
    });
    html += "</tr>";
  });
  table.innerHTML = html;
}

const confusionSelect = document.getElementById("confusionModel");
if (confusionSelect) {
  renderHeatmap(confusionSelect.value);
  confusionSelect.addEventListener("change", (event) => renderHeatmap(event.target.value));
}

const trend = dashboard.trend || { labels: [], positive: [], negative: [], neutral: [] };
new Chart(document.getElementById("trendChart"), {
  type: "line",
  data: {
    labels: trend.labels,
    datasets: [
      { label: "Positive", data: trend.positive, borderColor: "#42d5a1", backgroundColor: "rgba(66,213,161,.08)", borderWidth: 2, tension: .42, fill: true, pointRadius: 3, pointHoverRadius: 5 },
      { label: "Negative", data: trend.negative, borderColor: "#ff7287", backgroundColor: "rgba(255,114,135,.04)", borderWidth: 2, tension: .42, fill: true, pointRadius: 3, pointHoverRadius: 5 },
      { label: "Neutral", data: trend.neutral, borderColor: "#f2bc64", backgroundColor: "rgba(242,188,100,.04)", borderWidth: 2, tension: .42, fill: true, pointRadius: 3, pointHoverRadius: 5 },
    ],
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { intersect: false, mode: "index" },
    scales: {
      x: { grid: { display: false }, border: { display: false }, ticks: { maxTicksLimit: 8, font: { size: 9 } } },
      y: { beginAtZero: true, precision: 0, grid: { color: "rgba(156,169,211,.08)" }, border: { display: false }, ticks: { stepSize: 1, font: { size: 9 } } },
    },
    plugins: { legend: { position: "bottom", labels: { usePointStyle: true, boxWidth: 7, boxHeight: 7, padding: 14, font: { size: 9, weight: 700 } } } },
  },
});

const menuButton = document.getElementById("menuButton");
const sidebar = document.getElementById("sidebar");
if (menuButton && sidebar) {
  menuButton.addEventListener("click", () => {
    sidebar.classList.toggle("open");
    menuButton.setAttribute("aria-expanded", sidebar.classList.contains("open") ? "true" : "false");
  });
}

const fileInput = document.getElementById("file");
const uploadLabel = fileInput ? fileInput.closest(".upload-zone") : null;
if (fileInput && uploadLabel) {
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
      uploadLabel.querySelector("strong").textContent = fileInput.files[0].name;
    }
  });
}
