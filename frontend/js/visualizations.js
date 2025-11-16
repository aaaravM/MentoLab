document.addEventListener("DOMContentLoaded", () => {
  const fpCanvas = document.getElementById("fingerprint-chart");
  if (fpCanvas && window.Chart) {
    window.fingerprintChart = new Chart(fpCanvas, {
      type: "radar",
      data: {
        labels: ["Code", "Math", "Retrieval", "Planning", "Theory"],
        datasets: [
          {
            label: "Fingerprint",
            data: [0.2, 0.2, 0.2, 0.2, 0.2],
            backgroundColor: "rgba(123, 91, 255, 0.2)",
            borderColor: "#7b5bff",
          },
        ],
      },
      options: {
        scales: {
          r: {
            beginAtZero: true,
            suggestedMax: 1,
            grid: { color: "rgba(255,255,255,0.2)" },
            pointLabels: { color: "#f5f7ff" },
          },
        },
        plugins: { legend: { labels: { color: "#f5f7ff" } } },
      },
    });
  }

  ApiClient.profile()
    .then((profile) => {
      if (!window.fingerprintChart) return;
      const avg = profile.tracks[0]?.metrics || {};
      window.fingerprintChart.data.datasets[0].data = [
        avg.code_accuracy || 0.2,
        avg.math_reasoning || 0.2,
        avg.retrieval_reasoning || 0.2,
        avg.planning || 0.2,
        avg.theory_depth || 0.2,
      ];
      window.fingerprintChart.update();
    })
    .catch(() => {});
});
