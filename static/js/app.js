(() => {
  const root = document.documentElement;
  const storedTheme = localStorage.getItem("movie-ml-theme");
  if (storedTheme) {
    root.dataset.theme = storedTheme;
  }

  const themeToggle = document.getElementById("themeToggle");
  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const nextTheme = root.dataset.theme === "dark" ? "light" : "dark";
      root.dataset.theme = nextTheme;
      localStorage.setItem("movie-ml-theme", nextTheme);
    });
  }

  const loadingOverlay = document.getElementById("loadingOverlay");
  const searchForm = document.getElementById("searchForm");
  const movieInput = document.getElementById("movieInput");
  const suggestionList = document.getElementById("suggestionList");
  let suggestionTimer = 0;

  function showLoading() {
    if (loadingOverlay) {
      loadingOverlay.classList.add("is-visible");
      loadingOverlay.setAttribute("aria-hidden", "false");
    }
  }

  function saveRecent(title) {
    const cleanTitle = String(title || "").trim();
    if (!cleanTitle) return;
    const recent = JSON.parse(localStorage.getItem("movie-ml-recent") || "[]");
    const next = [cleanTitle, ...recent.filter((item) => item !== cleanTitle)].slice(0, 8);
    localStorage.setItem("movie-ml-recent", JSON.stringify(next));
  }

  function renderRecent() {
    const target = document.getElementById("recentSearches");
    if (!target) return;
    const recent = JSON.parse(localStorage.getItem("movie-ml-recent") || "[]");
    if (!recent.length) {
      target.innerHTML = '<div class="empty-state compact">No recent searches yet.</div>';
      return;
    }
    target.innerHTML = recent
      .map((title) => {
        const encoded = encodeURIComponent(title);
        return `<a href="/recommendations?movie=${encoded}">${escapeHtml(title)}</a>`;
      })
      .join("");
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  async function updateSuggestions(query) {
    if (!suggestionList) return;
    if (!query.trim()) {
      suggestionList.classList.remove("is-open");
      suggestionList.innerHTML = "";
      return;
    }
    const response = await fetch(`/api/suggestions?q=${encodeURIComponent(query)}`);
    const suggestions = await response.json();
    if (!suggestions.length) {
      suggestionList.classList.remove("is-open");
      suggestionList.innerHTML = "";
      return;
    }
    suggestionList.innerHTML = suggestions
      .map((title) => `<button type="button" role="option">${escapeHtml(title)}</button>`)
      .join("");
    suggestionList.classList.add("is-open");
  }

  if (movieInput && suggestionList) {
    movieInput.addEventListener("input", () => {
      clearTimeout(suggestionTimer);
      suggestionTimer = window.setTimeout(() => {
        updateSuggestions(movieInput.value).catch(() => {
          suggestionList.classList.remove("is-open");
        });
      }, 140);
    });

    suggestionList.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      movieInput.value = button.textContent;
      suggestionList.classList.remove("is-open");
      movieInput.focus();
    });

    document.addEventListener("click", (event) => {
      if (!event.target.closest(".search-input-wrap")) {
        suggestionList.classList.remove("is-open");
      }
    });
  }

  if (searchForm && movieInput) {
    searchForm.addEventListener("submit", () => {
      saveRecent(movieInput.value);
      showLoading();
    });
  }

  const selectedMovie = document.querySelector("[data-current-title]");
  if (selectedMovie) {
    saveRecent(selectedMovie.dataset.currentTitle);
  }

  renderRecent();

  function setupCanvas(canvas) {
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 320;
    const height = canvas.clientHeight || 260;
    canvas.width = Math.floor(width * ratio);
    canvas.height = Math.floor(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = "12px Inter, system-ui, sans-serif";
    ctx.fillStyle = getComputedStyle(root).getPropertyValue("--text");
    return { ctx, width, height };
  }

  function drawNoData(ctx, width, height) {
    ctx.fillStyle = getComputedStyle(root).getPropertyValue("--muted");
    ctx.textAlign = "center";
    ctx.fillText("No data available", width / 2, height / 2);
  }

  function drawBarChart(canvas, items, color) {
    const { ctx, width, height } = setupCanvas(canvas);
    if (!items || !items.length) {
      drawNoData(ctx, width, height);
      return;
    }
    const maxValue = Math.max(...items.map((item) => item.value), 1);
    const left = 116;
    const right = 24;
    const top = 18;
    const rowHeight = Math.max(22, (height - top - 16) / items.length);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    items.forEach((item, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      const barWidth = ((width - left - right) * item.value) / maxValue;
      ctx.fillStyle = getComputedStyle(root).getPropertyValue("--muted");
      ctx.fillText(truncateLabel(item.label, 15), left - 10, y);
      ctx.fillStyle = color;
      ctx.fillRect(left, y - 7, Math.max(2, barWidth), 14);
      ctx.fillStyle = getComputedStyle(root).getPropertyValue("--text");
      ctx.textAlign = "left";
      ctx.fillText(item.value, left + barWidth + 6, y);
      ctx.textAlign = "right";
    });
  }

  function drawPieChart(canvas, items) {
    const { ctx, width, height } = setupCanvas(canvas);
    if (!items || !items.length) {
      drawNoData(ctx, width, height);
      return;
    }
    const colors = ["#24736f", "#5c7cfa", "#d8912c", "#b84d63", "#6f7d2c", "#7b5ea7", "#2f6f9f"];
    const total = items.reduce((sum, item) => sum + item.value, 0);
    const radius = Math.min(width, height) * 0.28;
    const centerX = width * 0.34;
    const centerY = height * 0.5;
    let start = -Math.PI / 2;

    items.slice(0, 7).forEach((item, index) => {
      const angle = (item.value / total) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(centerX, centerY);
      ctx.arc(centerX, centerY, radius, start, start + angle);
      ctx.closePath();
      ctx.fillStyle = colors[index % colors.length];
      ctx.fill();
      start += angle;
    });

    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    items.slice(0, 7).forEach((item, index) => {
      const y = 28 + index * 26;
      ctx.fillStyle = colors[index % colors.length];
      ctx.fillRect(width * 0.62, y - 7, 14, 14);
      ctx.fillStyle = getComputedStyle(root).getPropertyValue("--text");
      ctx.fillText(`${truncateLabel(item.label, 14)} (${item.value})`, width * 0.62 + 22, y);
    });
  }

  function drawHistogram(canvas, values, color) {
    const { ctx, width, height } = setupCanvas(canvas);
    if (!values || !values.length) {
      drawNoData(ctx, width, height);
      return;
    }
    const min = Math.min(...values);
    const max = Math.max(...values);
    const bins = 10;
    const counts = Array.from({ length: bins }, () => 0);
    values.forEach((value) => {
      const bucket = max === min ? 0 : Math.min(bins - 1, Math.floor(((value - min) / (max - min)) * bins));
      counts[bucket] += 1;
    });
    const maxCount = Math.max(...counts, 1);
    const left = 34;
    const bottom = height - 28;
    const chartWidth = width - left - 18;
    const chartHeight = height - 46;
    const barWidth = chartWidth / bins - 5;

    ctx.strokeStyle = getComputedStyle(root).getPropertyValue("--border");
    ctx.beginPath();
    ctx.moveTo(left, 16);
    ctx.lineTo(left, bottom);
    ctx.lineTo(width - 12, bottom);
    ctx.stroke();

    counts.forEach((count, index) => {
      const barHeight = (count / maxCount) * chartHeight;
      const x = left + index * (chartWidth / bins) + 3;
      const y = bottom - barHeight;
      ctx.fillStyle = color;
      ctx.fillRect(x, y, barWidth, barHeight);
    });

    ctx.fillStyle = getComputedStyle(root).getPropertyValue("--muted");
    ctx.textAlign = "center";
    ctx.fillText(min.toFixed(1), left, height - 8);
    ctx.fillText(max.toFixed(1), width - 18, height - 8);
  }

  function truncateLabel(label, maxLength) {
    const value = String(label || "");
    return value.length > maxLength ? `${value.slice(0, maxLength - 1)}...` : value;
  }

  function renderCharts() {
    const dataScript = document.getElementById("analytics-data");
    if (!dataScript) return;
    const data = JSON.parse(dataScript.textContent || "{}");
    document.querySelectorAll("canvas[data-chart]").forEach((canvas) => {
      const chart = canvas.dataset.chart;
      if (chart === "genres") drawBarChart(canvas, data.genres, "#24736f");
      if (chart === "genrePie") drawPieChart(canvas, data.genres);
      if (chart === "actors") drawBarChart(canvas, data.actors, "#5c7cfa");
      if (chart === "directors") drawBarChart(canvas, data.directors, "#d8912c");
      if (chart === "ratings") drawHistogram(canvas, data.ratings, "#b84d63");
      if (chart === "popularity") drawHistogram(canvas, data.popularity, "#6f7d2c");
    });
  }

  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(renderCharts, 160);
  });
  renderCharts();
})();
