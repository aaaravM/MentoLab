const ACCENT_PRESETS = {
  mint: ["#7b5bff", "#4adede", "#a6ffbf"],
  sunset: ["#ff7e5f", "#feb47b", "#ffd86f"],
  ocean: ["#33ccff", "#0072ff", "#5efce8"],
};

function applyAccentPalette(name) {
  const [start, mid, end] = ACCENT_PRESETS[name] || ACCENT_PRESETS.mint;
  document.documentElement.style.setProperty("--accent-start", start);
  document.documentElement.style.setProperty("--accent-end", mid);
  document.documentElement.style.setProperty("--accent-third", end);
  document.documentElement.style.setProperty(
    "--accent",
    `linear-gradient(135deg, ${start}, ${mid}, ${end})`
  );
}

function applyStoredPreferences() {
  const theme = localStorage.getItem("mentolab-theme") || "dark";
  const accent = localStorage.getItem("mentolab-accent") || "mint";
  const font = parseFloat(localStorage.getItem("mentolab-font") || "1");
  const motion = localStorage.getItem("mentolab-motion") || "default";
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.setProperty("--font-scale", `${font}rem`);
  applyAccentPalette(accent);
  document.documentElement.dataset.motion = motion === "reduced" ? "reduced" : "default";
}

applyStoredPreferences();
window.applyStoredPreferences = applyStoredPreferences;
document.addEventListener("DOMContentLoaded", () => {
  initApp();
});

async function initApp() {
  highlightNav();
  if (await handleCurriculumRedirect()) return;
  loadHealth();
  hydrateTrackGrid();
  hydrateProfile();
  hydrateInsights();
  hydrateFeed();
  hydrateCommunityReport();
  initAnimations();
}

function highlightNav() {
  document.querySelectorAll("nav .links a").forEach((link) => {
    if (link.href === window.location.href) link.classList.add("active");
  });
}

async function loadHealth() {
  const badge = document.querySelector("[data-health]");
  if (!badge) return;
  try {
    const info = await ApiClient.health();
    badge.textContent = `Tracks ${info.tracks} · Nodes ${info.skill_nodes} · Events ${info.events}`;
  } catch (err) {
    badge.textContent = `Offline · ${err.message}`;
  }
}

async function hydrateTrackGrid() {
  const grid = document.querySelector("[data-track-grid]");
  if (!grid) return;
  try {
    const tracks = await ApiClient.tracks();
    grid.innerHTML = tracks
      .map(
        (track) => `
      <div class="track-card" data-animate>
        <p class="badge">${track.focus}</p>
        <h3>${track.title}</h3>
        <p>${track.description}</p>
        <footer>
          <span>${track.difficulty}</span>
          <a href="track.html?track=${track.id}">Explore →</a>
        </footer>
      </div>`
      )
      .join("");
    initAnimations();
  } catch (err) {
    grid.innerHTML = `<p>${err.message}</p>`;
  }
}

async function hydrateProfile() {
  const panel = document.querySelector("[data-profile]");
  if (!panel) return;
  try {
    const profile = await ApiClient.profile();
    panel.innerHTML = profile.tracks.length
      ? profile.tracks
          .map(
            (track) => `
      <div data-animate>
        <p class="badge">${track.track_id}</p>
        <p>Lessons: ${track.lessons_completed}</p>
        <p>Questions: ${track.questions_answered}</p>
      </div>`
          )
          .join("")
      : "<p>Select a track on the curriculum page to begin.</p>";
    initAnimations();
  } catch (err) {
    panel.innerHTML = `<p>${err.message}</p>`;
  }
}

async function hydrateInsights() {
  const container = document.querySelector("[data-insights]");
  if (!container) return;
  try {
    const data = await ApiClient.insights();
    container.innerHTML = `
      <p>Total events: ${data.total_events}</p>
      <p>Popular topics: ${data.popular_topics.join(", ") || "Waiting for learners"}</p>
      <p>${data.notes}</p>
    `;
    initAnimations();
  } catch (err) {
    container.innerHTML = `<p>${err.message}</p>`;
  }
}

async function hydrateFeed() {
  const feed = document.querySelector("[data-feed]");
  if (!feed) return;
  try {
    const { events } = await ApiClient.communityFeed();
    feed.innerHTML = events.length
      ? events
          .map(
            (evt) => `
      <div class="feed-item" data-animate>
        <span>⚡</span>
        <div>
          <strong>${evt.track_id}</strong>
          <p>${evt.message}</p>
          <small>${evt.timestamp}</small>
        </div>
      </div>`
          )
          .join("")
      : "<p>No activity yet—be the first!</p>";
    initAnimations();
  } catch (err) {
    feed.innerHTML = `<p>${err.message}</p>`;
  }
}

async function hydrateCommunityReport() {
  const panel = document.querySelector("[data-community-report]");
  if (!panel) return;
  try {
    const report = await ApiClient.communityReport();
    if (!report.total_events) {
      panel.innerHTML = "<p>No global shifts recorded today yet.</p>";
      return;
    }
    const stories = Object.entries(report.stories || {})
      .map(
        ([track, messages]) =>
          `<p><strong>${track}:</strong> ${messages.join(" · ")}</p>`
      )
      .join("");
    const topList = (report.top_tracks || [])
      .map(([track, count]) => `<li>${track}: ${count} events</li>`)
      .join("");
    panel.innerHTML = `
      <p class="badge">${report.date}</p>
      <p>Total events in last 24h: ${report.total_events}</p>
      <ul>${topList}</ul>
      ${stories || "<p>Waiting for more learner stories.</p>"}
    `;
  } catch (err) {
    panel.innerHTML = `<p>${err.message}</p>`;
  }
}

function initAnimations() {
  const elements = Array.from(document.querySelectorAll("[data-animate]")).filter(
    (el) => !el.classList.contains("visible")
  );
  if (!elements.length) return;
  if (!("IntersectionObserver" in window)) {
    elements.forEach((el) => el.classList.add("visible"));
    return;
  }

  const observer = new IntersectionObserver(
    (entries, obs) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          obs.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.2 }
  );

  elements.forEach((el) => observer.observe(el));
}

async function handleCurriculumRedirect() {
  const path = window.location.pathname.toLowerCase();
  if (!path.endsWith("curriculum.html")) return false;
  try {
    const profile = await ApiClient.profile();
    const active = profile.tracks.find(
      (track) => track.total_lessons && track.lessons_completed < track.total_lessons
    );
    if (active) {
      window.location.href = `track.html?track=${active.track_id}`;
      return true;
    }
  } catch (err) {
    console.warn("Redirect check failed:", err);
  }
  return false;
}
