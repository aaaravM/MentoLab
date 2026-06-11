const ApiClient = (function () {
  const BASE = "https://mentolab-production.up.railway.app/api";
  const headers = { "Content-Type": "application/json" };

  function uid() {
    return window.AuthState?.getUserId() ?? "guest";
  }

  async function get(path) {
    const url = path.includes("?") ? `${BASE}${path}&user_id=${uid()}` : `${BASE}${path}?user_id=${uid()}`;
    const res = await fetch(url, { headers });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.error || `HTTP ${res.status}`);
    return payload;
  }

  async function post(path, body = {}) {
    const res = await fetch(`${BASE}${path}`, {
      method: "POST",
      headers,
      body: JSON.stringify({ user_id: uid(), ...body }),
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.error || `HTTP ${res.status}`);
    return payload;
  }

  return {
    health: () => get("/health"),
    tracks: () => get("/tracks"),
    trackContent: (trackId) => get(`/track-content?track_id=${trackId}`),
    lessonDetail: (trackId, lessonId) => get(`/lesson-detail?track_id=${trackId}&lesson_id=${lessonId}`),
    lessonQuestion: (payload) => post("/lesson-question", payload),
    trackSkipTest: (trackId, response) => post("/track-skip-test", { track_id: trackId, response }),
    nextTrack: (trackId) => get(`/next-track?current_track=${trackId}`),
    profile: () => get("/profile"),
    insights: () => get("/global-insights"),
    communityFeed: () => get("/community-feed"),
    communityReport: () => get("/community-report"),
    personalizedTrack: () => get("/personalized-track"),
    personalizedTracks: () => get("/personalized-tracks"),
    generatePersonalizedTrack: (trackId) => post("/personalized-track", { track_id: trackId }),
  };
})();
