document.addEventListener("DOMContentLoaded", async () => {
  const container = document.querySelector("[data-profile-summary]");
  if (!container) return;
  try {
    const profile = await ApiClient.profile();
    const trackList = profile.tracks
      .map(
        (track) => `
        <div class="card" data-animate>
          <p class="badge">${track.track_id}</p>
          <p>Lessons completed: ${track.lessons_completed} / ${track.total_lessons}</p>
          <p>Questions answered: ${track.questions_answered}</p>
          <p>Active lesson: ${track.active_lesson || "None"}</p>
        </div>`
      )
      .join("");
    container.innerHTML = `
      <h2>${profile.user_id === "guest" ? "Guest" : profile.user_id}</h2>
      <p>Total tracks: ${profile.tracks.length}</p>
      <div class="grid">${trackList || "<p>No tracks yet.</p>"}</div>
    `;
    initAnimations();
  } catch (err) {
    container.innerHTML = `<p>${err.message}</p>`;
  }
});
