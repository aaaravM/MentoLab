document.addEventListener("DOMContentLoaded", () => {
  const themeSelect = document.querySelector("[data-theme-toggle]");
  const accentSelect = document.querySelector("[data-accent-toggle]");
  const fontSlider = document.querySelector("[data-font-slider]");
  const motionSelect = document.querySelector("[data-motion-toggle]");
  const resetButton = document.querySelector("[data-reset-preferences]");

  const prefs = {
    theme: localStorage.getItem("mentolab-theme") || "dark",
    accent: localStorage.getItem("mentolab-accent") || "mint",
    font: parseFloat(localStorage.getItem("mentolab-font") || "1"),
    motion: localStorage.getItem("mentolab-motion") || "default",
  };

  if (themeSelect) {
    themeSelect.value = prefs.theme;
    themeSelect.addEventListener("change", () => {
      localStorage.setItem("mentolab-theme", themeSelect.value);
      window.applyStoredPreferences?.();
    });
  }

  if (accentSelect) {
    accentSelect.value = prefs.accent;
    accentSelect.addEventListener("change", () => {
      localStorage.setItem("mentolab-accent", accentSelect.value);
      window.applyStoredPreferences?.();
    });
  }

  if (fontSlider) {
    fontSlider.value = prefs.font;
    fontSlider.addEventListener("input", () => {
      localStorage.setItem("mentolab-font", fontSlider.value);
      window.applyStoredPreferences?.();
    });
  }

  if (motionSelect) {
    motionSelect.value = prefs.motion;
    motionSelect.addEventListener("change", () => {
      localStorage.setItem("mentolab-motion", motionSelect.value);
      window.applyStoredPreferences?.();
    });
  }

  resetButton?.addEventListener("click", () => {
    localStorage.removeItem("mentolab-theme");
    localStorage.removeItem("mentolab-accent");
    localStorage.removeItem("mentolab-font");
    localStorage.removeItem("mentolab-motion");
    if (themeSelect) themeSelect.value = "dark";
    if (accentSelect) accentSelect.value = "mint";
    if (fontSlider) fontSlider.value = 1;
    if (motionSelect) motionSelect.value = "default";
    window.applyStoredPreferences?.();
  });
});
