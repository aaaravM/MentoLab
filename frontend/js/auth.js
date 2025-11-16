window.AuthState = (function () {
  const KEY = "ai-mentor-user";

  function getUserId() {
    return localStorage.getItem(KEY) || "guest";
  }

  function setUserId(id) {
    localStorage.setItem(KEY, id);
    document.dispatchEvent(new CustomEvent("auth:change", { detail: { userId: id } }));
  }

  function signOut() {
    localStorage.removeItem(KEY);
    document.dispatchEvent(new CustomEvent("auth:change", { detail: { userId: "guest" } }));
  }

  return { getUserId, setUserId, signOut };
})();

document.addEventListener("DOMContentLoaded", () => {
  const modal = document.querySelector("[data-auth-modal]");
  if (!modal) return;

  const openButtons = document.querySelectorAll("[data-auth-mode]");
  const closeBtn = document.querySelector("[data-auth-close]");
  const form = document.querySelector("[data-auth-form]");
  const signOut = document.querySelector("[data-signout]");

  openButtons.forEach((btn) =>
    btn.addEventListener("click", () => {
      modal.querySelector("h2").textContent = btn.dataset.label;
      modal.setAttribute("open", "");
    })
  );
  closeBtn?.addEventListener("click", () => modal.removeAttribute("open"));
  modal.addEventListener("click", (evt) => {
    if (evt.target === modal) modal.removeAttribute("open");
  });

  form?.addEventListener("submit", (evt) => {
    evt.preventDefault();
    const email = new FormData(form).get("email");
    if (email) {
      AuthState.setUserId(email.toLowerCase());
      modal.removeAttribute("open");
    }
  });

  signOut?.addEventListener("click", () => {
    AuthState.signOut();
    window.location.href = "index.html";
  });

  function updateUserPill(userId = AuthState.getUserId()) {
    document.querySelectorAll("[data-user-pill]").forEach((el) => {
      el.textContent = userId === "guest" ? "Guest" : userId;
    });
  }

  updateUserPill();
  document.addEventListener("auth:change", (event) => {
    updateUserPill(event.detail.userId);
  });
});
