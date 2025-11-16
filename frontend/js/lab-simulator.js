document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("textarea[data-code-editor]").forEach((area) => {
    area.addEventListener("keydown", (event) => {
      if (event.key === "Tab") {
        event.preventDefault();
        const start = area.selectionStart;
        const end = area.selectionEnd;
        area.value = `${area.value.substring(0, start)}  ${area.value.substring(end)}`;
        area.selectionStart = area.selectionEnd = start + 2;
      }
    });
  });
});
