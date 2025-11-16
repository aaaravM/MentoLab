document.addEventListener("DOMContentLoaded", () => {
  const params = new URLSearchParams(window.location.search);
  const trackId = params.get("track");
  if (!trackId) return;

  const lessonListEl = document.querySelector("[data-lesson-list]");
  const lessonContentEl = document.querySelector("[data-lesson-content]");
  const questionPanelEl = document.querySelector("[data-question-panel]");
  const trackHeroEl = document.querySelector("[data-track-hero]");
  const trackHeroContentEl = document.querySelector("[data-track-hero-content]");
  const statusEl = document.querySelector("[data-track-status]");
  const trackPickerEl = document.querySelector("[data-track-picker]");
  const trackSwitcherEl = document.querySelector("[data-track-switcher]");
  const skipPanelEl = document.querySelector("[data-track-skip]");

  let lessons = [];
  let unlockedLessons = new Set();
  let activeLessonId = null;
  let lessonMode = "theory";
  let currentLessonDetail = null;
  let currentProgress = null;
  let currentQuestionData = null;
  let skipStatus = null;
  let skipTest = null;
  let skipFeedback = "";

  lessonListEl?.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-lesson]");
    if (!button || button.disabled) return;
    event.preventDefault();
    loadLesson(button.dataset.lesson);
  });

  async function init() {
    initTrackPicker();
    const targetLesson = await refreshTrackSummary(false);
    if (targetLesson) {
      loadLesson(targetLesson);
    } else if (lessons.length) {
      loadLesson(lessons[0].id);
    }
  }

  async function refreshTrackSummary(preserveLesson = true) {
    let defaultLesson = null;
    try {
      const data = await ApiClient.trackContent(trackId);
      renderTrackHero(data.track);
      lessons = data.lessons;
      skipTest = data.skip_test;
      skipStatus = data.skip_status;
      skipFeedback = "";
      renderSkipPanel();
      defaultLesson = data.active_lesson || lessons[0]?.id || null;
      const refreshedUnlocks = new Set(
        lessons.filter((lesson) => lesson.completed).map((lesson) => lesson.id)
      );
      if (defaultLesson) refreshedUnlocks.add(defaultLesson);
      if (activeLessonId) refreshedUnlocks.add(activeLessonId);
      unlockedLessons = new Set([...unlockedLessons, ...Array.from(refreshedUnlocks)]);
      if (!preserveLesson || !activeLessonId) {
        activeLessonId = defaultLesson;
      }
      renderLessonList();
    } catch (err) {
      setStatus(err.message);
    }
    return activeLessonId;
  }

  function renderTrackHero(track) {
    if (!trackHeroContentEl) return;
    trackHeroContentEl.innerHTML = `
      <p class="badge">${track.focus}</p>
      <h1>${track.title}</h1>
      <p>${track.hero}</p>
      <div class="badge">Difficulty: ${track.difficulty}</div>
    `;
  }

  function renderLessonList() {
    if (!lessonListEl) return;
    if (!lessons.length) {
      lessonListEl.innerHTML = "<p>No lessons available.</p>";
      return;
    }
    const skipComplete = skipStatus?.skipped;
    lessonListEl.innerHTML = lessons
      .map((lesson) => {
        const progress = `${lesson.completed_questions}/${lesson.question_count || 0}`;
        const isActive = lesson.id === activeLessonId;
        const canOpen = skipComplete || lesson.completed || unlockedLessons.has(lesson.id);
        const status = skipComplete
          ? "Skipped"
          : lesson.completed
          ? "Completed"
          : canOpen
          ? "Open"
          : "Locked";
        const activeClass = isActive ? "active" : "";
        const disabledAttr = canOpen ? "" : "disabled";
        return `
          <button type="button" class="${activeClass}" data-lesson="${lesson.id}" ${disabledAttr}>
            <strong>${lesson.title}</strong>
            <small>${progress} questions · ${status}</small>
          </button>
        `;
      })
      .join("");
  }

  async function loadLesson(lessonId) {
    if (!lessonId || !lessonContentEl || !questionPanelEl) return;
    unlockedLessons.add(lessonId);
    activeLessonId = lessonId;
    renderLessonList();
    lessonContentEl.innerHTML = "<p>Loading lesson...</p>";
    questionPanelEl.innerHTML = "<p>Loading questions...</p>";
    try {
      const detail = await ApiClient.lessonDetail(trackId, lessonId);
      currentLessonDetail = detail.lesson;
      currentProgress = detail.progress;
      currentQuestionData = detail.question;
      lessonMode = "theory";
      renderLesson(detail.lesson, detail.progress);
      renderPracticePlaceholder(detail.lesson.id, detail.progress);
    } catch (err) {
      setStatus(err.message);
    }
  }

  function renderLesson(lesson, progress) {
    if (!lessonContentEl) return;
    const codeBlock = lesson.example ? renderCodeBlock(lesson.example) : "";
    const bodyHtml = lesson.body
      .split(/\n{2,}/)
      .map((paragraph) => `<p>${escapeHtml(paragraph)}</p>`)
      .join("");
    lessonContentEl.innerHTML = `
      <h2>${escapeHtml(lesson.title)}</h2>
      <p>${escapeHtml(lesson.summary)}</p>
      <div>${bodyHtml}</div>
      ${codeBlock}
      ${renderLessonActions(progress)}
    `;
    lessonContentEl.querySelector("[data-start-practice]")?.addEventListener("click", () => {
      lessonMode = "question";
      renderQuestion(activeLessonId, currentQuestionData, currentProgress);
    });
  }

  function renderCodeBlock(example = "") {
    const stripped = example
      .replace(/```(?:python)?/gi, "")
      .replace(/```/g, "")
      .trim();
    return `<pre class="code-block"><code>${escapeHtml(stripped)}</code></pre>`;
  }

  function renderLessonActions(progress) {
    if (!progress || !progress.question_total) {
      return `<p class="badge">This lesson focuses on theory only.</p>`;
    }
    const label = progress.completed
      ? "Review Lesson Questions"
      : progress.question_index > 0
      ? "Resume Practice"
      : "Start Practice";
    return `<div class="lesson-actions">
      <button type="button" class="btn" data-start-practice>${label}</button>
    </div>`;
  }

  function renderPracticePlaceholder(lessonId, progress) {
    if (!questionPanelEl) return;
    if (!progress || !progress.question_total) {
      questionPanelEl.innerHTML = `
        <div class="question-card" data-animate>
          <p class="badge">Theory Only</p>
          <p>This lesson does not include a practice challenge.</p>
        </div>
      `;
      return;
    }
    const readyLabel = progress.completed
      ? "Review Questions"
      : progress.question_index > 0
      ? "Resume Practice"
      : "Begin Practice";
    questionPanelEl.innerHTML = `
      <div class="question-card" data-animate>
        <p>Absorb the theory above, then tackle the adaptive practice challenge.</p>
        <button type="button" class="btn" data-start-practice>${readyLabel}</button>
      </div>
    `;
    questionPanelEl.querySelector("[data-start-practice]")?.addEventListener("click", () => {
      lessonMode = "question";
      renderQuestion(lessonId, currentQuestionData, progress);
    });
    initAnimations();
  }

  function renderQuestion(lessonId, question, progress) {
    if (!questionPanelEl) return;
    if (!progress || progress.question_total === 0) {
      renderPracticePlaceholder(lessonId, progress);
      return;
    }
    currentProgress = progress;
    if (!question || progress.completed) {
      const nextLessonId = nextLesson(lessonId);
      questionPanelEl.innerHTML = `
        <p class="badge">Lesson Complete</p>
        <p>You've finished all ${progress.question_total} questions for this lesson.</p>
        ${
          nextLessonId
            ? `<button type="button" class="btn" data-next-lesson="${nextLessonId}">Go to next lesson</button>`
            : "<p>Explore other tracks or revisit earlier lessons.</p>"
        }
      `;
      const nextBtn = questionPanelEl.querySelector("[data-next-lesson]");
      if (nextBtn) {
        nextBtn.addEventListener("click", () => loadLesson(nextBtn.dataset.nextLesson));
      }
      return;
    }
    lessonMode = "question";
    currentQuestionData = question;

    const isTextQuestion = question.type !== "true_false";
    const answerLabel =
      question.type === "code"
        ? "Notebook Snippet"
        : question.type === "fill_blank"
        ? "Explain where this concept shows up"
        : "Open Response";
    const editorRows = question.type === "code" ? 14 : 8;
    const answerInput =
      question.type === "true_false"
        ? `
        <label><input type="radio" name="choice" value="True" required />True</label>
        <label><input type="radio" name="choice" value="False" required />False</label>`
        : `<label>${answerLabel}</label>
           <textarea name="answer" rows="${editorRows}" placeholder="Document your reasoning like you would in a notebook..." class="code-editor-input" required></textarea>`;

    questionPanelEl.innerHTML = `
      <div class="question-card" data-animate>
        <div style="display:flex; justify-content:space-between; align-items:center; gap:1rem;">
          <p class="badge">Practice Challenge</p>
          <button type="button" class="btn-outline" data-review-theory>Review Theory</button>
        </div>
        <p>${question.prompt}</p>
        <p class="badge subtle">Progress: ${progress.question_index + 1} / ${progress.question_total}</p>
        <form data-question-form data-question-id="${question.id}" data-question-type="${question.type}">
          ${answerInput}
          <button type="submit" class="btn">Check</button>
          <div data-feedback></div>
          <div class="question-actions" data-question-actions></div>
        </form>
      </div>
    `;

    questionPanelEl.querySelector("[data-review-theory]")?.addEventListener("click", () => {
      lessonMode = "theory";
      renderLesson(currentLessonDetail, currentProgress);
      renderPracticePlaceholder(lessonId, currentProgress);
      initAnimations();
    });

    const form = questionPanelEl.querySelector("[data-question-form]");
    form?.addEventListener("submit", (event) => {
      event.preventDefault();
      handleQuestionSubmit(event, lessonId, question);
    });
    initAnimations();
  }

  async function handleQuestionSubmit(event, lessonId, question) {
    event.preventDefault();
    const form = event.target;
    const type = form.dataset.questionType;
    let response = "";
    if (type === "true_false") {
      const choice = form.querySelector("input[name='choice']:checked");
      response = choice ? choice.value : "";
    } else {
      response = form.querySelector("[name='answer']").value;
    }
    const feedbackEl = form.querySelector("[data-feedback]");
    const actionsEl = form.querySelector("[data-question-actions]");
    const submitBtn = form.querySelector("button[type='submit']");
    submitBtn.disabled = true;
    submitBtn.textContent = "Checking...";
    try {
      const result = await ApiClient.lessonQuestion({
        track_id: trackId,
        lesson_id: lessonId,
        question_id: question.id,
        response,
      });
      renderFeedback(feedbackEl, result);
      currentProgress = result.progress;
      currentQuestionData = result.next_question || currentQuestionData;
      renderOutcome(actionsEl, result, lessonId);
      if (result.correct) {
        await refreshTrackSummary(true);
      }
    } catch (err) {
      feedbackEl.textContent = err.message;
      if (actionsEl) {
        actionsEl.innerHTML = "";
      }
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Check";
    }
  }

  async function initTrackPicker() {
    if (!trackPickerEl) return;
    try {
      const tracks = await ApiClient.tracks();
      trackPickerEl.innerHTML = tracks
        .map(
          (track) =>
            `<option value="${track.id}">${track.title} (${track.focus})</option>`
        )
        .join("");
      trackPickerEl.value = trackId;
      trackPickerEl.addEventListener("change", (event) => {
        const nextTrackId = event.target.value;
        if (nextTrackId && nextTrackId !== trackId) {
          window.location.href = `track.html?track=${nextTrackId}`;
        }
      });
    } catch (err) {
      if (trackSwitcherEl) {
        trackSwitcherEl.innerHTML = `<p class="badge">${err.message}</p>`;
      }
    }
  }

  function renderSkipPanel(message) {
    if (!skipPanelEl) return;
    if (typeof message === "string") {
      skipFeedback = message;
    }
    if (!skipTest) {
      skipPanelEl.innerHTML = "<p>No skip challenge is configured for this track.</p>";
      return;
    }
    const status = skipStatus || {
      attempts: 0,
      remaining_attempts: 3,
      locked: false,
      skipped: false,
    };
    if (status.skipped) {
      skipPanelEl.innerHTML = `
        <p class="badge">Skip Challenge Complete</p>
        <p>This track is marked complete. You can still open lessons if you want a refresher.</p>
      `;
      return;
    }
    if (status.locked) {
      skipPanelEl.innerHTML = `
        <p class="badge">Skip Challenge</p>
        <p>Skip attempts exhausted. Continue with the lessons to progress.</p>
      `;
      return;
    }
    const feedbackHtml = skipFeedback ? `<p>${escapeHtml(skipFeedback)}</p>` : "";
    const formatHtml = skipTest.format ? `<p class="badge subtle">Format: ${escapeHtml(skipTest.format)}</p>` : "";
    skipPanelEl.innerHTML = `
      <p class="badge">Skip Challenge</p>
      <p>${skipTest.prompt}</p>
      <p class="badge subtle">Attempts left: ${status.remaining_attempts}</p>
      ${formatHtml}
      ${feedbackHtml}
      <form data-skip-form>
        <input type="text" name="skip-answer" placeholder="Type your answer" required />
        <button type="submit" class="btn btn-outline" data-skip-submit>Submit answer</button>
      </form>
    `;
    skipPanelEl.querySelector("[data-skip-form]")?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const answer = event.currentTarget.querySelector("[name='skip-answer']").value;
      await submitSkipChallenge(answer);
    });
  }

  async function submitSkipChallenge(answer) {
    if (!answer) {
      renderSkipPanel("Please enter an answer before submitting.");
      return;
    }
    renderSkipPanel("Checking...");
    try {
      const result = await ApiClient.trackSkipTest(trackId, answer);
      skipStatus = result.status;
      renderSkipPanel(result.message);
      if (result.skipped) {
        await refreshTrackSummary(true);
      }
    } catch (err) {
      renderSkipPanel(err.message);
    }
  }

  function nextLesson(currentLessonId) {
    if (!lessons.length) return null;
    const index = lessons.findIndex((lesson) => lesson.id === currentLessonId);
    return index >= 0 && index < lessons.length - 1 ? lessons[index + 1].id : null;
  }

  function setStatus(message) {
    if (statusEl) statusEl.textContent = message;
  }

  function escapeHtml(str = "") {
    return str.replace(/[&<>"']/g, (char) => {
      const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
      return map[char] || char;
    });
  }

  function renderFeedback(node, result) {
    if (!node) return;
    let html = `<p>${Math.round(result.score * 100)}% · ${result.feedback}</p>`;
    if (result.diagnostics) {
      if (result.diagnostics.syntax_error) {
        html += `<pre class="code-block">Syntax: ${escapeHtml(result.diagnostics.syntax_error)}</pre>`;
      }
      if (result.diagnostics.missing_keywords) {
        html += `<p>Consider adding: ${escapeHtml(result.diagnostics.missing_keywords)}</p>`;
      }
    }
    node.innerHTML = html;
  }

  function renderOutcome(container, result, lessonId) {
    if (!container) return;
    if (!result.correct) {
      container.innerHTML = `<button type="button" class="btn btn-error" data-retry>Try Again</button>`;
      container.querySelector("[data-retry]")?.addEventListener("click", () => {
        const form = container.closest("form");
        form?.reset();
        container.innerHTML = "";
        const feedbackEl = form?.querySelector("[data-feedback]");
        if (feedbackEl) feedbackEl.innerHTML = "";
      });
      return;
    }

    if (result.next_question) {
      container.innerHTML = `<button type="button" class="btn btn-success" data-continue>Continue</button>`;
      container.querySelector("[data-continue]")?.addEventListener("click", () => {
        renderQuestion(lessonId, result.next_question, result.progress);
      });
    } else {
      const nextId = nextLesson(lessonId);
      if (nextId) {
        container.innerHTML = `<button type="button" class="btn btn-success" data-next-lesson="${nextId}">Next Lesson</button>`;
        container.querySelector("[data-next-lesson]")?.addEventListener("click", () => loadLesson(nextId));
      } else {
        container.innerHTML = `<p class="badge">Track complete! Explore other tracks anytime.</p>`;
      }
    }
  }

  init();
});
