document.addEventListener("DOMContentLoaded", async () => {
  const trackGridEl = document.querySelector("[data-track-grid]");
  const heroEl = document.querySelector("[data-hero]");
  const statusEl = document.querySelector("[data-track-status]");
  const lessonListEl = document.querySelector("[data-lesson-list]");
  const lessonContentEl = document.querySelector("[data-lesson-content]");
  const questionPanelEl = document.querySelector("[data-question-panel]");

  let history = [];
  let activeRecord = null;
  let lessons = [];
  let questions = [];
  let activeLessonId = null;
  let questionIndex = 0;

  async function init() {
    try {
      const rawHistory = await ApiClient.personalizedTracks();
      history = rawHistory.map(formatRecord);
      renderTrackGrid();
      if (history.length) {
        activateTrack(history[history.length - 1]);
      } else {
        showEmptyState();
      }
    } catch (err) {
      if (trackGridEl) {
        trackGridEl.innerHTML = `<p>${err.message}</p>`;
      }
      showEmptyState();
    }
  }

  function showEmptyState() {
    if (heroEl) {
      heroEl.innerHTML = "<p>No personalized tracks yet. Generate one from the dashboard.</p>";
    }
    if (statusEl) statusEl.textContent = "";
  }

  function renderTrackGrid() {
    if (!trackGridEl) return;
    if (!history.length) {
      trackGridEl.innerHTML = "<p>No personalized tracks available yet.</p>";
      return;
    }
    trackGridEl.innerHTML = history
      .map(
        (record) => `
        <div class="track-card" data-personalized-id="${record.track_id}">
          <p class="badge">${record.track.title}</p>
          <h3>${record.track.description.slice(0, 60)}...</h3>
          <p>Generated ${new Date(record.generated_at).toLocaleString()}</p>
          <button class="btn-outline" type="button" data-open-track="${record.track_id}">Open Track</button>
        </div>
      `
      )
      .join("");
    trackGridEl.querySelectorAll("[data-open-track]").forEach((button) => {
      button.addEventListener("click", () => {
        const trackId = button.dataset.openTrack;
        const record = history.find((item) => item.track_id === trackId);
        if (record) activateTrack(record);
      });
    });
  }

  function activateTrack(record) {
    const formatted = formatRecord(record);
    activeRecord = formatted;
    lessons = (record.track.lessons || []).map(ensureLessonStructure);
    questions = (record.track.questions || []).map(ensureQuestionStructure);
    questionIndex = 0;
    activeLessonId = lessons[0]?.id || null;
    renderHero(record);
    renderLessonList();
    renderActiveLesson();
    renderQuestionPanel();
  }

  function renderHero(record) {
    if (!heroEl) return;
    const track = record.track || {};
    heroEl.innerHTML = `
      <p class="badge">Personalized Track</p>
      <h1>${track.title}</h1>
      <p>${track.description}</p>
      <p class="badge subtle">Generated ${new Date(record.generated_at).toLocaleString()}</p>
      <div class="badge">Source Track: ${record.source_track_id}</div>
    `;
    if (statusEl) statusEl.textContent = "Select any lesson to dive into its full theory and lab instructions.";
  }

  function renderLessonList() {
    if (!lessonListEl) return;
    if (!lessons.length) {
      lessonListEl.innerHTML = "<p>No lessons available.</p>";
      return;
    }
    lessonListEl.innerHTML = lessons
      .map((lesson, idx) => {
        const isActive = lesson.id === activeLessonId || (!activeLessonId && idx === 0);
        if (!activeLessonId && idx === 0) {
          activeLessonId = lesson.id;
        }
        return `
          <button type="button" class="${isActive ? "active" : ""}" data-lesson="${lesson.id}">
            <strong>${lesson.title}</strong>
            <small>${lesson.challenge_focus || lesson.lab_mode || "Adaptive lab"}</small>
          </button>
        `;
      })
      .join("");
    lessonListEl.querySelectorAll("button[data-lesson]").forEach((button) => {
      button.addEventListener("click", () => {
        const lesson = lessons.find((item) => item.id === button.dataset.lesson);
        if (lesson) {
          activeLessonId = lesson.id;
          renderLessonList();
          renderActiveLesson();
        }
      });
    });
  }

  function renderActiveLesson() {
    if (!lessonContentEl) return;
    const lesson = lessons.find((item) => item.id === activeLessonId) || lessons[0];
    if (!lesson) {
      lessonContentEl.innerHTML = "<p>No lesson selected.</p>";
      return;
    }
    const bodyParagraphs = ensureLessonBody(lesson)
      .map((paragraph) => `<p>${paragraph}</p>`)
      .join("");
    lessonContentEl.innerHTML = `
      <h2>${lesson.title}</h2>
      <p>${lesson.summary}</p>
      ${
        lesson.challenge_focus
          ? `<p><strong>Challenge focus:</strong> ${lesson.challenge_focus}</p>`
          : ""
      }
      <p class="badge subtle">${lesson.lab_mode || "hybrid lab mode"}</p>
      ${bodyParagraphs}
    `;
  }

  function renderQuestionPanel() {
    if (!questionPanelEl) return;
    if (!questions.length) {
      questionPanelEl.innerHTML = `
        <p class="badge">Lesson Challenge</p>
        <p>No personalized questions were generated.</p>
      `;
      return;
    }
    if (questionIndex >= questions.length) {
      questionIndex = questions.length - 1;
    }
    const question = questions[questionIndex];
    const progress = `${questionIndex + 1} / ${questions.length}`;
    const formFields = buildQuestionFields(question, questionIndex);
    questionPanelEl.innerHTML = `
      <p class="badge">Lesson Challenge</p>
      <p>${question.prompt}</p>
      <p class="badge subtle">Progress: ${progress}</p>
      <form data-personalized-question>
        ${formFields}
        <div class="question-actions">
          <button type="submit" class="btn">Check</button>
          <div class="question-feedback" data-feedback></div>
        </div>
      </form>
      <div class="question-nav">
        <button class="btn-outline" type="button" data-prev ${questionIndex === 0 ? "disabled" : ""}>Previous</button>
        <button class="btn-outline" type="button" data-next ${questionIndex === questions.length - 1 ? "disabled" : ""}>Next</button>
      </div>
      <details>
        <summary>Reference solution</summary>
        <p>${question.answer_outline}</p>
      </details>
    `;
    questionPanelEl.querySelector("[data-personalized-question]")?.addEventListener("submit", (event) => {
      event.preventDefault();
      const feedback = questionPanelEl.querySelector("[data-feedback]");
      const userResponse = extractUserResponse(questionPanelEl, question);
      const result = evaluateQuestion(question, userResponse);
      showFeedback(feedback, result);
    });
    questionPanelEl.querySelector("[data-prev]")?.addEventListener("click", () => {
      if (questionIndex > 0) {
        questionIndex -= 1;
        renderQuestionPanel();
      }
    });
    questionPanelEl.querySelector("[data-next]")?.addEventListener("click", () => {
      if (questionIndex < questions.length - 1) {
        questionIndex += 1;
        renderQuestionPanel();
      }
    });
  }

  function buildQuestionFields(question, idx) {
    if (question.type === "true_false") {
      return `
        <label><input type="radio" name="choice-${idx}" value="true" required />True</label>
        <label><input type="radio" name="choice-${idx}" value="false" required />False</label>
      `;
    }
    if (question.type === "fill_blank") {
      return `
        <input type="text" name="answer" placeholder="Type your answer" required />
      `;
    }
    return `
      <textarea name="answer" rows="8" placeholder="Capture your reasoning or code sketch..." class="code-editor-input" required></textarea>
    `;
  }

  function extractUserResponse(panel, question) {
    if (question.type === "true_false") {
      const input = panel.querySelector("input[name^='choice']:checked");
      return input ? input.value : "";
    }
    if (question.type === "fill_blank") {
      return panel.querySelector("input[name='answer']")?.value || "";
    }
    return panel.querySelector("textarea[name='answer']")?.value || "";
  }

  function evaluateQuestion(question, response) {
    if (!response) {
      return { correct: false, message: "Provide an answer before checking." };
    }
    const normalized = response.trim().toLowerCase();
    const keywords = (question.answer_keywords || []).filter(Boolean);
    const keywordHits = keywords.filter((keyword) => normalized.includes(keyword)).length;
    const keywordGoal = keywords.length ? Math.max(2, Math.ceil(keywords.length * 0.75)) : 0;
    if (typeof question.answer === "boolean") {
      const value = normalized === "true";
      return {
        correct: value === question.answer,
        message: value === question.answer ? "Correct!" : "Review the lesson theory and try again.",
      };
    }
    if (Array.isArray(question.answer) && question.answer.length) {
      const match = question.answer.some((item) => normalized.includes(String(item).trim().toLowerCase()));
      return {
        correct: match,
        message: match ? "Great intuition!" : "Compare with the reference solution below.",
      };
    }
    if (typeof question.answer === "string" && question.answer.length) {
      const match = normalized === question.answer.trim().toLowerCase();
      if (match) {
        return { correct: true, message: "Correct!" };
      }
      const keywordPass = keywordGoal ? keywordHits >= keywordGoal : false;
      return {
        correct: keywordPass,
        message: keywordPass ? "Strong reasoning! Minor wording differences allowed." : "Compare with the reference solution below.",
      };
    }
    const match = keywordGoal ? keywordHits >= keywordGoal : false;
    return {
      correct: match,
      message: match ? "Strong reasoning!" : "Review the highlighted keywords and refine your answer.",
    };
  }

  function showFeedback(node, result) {
    if (!node) return;
    node.textContent = result.message;
    node.classList.toggle("correct", result.correct);
    node.classList.toggle("incorrect", !result.correct);
    setTimeout(() => {
      node.textContent = "";
      node.classList.remove("correct", "incorrect");
    }, 2500);
  }

  function ensureLessonStructure(raw) {
    return {
      id: raw.id || `lesson-${crypto.randomUUID()}`,
      title: raw.title || "Personalized Lesson",
      summary: raw.summary || "LLM summary not provided.",
      body: raw.body || "",
      lab_mode: raw.lab_mode || "hybrid",
      challenge_focus: raw.challenge_focus || "",
    };
  }

  function ensureLessonBody(lesson) {
    if (lesson.body && lesson.body.length) {
      return lesson.body.split(/\n+/).filter(Boolean);
    }
    return [
      lesson.summary,
      "Use the lab sandbox to explore this concept in depth and document your results.",
    ];
  }

  function ensureQuestionStructure(raw) {
    return {
      id: raw.id || `question-${crypto.randomUUID()}`,
      prompt: raw.prompt || "Document what you learned in this lesson.",
      type: raw.type || "code",
      answer: raw.answer,
      answer_outline: raw.answer_outline || "Reference solution unavailable.",
      answer_keywords: raw.answer_keywords || [],
    };
  }

  function formatRecord(entry) {
    const track = entry?.track || {};
    return {
      track_id: entry.track_id || `personalized-${crypto.randomUUID()}`,
      source_track_id: entry.source_track_id || "unknown",
      generated_at: entry.generated_at || new Date().toISOString(),
      track: {
        title: track.title || "Awaiting LLM output",
        description: track.description || "Personalized lessons will appear once the generator succeeds.",
        lessons: Array.isArray(track.lessons) ? track.lessons : [],
        questions: Array.isArray(track.questions) ? track.questions : [],
      },
    };
  }

  await init();
});
