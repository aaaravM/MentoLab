from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TrackState:
    completed_lessons: List[str] = field(default_factory=list)
    question_scores: Dict[str, float] = field(default_factory=dict)
    lesson_progress: Dict[str, Dict] = field(default_factory=dict)
    active_lesson: str | None = None
    feature_totals: Dict[str, float] = field(
        default_factory=lambda: {
            "code_accuracy": 0.0,
            "math_reasoning": 0.0,
            "retrieval_reasoning": 0.0,
            "planning": 0.0,
            "theory_depth": 0.0,
        }
    )
    feature_counts: Dict[str, int] = field(
        default_factory=lambda: {
            "code_accuracy": 0,
            "math_reasoning": 0,
            "retrieval_reasoning": 0,
            "planning": 0,
            "theory_depth": 0,
        }
    )
    skip_attempts: int = 0
    skip_locked: bool = False
    skipped: bool = False


class LearnerTracker:
    """Stores per-user track progress and fingerprints."""

    MAX_SKIP_ATTEMPTS = 3

    def __init__(self, action_dim: int = 16):
        self.action_dim = action_dim
        self.user_actions: Dict[str, List[List[float]]] = {}
        self.track_state: Dict[str, Dict[str, TrackState]] = {}

    def _state(self, user_id: str, track_id: str) -> TrackState:
        user_tracks = self.track_state.setdefault(user_id, {})
        return user_tracks.setdefault(track_id, TrackState())

    def log_action(self, user_id: str, vector: List[float]) -> None:
        history = self.user_actions.setdefault(user_id, [])
        history.append(vector)
        self.user_actions[user_id] = history[-400:]

    def actions(self, user_id: str) -> List[List[float]]:
        return self.user_actions.get(user_id, [])

    def complete_lesson(self, user_id: str, track_id: str, lesson_id: str) -> Dict:
        state = self._state(user_id, track_id)
        if lesson_id not in state.completed_lessons:
            state.completed_lessons.append(lesson_id)
        return {
            "completed": len(state.completed_lessons),
            "lessons": state.completed_lessons,
        }

    def lesson_progress(self, user_id: str, track_id: str) -> Dict[str, Dict]:
        return self._state(user_id, track_id).lesson_progress

    def active_lesson(self, user_id: str, track_id: str) -> str | None:
        return self._state(user_id, track_id).active_lesson

    def lesson_state(self, user_id: str, track_id: str, lesson_id: str) -> Dict:
        state = self._state(user_id, track_id)
        state.active_lesson = lesson_id
        return state.lesson_progress.setdefault(
            lesson_id,
            {"question_index": 0, "responses": {}, "completed": False},
        )

    def record_question(
        self,
        user_id: str,
        track_id: str,
        question_id: str,
        score: float,
        features: Dict[str, float],
    ) -> None:
        state = self._state(user_id, track_id)
        state.question_scores[question_id] = score
        for key, value in features.items():
            if key not in state.feature_totals:
                state.feature_totals[key] = 0.0
                state.feature_counts[key] = 0
            state.feature_totals[key] += value
            state.feature_counts[key] += 1

    def record_lesson_question(
        self,
        user_id: str,
        track_id: str,
        lesson_id: str,
        question_id: str,
        score: float,
        total_questions: int,
    ) -> Dict:
        lesson_state = self.lesson_state(user_id, track_id, lesson_id)
        lesson_state["responses"][question_id] = score
        lesson_state["question_index"] = len(lesson_state["responses"])
        lesson_state["completed"] = (
            total_questions > 0 and lesson_state["question_index"] >= total_questions
        )
        if lesson_state["completed"]:
            state = self._state(user_id, track_id)
            state.completed_lessons = list(
                dict.fromkeys(state.completed_lessons + [lesson_id])
            )
        return lesson_state

    def metrics(self, user_id: str, track_id: str) -> Dict[str, float]:
        state = self._state(user_id, track_id)
        metrics = {}
        for key, total in state.feature_totals.items():
            count = max(state.feature_counts.get(key, 0), 1)
            metrics[key] = total / count
        return metrics

    def snapshot(self, user_id: str) -> Dict:
        tracks = self.track_state.get(user_id, {})
        report = []
        for track_id, state in tracks.items():
            report.append(
                {
                    "track_id": track_id,
                    "active_lesson": state.active_lesson,
                    "lessons_completed": len(state.completed_lessons),
                    "questions_answered": len(state.question_scores),
                    "metrics": self.metrics(user_id, track_id),
                }
            )
        return report

    def track_report(self, user_id: str, track_id: str) -> Dict:
        state = self._state(user_id, track_id)
        return {
            "completed_lessons": list(state.completed_lessons),
            "question_scores": dict(state.question_scores),
            "lesson_progress": state.lesson_progress,
            "feature_totals": dict(state.feature_totals),
            "feature_counts": dict(state.feature_counts),
            "skip_attempts": state.skip_attempts,
            "skip_locked": state.skip_locked,
            "skipped": state.skipped,
        }

    def skip_status(self, user_id: str, track_id: str) -> Dict[str, int | bool]:
        state = self._state(user_id, track_id)
        remaining = max(self.MAX_SKIP_ATTEMPTS - state.skip_attempts, 0)
        return {
            "attempts": state.skip_attempts,
            "remaining_attempts": remaining,
            "locked": state.skip_locked,
            "skipped": state.skipped,
        }

    def record_skip_attempt(self, user_id: str, track_id: str) -> Dict[str, int | bool]:
        state = self._state(user_id, track_id)
        if state.skip_locked:
            return self.skip_status(user_id, track_id)
        state.skip_attempts += 1
        if state.skip_attempts >= self.MAX_SKIP_ATTEMPTS:
            state.skip_locked = True
        return self.skip_status(user_id, track_id)

    def record_skip_success(
        self,
        user_id: str,
        track_id: str,
        lesson_ids: List[str] | None = None,
    ) -> Dict[str, int | bool]:
        state = self._state(user_id, track_id)
        state.skipped = True
        state.skip_locked = True
        state.skip_attempts = self.MAX_SKIP_ATTEMPTS
        if lesson_ids:
            state.completed_lessons = list(dict.fromkeys(state.completed_lessons + lesson_ids))
            for lesson_id in lesson_ids:
                state.lesson_progress.setdefault(
                    lesson_id,
                    {"question_index": 0, "responses": {}, "completed": True},
                )
                state.lesson_progress[lesson_id]["completed"] = True
        return self.skip_status(user_id, track_id)
