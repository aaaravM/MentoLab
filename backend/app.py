from __future__ import annotations

from datetime import datetime
from typing import Dict

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np

load_dotenv(".env")

from models.curriculum_drl import NextTrackPredictor, TrackLibrary
from models.learner_rnn import LearnerFingerprintModel
from models.skill_graph import SkillGraph
from services.rag_generator import LLMUnavailableError, PersonalizedTrackGenerator
from utils.assessment import AssessmentAnalyzer
from utils.learner_tracking import LearnerTracker

app = Flask(__name__)

# Enhanced CORS configuration for production
CORS(app, resources={r"/api/*": {
    "origins": ["https://mentolab.netlify.app", "http://localhost:3000", "http://localhost:5173"],
    "methods": ["GET", "POST", "OPTIONS"],
    "allow_headers": ["Content-Type"],
    "supports_credentials": False
}})

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', 'https://mentolab.netlify.app')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

library = TrackLibrary()
predictor = NextTrackPredictor(library, weights_path="ml/next_track_weights.json")
tracker = LearnerTracker(action_dim=16)
fingerprint_model = LearnerFingerprintModel(
    input_size=16,
    sequence_length=40,
    output_size=16,
    weights_path="ml/learner_rnn_weights.pt",
)
assessment = AssessmentAnalyzer()
skill_graph = SkillGraph()
personalized_generator = PersonalizedTrackGenerator()


def _user_id(data: dict) -> str:
    return data.get("user_id") or request.args.get("user_id") or "guest"


def _fingerprint(user_id: str) -> np.ndarray:
    actions = tracker.actions(user_id)
    if not actions:
        return np.zeros(16, dtype=np.float32)
    return fingerprint_model.fingerprint(actions)


def _track_is_mastered(user_id: str, track_id: str) -> bool:
    track = library.get(track_id)
    if not track:
        return False
    status = tracker.skip_status(user_id, track_id)
    if status.get("skipped"):
        return True
    lesson_states = tracker.lesson_progress(user_id, track_id)
    for lesson in track.lessons:
        state = lesson_states.get(lesson.id)
        if not state or not state.get("completed"):
            return False
    return True


def _generate_personalized_track_payload(user_id: str, track_id: str, track) -> Dict | None:
    report = tracker.track_report(user_id, track_id)
    track_dict = {
        "id": track.id,
        "title": track.title,
        "description": track.description,
        "focus": track.focus,
        "difficulty": track.difficulty,
        "lessons": library.lesson_bundle(track_id),
        "questions": library.question_bundle(track_id),
    }
    try:
        result = personalized_generator.generate_and_store(user_id, track_dict, report)
    except LLMUnavailableError as exc:
        print(f"[personalized] LLM unavailable: {exc}")
        return None
    if not result:
        print(f"[personalized] Generator returned no result for {user_id}/{track_id}")
        return None
    return {
        "track_id": result.personalized_id,
        "user_id": user_id,
        "source_track_id": track_id,
        "generated_at": result.generated_at,
        "track": {
            "title": result.title,
            "description": result.description,
            "lessons": result.lessons,
            "questions": result.questions,
        },
    }


def _maybe_generate_personalized_track(user_id: str, track_id: str) -> None:
    if not personalized_generator.is_ready():
        print("[personalized] Generator not ready (missing token or embeddings).")
        return
    track = library.get(track_id)
    if not track:
        return
    payload = _generate_personalized_track_payload(user_id, track_id, track)
    if not payload:
        print(f"Personalized track generation skipped for {user_id}/{track_id}")


def _serialize_question(question):
    if not question:
        return None
    return {
        "id": question.id,
        "type": question.type,
        "prompt": question.prompt,
        "options": question.options,
        "skill_tag": question.skill_tag,
    }


def _enrich_body(lesson, min_words: int = 500) -> str:
    body = (lesson.body or "").strip()
    summary = lesson.summary or lesson.title
    if len(body.split()) >= min_words:
        return body
    filler = (
        f"This extended section revisits {lesson.title} in the context of MentoLab. "
        f"It elaborates on {summary} with concrete narratives, thought experiments, "
        f"and walkthroughs that tie the concept back to adaptive curriculum design. "
        f"Consider how different learners would apply this lesson in labs, "
        f"what signals the DRL planner observes, and how fingerprints evolve when "
        f"experimenters internalize the idea. "
    )
    while len(body.split()) < min_words:
        body += "\n\n" + filler
    return body


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "tracks": len(library.all()),
            "skill_nodes": skill_graph.node_count(),
            "events": skill_graph.event_count(),
        }
    )


@app.route("/api/tracks", methods=["GET"])
def tracks():
    return jsonify(library.to_metadata())


@app.route("/api/track-content", methods=["GET"])
def track_content():
    track_id = request.args.get("track_id")
    user_id = request.args.get("user_id", "guest")
    track = library.get(track_id)
    if not track:
        return jsonify({"error": "Track not found"}), 404
    question_map = library.lesson_question_map(track_id)
    lesson_states = tracker.lesson_progress(user_id, track_id)
    active_lesson = tracker.active_lesson(user_id, track_id)
    skip_test = library.skip_challenge(track_id)
    skip_status = tracker.skip_status(user_id, track_id)
    skip_complete = skip_status.get("skipped")
    lessons_payload = []
    for lesson in track.lessons:
        progress = lesson_states.get(lesson.id, {})
        completed_flag = progress.get("completed", False) or bool(skip_complete)
        completed_questions = (
            len(question_map.get(lesson.id, [])) if skip_complete else len(progress.get("responses", {}))
        )
        lessons_payload.append(
            {
                "id": lesson.id,
                "title": lesson.title,
                "summary": lesson.summary,
                "order": lesson.order,
                "question_count": len(question_map.get(lesson.id, [])),
                "completed_questions": completed_questions,
                "completed": completed_flag,
            }
        )
    if not active_lesson:
        for lesson in lessons_payload:
            if not lesson["completed"]:
                active_lesson = lesson["id"]
                break
    if not active_lesson and lessons_payload:
        active_lesson = lessons_payload[0]["id"]
    return jsonify(
        {
            "track": {
                "id": track.id,
                "title": track.title,
                "description": track.description,
                "difficulty": track.difficulty,
                "focus": track.focus,
                "hero": track.hero,
            },
            "lessons": lessons_payload,
            "active_lesson": active_lesson,
             "skip_test": skip_test,
             "skip_status": skip_status,
        }
    )


@app.route("/api/lesson-detail", methods=["GET"])
def lesson_detail():
    user_id = request.args.get("user_id", "guest")
    track_id = request.args.get("track_id")
    lesson_id = request.args.get("lesson_id")
    lesson = library.get_lesson(track_id, lesson_id)
    if not lesson:
        return jsonify({"error": "Lesson not found"}), 404
    question_map = library.lesson_question_map(track_id)
    questions = question_map.get(lesson_id, [])
    lesson_state = tracker.lesson_state(user_id, track_id, lesson_id)
    question_index = lesson_state.get("question_index", 0)
    progress = {
        "question_index": question_index,
        "question_total": len(questions),
        "completed": lesson_state.get("completed", False),
    }
    next_question = None
    if not progress["completed"] and question_index < len(questions):
        next_question = _serialize_question(questions[question_index])
    lesson_payload = {
        "id": lesson.id,
        "title": lesson.title,
        "summary": lesson.summary,
        "body": _enrich_body(lesson),
        "example": lesson.example,
        "lab_mode": lesson.lab_mode,
        "order": lesson.order,
    }
    return jsonify({"lesson": lesson_payload, "question": next_question, "progress": progress})


@app.route("/api/lesson-question", methods=["POST"])
def lesson_question():
    data = request.get_json(force=True)
    user_id = _user_id(data)
    track_id = data["track_id"]
    lesson_id = data["lesson_id"]
    question_id = data["question_id"]
    response = data.get("response", "")
    question = library.find_question(track_id, question_id)
    if not question:
        return jsonify({"error": "Question not found"}), 404
    result = assessment.evaluate(question, response)
    tracker.log_action(
        user_id,
        [
            result.features.get("code_accuracy", 0.0),
            result.features.get("math_reasoning", 0.0),
            result.features.get("retrieval_reasoning", 0.0),
            result.features.get("planning", 0.0),
            result.features.get("theory_depth", 0.0),
            result.score,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    )
    lesson_state = tracker.lesson_state(user_id, track_id, lesson_id)
    question_map = library.lesson_question_map(track_id)
    total_questions = len(question_map.get(lesson_id, []))
    progress = {
        "question_index": lesson_state.get("question_index", 0),
        "question_total": total_questions,
        "completed": lesson_state.get("completed", False),
    }
    response_payload = {
        "score": result.score,
        "correct": result.is_correct,
        "feedback": result.feedback,
        "diagnostics": result.diagnostics,
        "progress": progress,
    }
    if not result.is_correct:
        response_payload["next_question"] = _serialize_question(question)
        return jsonify(response_payload)

    tracker.record_question(user_id, track_id, question_id, result.score, result.features)
    previous_state = tracker.lesson_state(user_id, track_id, lesson_id)
    was_completed = previous_state.get("completed", False)
    lesson_state = tracker.record_lesson_question(
        user_id, track_id, lesson_id, question_id, result.score, total_questions
    )
    if not was_completed and lesson_state.get("completed"):
        tracker.complete_lesson(user_id, track_id, lesson_id)
        lesson_scores = list(lesson_state["responses"].values())
        avg_score = float(np.mean(lesson_scores)) if lesson_scores else result.score
        skill_graph.log_event(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "user_id": user_id,
                "concept": lesson_id,
                "track_id": track_id,
                "score": avg_score,
                "minutes": data.get("minutes", 4),
                "message": f"Lesson mastered: {lesson_id}",
            }
        )
    progress = {
        "question_index": lesson_state.get("question_index", 0),
        "question_total": total_questions,
        "completed": lesson_state.get("completed", False),
    }
    next_question = None
    if not progress["completed"]:
        next_question = _serialize_question(
            library.question_for_lesson(track_id, lesson_id, progress["question_index"])
        )
    skill_graph.log_event(
        {
            "timestamp": datetime.utcnow().isoformat(),
            "user_id": user_id,
            "concept": question_id,
            "track_id": track_id,
            "score": result.score,
            "minutes": data.get("minutes", 3),
            "message": "Lesson question answered",
        }
    )
    response_payload.update(
        {
            "next_question": next_question,
            "progress": progress,
        }
    )
    response = jsonify(response_payload)
    if progress["completed"] and _track_is_mastered(user_id, track_id):
        _maybe_generate_personalized_track(user_id, track_id)
    return response


@app.route("/api/track-skip-test", methods=["POST"])
def track_skip_test():
    data = request.get_json(force=True)
    user_id = _user_id(data)
    track_id = data.get("track_id")
    response = (data.get("response") or "").strip()
    if not track_id:
        return jsonify({"error": "track_id required"}), 400
    track = library.get(track_id)
    if not track:
        return jsonify({"error": "Track not found"}), 404
    challenge = library.skip_challenge(track_id)
    if not challenge:
        return jsonify({"error": "Skip test unavailable"}), 404
    status = tracker.skip_status(user_id, track_id)
    if status.get("skipped"):
        return jsonify({"message": "Track already skipped", "status": status})
    if status.get("locked"):
        return jsonify({"error": "Skip attempts exhausted", "status": status}), 403
    is_correct = library.check_skip_answer(track_id, response)
    if is_correct:
        lessons = [lesson.id for lesson in track.lessons]
        status = tracker.record_skip_success(user_id, track_id, lessons)
        skill_graph.log_event(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "user_id": user_id,
                "concept": track_id,
                "track_id": track_id,
                "score": 1.0,
                "minutes": 1,
                "message": f"Track skipped after mastery test: {track_id}",
            }
        )
        payload = jsonify({"skipped": True, "message": "Track unlocked and marked complete.", "status": status})
        _maybe_generate_personalized_track(user_id, track_id)
        return payload
    status = tracker.record_skip_attempt(user_id, track_id)
    remaining = status.get("remaining_attempts", 0)
    message = (
        "Incorrect answer. No more attempts remain."
        if remaining == 0
        else f"Incorrect answer. {remaining} attempt(s) left."
    )
    return jsonify({"skipped": False, "message": message, "status": status})


@app.route("/api/personalized-track", methods=["GET"])
def personalized_track_get():
    user_id = request.args.get("user_id", "guest")
    track = personalized_generator.latest_track(user_id)
    if not track:
        return jsonify({"error": "No personalized track available yet."}), 404
    return jsonify(track)


@app.route("/api/personalized-tracks", methods=["GET"])
def personalized_tracks_get():
    user_id = request.args.get("user_id", "guest")
    history = personalized_generator.track_history(user_id)
    return jsonify(history)


@app.route("/api/personalized-track", methods=["POST"])
def personalized_track_post():
    data = request.get_json(force=True)
    user_id = _user_id(data)
    track_id = data.get("track_id")
    if not track_id:
        return jsonify({"error": "track_id required"}), 400
    if not personalized_generator.is_ready():
        return jsonify({"error": "Personalized generator unavailable. Configure HF_API_TOKEN and restart the backend."}), 503
    if not _track_is_mastered(user_id, track_id):
        return jsonify({"error": "Complete or skip the track before requesting personalization."}), 400
    track = library.get(track_id)
    if not track:
        return jsonify({"error": "Track not found"}), 404
    payload = _generate_personalized_track_payload(user_id, track_id, track)
    if not payload:
        return jsonify({"error": "Unable to generate track at this time."}), 503
    return jsonify(payload)


@app.route("/api/next-track", methods=["GET"])
def next_track():
    user_id = request.args.get("user_id", "guest")
    current_track = request.args.get("current_track")
    if not current_track:
        return jsonify({"error": "current_track required"}), 400
    metrics = tracker.metrics(user_id, current_track)
    suggestion = predictor.suggest(current_track, metrics)
    suggestion["fingerprint"] = _fingerprint(user_id).tolist()
    return jsonify(suggestion)


@app.route("/api/profile", methods=["GET"])
def profile():
    user_id = request.args.get("user_id", "guest")
    snapshot = tracker.snapshot(user_id)
    for entry in snapshot:
        track = library.get(entry["track_id"])
        entry["total_lessons"] = len(track.lessons) if track else 0
    return jsonify(
        {
            "user_id": user_id,
            "tracks": snapshot,
            "fingerprint": _fingerprint(user_id).tolist(),
        }
    )


@app.route("/api/global-insights", methods=["GET"])
def global_insights():
    return jsonify(skill_graph.insights())


@app.route("/api/community-feed", methods=["GET"])
def community_feed():
    return jsonify({"events": skill_graph.recent_events()})


@app.route("/api/community-report", methods=["GET"])
def community_report():
    return jsonify(skill_graph.daily_report())


if __name__ == "__main__":
    app.run(debug=True, port=5000)
