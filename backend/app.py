from __future__ import annotations

from datetime import datetime
from typing import Dict

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS
import os

load_dotenv(".env")

app = Flask(__name__)

# Allow all origins
CORS(app, resources={r"/*": {
    "origins": "*",
    "methods": ["GET", "POST", "OPTIONS", "PUT", "DELETE"],
    "allow_headers": ["Content-Type", "Authorization"],
}})

print("Flask app initialized")

# Lazy load models - don't load them at startup
_library = None
_tracker = None
_assessment = None
_skill_graph = None
_fingerprint_model = None
_predictor = None
_personalized_generator = None

def get_library():
    global _library
    if _library is None:
        try:
            from models.curriculum_drl import TrackLibrary
            _library = TrackLibrary()
        except Exception as e:
            print(f"Error loading TrackLibrary: {e}")
            _library = {}
    return _library

def get_tracker():
    global _tracker
    if _tracker is None:
        try:
            from utils.learner_tracking import LearnerTracker
            _tracker = LearnerTracker(action_dim=16)
        except Exception as e:
            print(f"Error loading LearnerTracker: {e}")
    return _tracker

def get_assessment():
    global _assessment
    if _assessment is None:
        try:
            from utils.assessment import AssessmentAnalyzer
            _assessment = AssessmentAnalyzer()
        except Exception as e:
            print(f"Error loading AssessmentAnalyzer: {e}")
    return _assessment

def get_skill_graph():
    global _skill_graph
    if _skill_graph is None:
        try:
            from models.skill_graph import SkillGraph
            _skill_graph = SkillGraph()
        except Exception as e:
            print(f"Error loading SkillGraph: {e}")
    return _skill_graph

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "message": "MentoLab backend is running",
            "environment": os.environ.get("ENVIRONMENT", "production"),
        }
    )

@app.route("/api/tracks", methods=["GET"])
def tracks():
    try:
        library = get_library()
        if isinstance(library, dict) and not library:
            return jsonify({"error": "Library not loaded"}), 503
        return jsonify(library.to_metadata())
    except Exception as e:
        print(f"Error in /api/tracks: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/track-content", methods=["GET"])
def track_content():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/lesson-detail", methods=["GET"])
def lesson_detail():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/lesson-question", methods=["POST"])
def lesson_question():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/track-skip-test", methods=["POST"])
def track_skip_test():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/personalized-track", methods=["GET"])
def personalized_track_get():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/personalized-tracks", methods=["GET"])
def personalized_tracks_get():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/personalized-track", methods=["POST"])
def personalized_track_post():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/next-track", methods=["GET"])
def next_track():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/profile", methods=["GET"])
def profile():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/global-insights", methods=["GET"])
def global_insights():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/community-feed", methods=["GET"])
def community_feed():
    return jsonify({"error": "Not yet implemented"}), 501

@app.route("/api/community-report", methods=["GET"])
def community_report():
    return jsonify({"error": "Not yet implemented"}), 501


if __name__ == "__main__":
    # Railway uses PORT env var, but default to 8080
    port = int(os.environ.get("PORT", 8080))
    print(f"Starting Flask app on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
