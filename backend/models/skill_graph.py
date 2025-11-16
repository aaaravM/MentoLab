from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List


class SkillGraph:
    """Stores only real learner events so dashboards stay honest."""

    def __init__(self, path: str = "backend/data/skill_graph.json"):
        self.path = Path(path)
        self.data = {"nodes": {}, "events": []}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as fh:
                self.data = json.load(fh)

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2)

    def log_event(self, event: Dict) -> None:
        self.data["events"].append(event)
        self.data["events"] = self.data["events"][-60:]
        node = self.data["nodes"].setdefault(
            event.get("concept", "general"),
            {"count": 0, "avg_score": 0.0, "avg_minutes": 0.0},
        )
        node["count"] += 1
        node["avg_score"] = float(
            0.8 * node["avg_score"] + 0.2 * event.get("score", 0.0)
        )
        node["avg_minutes"] = float(
            0.8 * node["avg_minutes"] + 0.2 * event.get("minutes", 0.0)
        )
        self._persist()

    def insights(self) -> Dict:
        popular = sorted(
            self.data["nodes"].items(),
            key=lambda item: item[1]["count"],
            reverse=True,
        )[:3]
        return {
            "total_events": len(self.data["events"]),
            "popular_topics": [name for name, _ in popular],
            "notes": "All metrics update once actual learners interact.",
        }

    def recent_events(self) -> List[Dict]:
        return list(reversed(self.data["events"][-20:]))

    def node_count(self) -> int:
        return len(self.data["nodes"])

    def event_count(self) -> int:
        return len(self.data["events"])

    def daily_report(self) -> Dict:
        now = datetime.utcnow()
        window_start = now - timedelta(days=1)
        track_counts: Dict[str, int] = {}
        narratives: Dict[str, List[str]] = {}
        for event in reversed(self.data["events"]):
            timestamp = event.get("timestamp")
            if not timestamp:
                continue
            try:
                ts = datetime.fromisoformat(timestamp)
            except ValueError:
                continue
            if ts < window_start:
                continue
            track_id = event.get("track_id") or "general"
            track_counts[track_id] = track_counts.get(track_id, 0) + 1
            narratives.setdefault(track_id, []).append(event.get("message", "activity"))
        top_tracks = sorted(track_counts.items(), key=lambda item: item[1], reverse=True)[:3]
        return {
            "date": now.strftime("%Y-%m-%d"),
            "total_events": sum(track_counts.values()),
            "top_tracks": top_tracks,
            "stories": {track: msgs[:3] for track, msgs in narratives.items()},
        }
