from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence
import uuid

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()


class LLMUnavailableError(RuntimeError):
    """Raised when the Hugging Face API token is missing or the request fails."""


@dataclass
class PersonalizedTrack:
    personalized_id: str
    title: str
    description: str
    lessons: List[Dict]
    questions: List[Dict]
    source_track_id: str
    generated_at: str


class PersonalizedTrackGenerator:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        hf_model: str = "Qwen/Qwen2.5-7B-Instruct",
        hf_token_env: str = "HF_API_TOKEN",
        index_dir: str = "ml/faiss_indexes",
        storage_dir: str = "ml/personalized_tracks",
    ):
        self.index_dir = Path(index_dir)
        self.storage_dir = Path(storage_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.hf_model = hf_model
        self.hf_token_env = hf_token_env
        self.hf_token = os.getenv(hf_token_env)
        self.embedding_model = embedding_model
        self.embedder: SentenceTransformer | None = None
        self.dimension = 0
        self._ensure_embedder()

    def generate_and_store(self, user_id: str, track: Dict, report: Dict) -> PersonalizedTrack | None:
        if not self.is_ready():
            print("[personalized] Generator not ready: missing embedder or token.")
            return None
        docs = self._build_documents(track, report)
        contexts = self._build_and_retrieve(user_id, track["id"], docs)
        track_data = self._call_llm(track, report, contexts)
        record_id = f"{track['id']}-{uuid.uuid4().hex[:8]}"
        payload = PersonalizedTrack(
            personalized_id=record_id,
            title=track_data["title"],
            description=track_data["description"],
            lessons=track_data["lessons"],
            questions=track_data["questions"],
            source_track_id=track["id"],
            generated_at=datetime.utcnow().isoformat(),
        )
        self._save_track(user_id, payload)
        return payload

    def track_history(self, user_id: str) -> List[Dict]:
        path = self.storage_dir / f"{user_id}.json"
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except json.JSONDecodeError:
            return []
        if isinstance(data, dict):
            # Legacy single-entry storage
            return [data]
        if isinstance(data, list):
            return data
        return []

    def latest_track(self, user_id: str) -> Dict | None:
        history = self.track_history(user_id)
        return history[-1] if history else None

    def _build_documents(self, track: Dict, report: Dict) -> List[Dict]:
        docs = []
        lesson_progress = report.get("lesson_progress", {})
        question_scores = report.get("question_scores", {})
        for lesson in track["lessons"]:
            progress = lesson_progress.get(lesson.id if hasattr(lesson, "id") else lesson["id"], {})
            responses = progress.get("responses", {})
            doc_text = (
                f"Lesson {lesson['title']} focuses on {lesson['summary']}. "
                f"Lab mode: {lesson.get('lab_mode', 'hybrid')}. "
                f"Learner completed {len(responses)} question attempts for this lesson."
            )
            docs.append({"id": lesson["id"], "text": doc_text})
        code_scores = {qid: score for qid, score in question_scores.items() if "code" in qid}
        if code_scores:
            snippets = ", ".join(f"{qid}:{score:.2f}" for qid, score in list(code_scores.items())[:5])
            docs.append(
                {
                    "id": f"{track['id']}-code-mindset",
                    "text": f"Code reasoning fingerprints for {track['title']}: {snippets}.",
                }
            )
        if report.get("skipped"):
            docs.append(
                {
                    "id": f"{track['id']}-skip",
                    "text": "Learner skipped this track after passing a mastery test. Emphasize challenge problems.",
                }
            )
        return docs

    def _build_and_retrieve(self, user_id: str, track_id: str, docs: List[Dict], query: str = "Plan the next personalized AI lab track") -> List[str]:
        if not docs:
            return []
        self._ensure_embedder()
        vectors = self.embedder.encode([doc["text"] for doc in docs], convert_to_numpy=True)
        index = faiss.IndexFlatL2(self.dimension)
        index.add(vectors)
        index_path = self.index_dir / f"{user_id}_{track_id}.faiss"
        meta_path = index_path.with_suffix(".json")
        faiss.write_index(index, str(index_path))
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(docs, fh, indent=2)
        query_vec = self.embedder.encode([query], convert_to_numpy=True)
        distances, indices = index.search(query_vec, min(5, len(docs)))
        contexts = []
        for idx in indices[0]:
            contexts.append(docs[idx]["text"])
        return contexts

    def _call_llm(self, track: Dict, report: Dict, contexts: Sequence[str]) -> Dict:
        self._refresh_hf_token()
        if not self.hf_token:
            raise LLMUnavailableError("HF_API_TOKEN is not configured.")
        context_blob = "\n".join(f"- {ctx}" for ctx in contexts)
        
        # Improved prompt - more explicit about JSON format
        prompt = (
            "You are the AI Mentor Lab curriculum generator. "
            "Create a personalized learning track based on the learner's performance. "
            "\n\nIMPORTANT: Respond ONLY with valid JSON. No explanations, no markdown, just pure JSON.\n\n"
            "Required JSON structure:\n"
            "{\n"
            '  "title": "string",\n'
            '  "description": "string",\n'
            '  "lessons": [{"title": "string", "summary": "string", "lab_mode": "string", "challenge_focus": "string"}],\n'
            '  "questions": [{"prompt": "string", "type": "string", "answer_outline": "string"}]\n'
            "}\n\n"
            f"Context from previous performance:\n{context_blob or 'No extra context available.'}\n"
            f"Baseline track: {track['title']} - {track['description']}\n\n"
            "Generate the JSON now:"
        )
        
        headers = {
            "Authorization": f"Bearer {self.hf_token}",
            "Content-Type": "application/json",
        }
        
        response = requests.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers=headers,
            json={
                "model": self.hf_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1000,
                "temperature": 0.3,
            },
            timeout=90,
        )
        
        if response.status_code >= 400:
            raise LLMUnavailableError(f"Hugging Face API error: {response.status_code} {response.text}")
        
        payload = response.json()
        
        # Parse OpenAI-compatible response format
        if isinstance(payload, dict) and "choices" in payload:
            text = payload["choices"][0]["message"]["content"]
        else:
            text = json.dumps(payload)
        
        data = self._safe_json(text)
        data.setdefault("title", "Adaptive Track")
        data.setdefault("description", "Next stage tailored by the mentor LLM.")
        data.setdefault("lessons", [])
        data.setdefault("questions", [])
        return data

    def _save_track(self, user_id: str, payload: PersonalizedTrack) -> None:
        path = self.storage_dir / f"{user_id}.json"
        history = self.track_history(user_id)
        history.append(
            {
                "track_id": payload.personalized_id,
                "user_id": user_id,
                "source_track_id": payload.source_track_id,
                "generated_at": payload.generated_at,
                "track": {
                    "title": payload.title,
                    "description": payload.description,
                    "lessons": payload.lessons,
                    "questions": payload.questions,
                },
            }
        )
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)

    @staticmethod
    def _safe_json(text: str) -> Dict:
        # Remove markdown code blocks
        text = text.strip()
        if text.startswith("```"):
            # Remove ```json or ``` from start
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text.rsplit("\n", 1)[0] if "\n" in text else text[:-3]
        text = text.strip()
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
            
            # If all else fails, return a minimal valid structure
            print(f"[personalized] Could not parse JSON from response: {text[:200]}")
            raise LLMUnavailableError("LLM response is not valid JSON.")

    def _ensure_embedder(self) -> None:
        if self.embedder:
            return
        try:
            self.embedder = SentenceTransformer(self.embedding_model)
            self.dimension = self.embedder.get_sentence_embedding_dimension()
        except Exception:
            print("[personalized] Failed to load sentence transformer.")
            self.embedder = None
            self.dimension = 0

    def _refresh_hf_token(self) -> None:
        self.hf_token = os.getenv(self.hf_token_env)

    def is_ready(self) -> bool:
        self._ensure_embedder()
        self._refresh_hf_token()
        return self.embedder is not None and bool(self.hf_token)
