from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Dict, List

from models.curriculum_drl import Question


class _CodeVisitor(ast.NodeVisitor):
    def __init__(self):
        self.loops = 0
        self.conditionals = 0
        self.functions = 0

    def visit_For(self, node):  # noqa: N802
        self.loops += 1
        self.generic_visit(node)

    def visit_While(self, node):  # noqa: N802
        self.loops += 1
        self.generic_visit(node)

    def visit_If(self, node):  # noqa: N802
        self.conditionals += 1
        self.generic_visit(node)

    def visit_FunctionDef(self, node):  # noqa: N802
        self.functions += 1
        self.generic_visit(node)


@dataclass
class AssessmentResult:
    score: float
    is_correct: bool
    feedback: str
    features: Dict[str, float]
    diagnostics: Dict[str, str]


class AssessmentAnalyzer:
    """Grades fill-in, true/false, and code prompts with deterministic heuristics."""

    def evaluate(self, question: Question, response: str) -> AssessmentResult:
        response = (response or "").strip()
        skill_feature = self._skill_key(question.skill_tag)
        features = {skill_feature: 0.0}
        diagnostics: Dict[str, str] = {}
        score = 0.0
        feedback = question.explanation

        if question.type == "fill_blank":
            if response.lower() == str(question.answer).strip().lower():
                score = 1.0
        elif question.type == "true_false":
            truthy = response.lower() in {"true", "t", "1", "yes"}
            score = 1.0 if truthy == question.answer else 0.0
        elif question.type == "code":
            keywords = [kw.lower() for kw in question.answer]
            matches = sum(1 for kw in keywords if kw in response.lower())
            score = matches / max(len(keywords), 1)
            score = min(1.0, score)
            missing = [kw for kw in keywords if kw not in response.lower()]
            if missing:
                diagnostics["missing_keywords"] = ", ".join(missing[:5])
            visitor = _CodeVisitor()
            try:
                visitor.visit(ast.parse(response))
            except SyntaxError as exc:
                diagnostics["syntax_error"] = f"{exc.msg} at line {exc.lineno}"
            features["code_structure"] = min(
                (visitor.loops + visitor.conditionals + visitor.functions) / 6, 1.0
            )

        features[skill_feature] = score
        return AssessmentResult(
            score=score,
            is_correct=score >= 0.8,
            feedback=feedback if score >= 0.8 else f"Review: {feedback}",
            features=features,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _skill_key(tag: str) -> str:
        mapping = {
            "code": "code_accuracy",
            "math": "math_reasoning",
            "retrieval": "retrieval_reasoning",
            "planning": "planning",
            "theory": "theory_depth",
        }
        return mapping.get(tag, "code_accuracy")
