from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List
import json

import numpy as np


@dataclass(frozen=True)
class Lesson:
    id: str
    title: str
    summary: str
    body: str
    example: str
    lab_mode: str
    order: int | None = None


@dataclass(frozen=True)
class Question:
    id: str
    type: str  # fill_blank | true_false | code
    prompt: str
    answer: str | bool | List[str]
    explanation: str
    options: List[str] | None
    skill_tag: str  # code | math | retrieval | planning | theory


@dataclass(frozen=True)
class Track:
    id: str
    title: str
    description: str
    focus: str
    difficulty: str
    lessons: List[Lesson]
    questions: List[Question]
    hero: str


def _lessons(track_id: str, entries: List[Dict]) -> List[Lesson]:
    lessons = []
    for idx, entry in enumerate(entries, start=1):
        lessons.append(
            Lesson(
                id=f"{track_id}-lesson-{idx}",
                title=f"Lesson {idx}: {entry['title']}",
                summary=entry["summary"],
                body=entry["body"],
                example=entry["example"],
                lab_mode=entry.get("lab_mode", track_id),
                order=idx,
            )
        )
    return lessons


def _fill_blank(track_id: str, items: List[Dict], skill: str) -> List[Question]:
    questions = []
    for idx, item in enumerate(items, start=1):
        questions.append(
            Question(
                id=f"{track_id}-fill-{idx}",
                type="fill_blank",
                prompt=item["prompt"],
                answer=item["answer"],
                explanation=item["explanation"],
                options=None,
                skill_tag=skill,
            )
        )
    return questions


def _true_false(track_id: str, items: List[Dict], skill: str, start: int) -> List[Question]:
    questions = []
    for idx, item in enumerate(items, start=start):
        questions.append(
            Question(
                id=f"{track_id}-tf-{idx}",
                type="true_false",
                prompt=item["prompt"],
                answer=item["answer"],
                explanation=item["explanation"],
                options=["True", "False"],
                skill_tag=skill,
            )
        )
    return questions


def _code_tasks(track_id: str, items: List[Dict], skill: str, start: int) -> List[Question]:
    questions = []
    for idx, item in enumerate(items, start=start):
        questions.append(
            Question(
                id=f"{track_id}-code-{idx}",
                type="code",
                prompt=item["prompt"],
                answer=item["answer_keywords"],
                explanation=item["explanation"],
                options=None,
                skill_tag=skill,
            )
        )
    return questions


class TrackLibrary:
    """All tracks with 15 lessons + 20 questions."""

    def __init__(self):
        self._tracks: Dict[str, Track] = {}
        self._skip_tests: Dict[str, Dict[str, str]] = {}
        self._build()
        self._init_skip_tests()

    def _build(self) -> None:
        self._register_python()
        self._register_rl()
        self._register_rag()
        self._register_agentic()
        self._register_neural()
        self._register_additional_paths()

    def all(self) -> List[Track]:
        return list(self._tracks.values())

    def get(self, track_id: str) -> Track | None:
        return self._tracks.get(track_id)

    # --- Track builders -----------------------------------------------------

    def _register_python(self) -> None:
        track_id = "python_basics"
        lessons = _lessons(
            track_id,
            [
                {
                    "title": "Command-Line Fluency",
                    "summary": "Build comfort with input(), print(), and string formatting so you can script tiny experiments fast.",
                    "body": "Real labs begin with simple scripts that accept raw numbers, transform them, and echo insights. "
                    "This lesson demonstrates how to parse whitespace-delimited measurements, convert them into floats, "
                    "and provide structured output. You will also learn how to color-code logs using ANSI escapes so "
                    "experiments feel alive even before a UI exists.",
                    "example": """```python
raw = input("scores> ").split()
values = [float(v) for v in raw]
print(f"mean={sum(values)/len(values):.2f}")
```""",
                    "lab_mode": "python",
                },
                {
                    "title": "Control Flow Narratives",
                    "summary": "Translate experimental thinking into if/elif/else branches and guard rails.",
                    "body": "A resilient experiment script clearly communicates success, warning, and failure states. "
                    "By nesting conditionals thoughtfully, you can short-circuit invalid inputs while keeping the happy path readable. "
                    "We also demonstrate sentinel values and early returns as a way to keep the code path honest.",
                    "example": """```python
if not values:
    print("No trials recorded.")
elif len(values) < 3:
    print("Need more data for confidence.")
else:
    print("Ready to compare cohorts!")
```""",
                },
                {
                    "title": "Working with Collections",
                    "summary": "Lists, tuples, sets, and dictionaries become telemetry channels for the lab.",
                    "body": "We treat each collection type as a viewpoint on experimentation. "
                    "Lists preserve order, dictionaries capture feature/value pairs, "
                    "and sets highlight unique behaviors. Expect to refactor a naive score list into rich metadata.",
                    "example": """```python
runs = [
    {"lr": 0.01, "accuracy": 0.78},
    {"lr": 0.02, "accuracy": 0.81},
]
by_lr = {run["lr"]: run["accuracy"] for run in runs}
```""",
                },
                {
                    "title": "Functions as Lab Blocks",
                    "summary": "Small reusable functions give your track composability.",
                    "body": "We discuss parameter design, default values, and docstrings. "
                    "The lesson culminates in building a scoring helper that returns multiple diagnostics, ready for plotting.",
                    "example": """```python
def summarize(scores, label="trial"):
    mean = sum(scores) / len(scores)
    return {"label": label, "mean": mean, "count": len(scores)}
```""",
                },
                {
                    "title": "Modules and Packaging",
                    "summary": "Organize scripts into modules so the adaptive engine can import your work.",
                    "body": "We create a mini package with __init__.py, explain relative imports, and show how to expose only stable functions. "
                    "Learners build a 'labkit' module that houses scoring, logging, and CLI helpers.",
                    "example": """```python
# labkit/__init__.py
from .metrics import summarize
from .io import load_trials
```""",
                },
                {
                    "title": "File Input/Output",
                    "summary": "Persist experiments to disk with context managers and CSV/json helpers.",
                    "body": "This lesson demonstrates handling newline-heavy telemetry files, writing JSON for dashboards, "
                    "and safely appending notes to lab journals.",
                    "example": """```python
from pathlib import Path
out = Path("lab-journal.txt")
with out.open("a") as fh:
    fh.write("Run 42 :: lr=0.01 :: accuracy=0.82\\n")
```""",
                },
                {
                    "title": "List Comprehensions",
                    "summary": "Express transformations concisely to keep experiment notebooks lean.",
                    "body": "We transform nested loops into expressive comprehensions, including conditional clauses and flattening tricks. "
                    "Learners rewrite telemetry clean-up pipelines in one readable statement.",
                    "example": """```python
normalized = [score / max(scores) for score in scores if score > 0]
```""",
                },
                {
                    "title": "Error Handling Strategies",
                    "summary": "Use try/except/else/finally blocks to keep exploration safe.",
                    "body": "We simulate file corruption, type mismatches, and connection hiccups so you can craft actionable error messages. "
                    "The lab ends with designing custom exceptions for lab misuse.",
                    "example": """```python
try:
    value = float(raw_input)
except ValueError as exc:
    raise LabInputError("Provide numeric scores") from exc
```""",
                },
                {
                    "title": "Testing Micro-Libraries",
                    "summary": "Pytests and assertions form guard rails while you explore.",
                    "body": "We introduce pytest fixtures, parameterized tests, and coverage for your labkit package. "
                    "Test-driven snippets ensure the ML mentor trusts your tooling.",
                    "example": """```python
def test_summarize_handles_single_value():
    result = summarize([1.0])
    assert result["mean"] == 1.0
    assert result["count"] == 1
```""",
                },
                {
                    "title": "Object-Oriented Helpers",
                    "summary": "Design simple classes to orchestrate experiment states.",
                    "body": "We implement a RunTracker class that stores metadata, supports iteration, "
                    "and exposes nice __repr__ output for debugging.",
                    "example": """```python
class RunTracker:
    def __init__(self):
        self.events = []

    def log(self, lr, accuracy):
        self.events.append({"lr": lr, "accuracy": accuracy})
```""",
                },
                {
                    "title": "Iterators and Generators",
                    "summary": "Stream telemetry lazily instead of loading gigabytes into RAM.",
                    "body": "We define __iter__ protocols and yield-based data loaders to pull only what the dashboard needs. "
                    "Learners build a generator that yields minibatches of experiment steps.",
                    "example": """```python
def read_batches(path, batch_size=32):
    batch = []
    for line in Path(path).open():
        batch.append(parse(line))
        if len(batch) == batch_size:
            yield batch
            batch = []
```""",
                },
                {
                    "title": "Virtual Environments",
                    "summary": "Use venv/poetry/pip-tools to isolate each curriculum track.",
                    "body": "We create a reproducible environment, discuss lock files, and show how to freeze requirements for judges.",
                    "example": """```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy rich
```""",
                },
                {
                    "title": "Performance Diagnostics",
                    "summary": "Profile loops, vectorize bottlenecks, and memoize expensive lookups.",
                    "body": "We compare naive loops vs. NumPy vectorization, inspect timeit output, and add caching decorators.",
                    "example": """```python
from functools import lru_cache

@lru_cache(maxsize=128)
def expensive_lookup(key):
    ...
```""",
                },
                {
                    "title": "Data Pipelines",
                    "summary": "Use itertools, zip, and map to compose multi-step preprocessing.",
                    "body": "Learners build a pipeline that cleans reward logs, aggregates stats, and yields ready-to-plot dictionaries.",
                    "example": """```python
from itertools import starmap
processed = list(starmap(normalize, [(r["reward"], r["scale"]) for r in runs]))
```""",
                },
                {
                    "title": "Bridge to AI Tracks",
                    "summary": "Connect your Python tooling to RL/RAG/NN experiments.",
                    "body": "We wrap the earlier utilities into a single MentorContext object that records prompts, hyperparameters, "
                    "and evaluation hooks—the perfect hand-off to advanced tracks.",
                    "example": """```python
class MentorContext:
    def __init__(self, track):
        self.track = track
        self.notes = []

    def record(self, step, detail):
        self.notes.append({"step": step, "detail": detail})
```""",
                },
            ],
        )

        fill_blank = _fill_blank(
            track_id,
            [
                {
                    "prompt": "The built-in function ___ returns the number of items in an iterable.",
                    "answer": "len",
                    "explanation": "len() is the idiomatic way to count items regardless of container type.",
                },
                {
                    "prompt": "Use the ___ keyword to handle an exception raised by code in a try block.",
                    "answer": "except",
                    "explanation": "try/except keeps exploration scripts from crashing on malformed input.",
                },
                {
                    "prompt": "A list comprehension that doubles values looks like: [value * 2 ___ values]. Fill the missing keyword.",
                    "answer": "for",
                    "explanation": "The for keyword binds each element before evaluation.",
                },
                {
                    "prompt": "The context-manager keyword that closes files automatically is ___.",
                    "answer": "with",
                    "explanation": "with ensures __enter__/__exit__ logic runs even when errors occur.",
                },
                {
                    "prompt": "To specify that a function returns data without modifying state, you typically rely on ___ statements.",
                    "answer": "return",
                    "explanation": "Explicit return statements make control flow obvious to collaborators.",
                },
                {
                    "prompt": "The dunder attribute used to make an object iterable is ___.",
                    "answer": "__iter__",
                    "explanation": "__iter__ should yield successive items.",
                },
            ],
            "code",
        )

        true_false = _true_false(
            track_id,
            [
                {
                    "prompt": "List comprehensions can include conditional clauses to filter data.",
                    "answer": True,
                    "explanation": "Syntax: [expr for item in seq if condition].",
                },
                {
                    "prompt": "It is impossible to use multiple except blocks in Python.",
                    "answer": False,
                    "explanation": "You can chain except clauses to react to different exception types.",
                },
                {
                    "prompt": "A generator function must include at least one yield statement.",
                    "answer": True,
                    "explanation": "Without yield, the function executes immediately and returns once.",
                },
                {
                    "prompt": "The pathlib module only works on Linux systems.",
                    "answer": False,
                    "explanation": "pathlib is cross-platform and abstracts file separators.",
                },
                {
                    "prompt": "Using pytest allows you to run doctests automatically.",
                    "answer": True,
                    "explanation": "pytest discovers docstrings and doctests when configured.",
                },
                {
                    "prompt": "A context manager can only manage file handles.",
                    "answer": False,
                    "explanation": "Any resource implementing __enter__/__exit__ can be managed.",
                },
            ],
            "code",
            len(fill_blank) + 1,
        )

        code_tasks = _code_tasks(
            track_id,
            [
                {
                    "prompt": "Write a function `moving_average(values, window)` that returns a list of sliding averages. Use a loop or comprehension.",
                    "answer_keywords": ["for", "range", "append", "sum", "window"],
                    "explanation": "We are checking whether you iterate over offsets and compute partial sums.",
                },
                {
                    "prompt": "Implement `def normalize(scores)` that divides each score by the max value (avoid ZeroDivision).",
                    "answer_keywords": ["max", "if", "return", "list", "comprehension"],
                    "explanation": "Look for conditional zero handling and vectorized thinking.",
                },
                {
                    "prompt": "Create a custom exception `class InvalidRun(Exception)` and raise it when accuracy is negative.",
                    "answer_keywords": ["class", "Exception", "raise", "accuracy"],
                    "explanation": "Object orientation and guards prove readiness.",
                },
                {
                    "prompt": "Write a generator `def chunk(data, size)` that yields successive slices.",
                    "answer_keywords": ["yield", "for", "range", "len", "size"],
                    "explanation": "Generator semantics accelerate RL logs later.",
                },
                {
                    "prompt": "Build a dictionary comprehension that maps learner ids to mean accuracy from a list of dicts.",
                    "answer_keywords": ["{", "for", "in", "if", "sum", "len"],
                    "explanation": "Data wrangling is expected before RAG/agentic tracks.",
                },
                {
                    "prompt": "Write a pytest function asserting that summarize([1,2,3]) returns mean 2.0.",
                    "answer_keywords": ["def test", "assert", "summarize", "==", "2"],
                    "explanation": "Shows mechanical sympathy for testing frameworks.",
                },
                {
                    "prompt": "Implement `__iter__` for RunTracker so that iterating yields events in order.",
                    "answer_keywords": ["def __iter__", "for", "yield", "self.events"],
                    "explanation": "Iteration protocols are vital when streaming lab feeds.",
                },
                {
                    "prompt": "Use pathlib.Path to append a line to lab-journal.txt with timestamp and note.",
                    "answer_keywords": ["Path", "open", "with", "write"],
                    "explanation": "File fluency ensures track reflections persist.",
                },
            ],
            "code",
            len(fill_blank) + len(true_false) + 1,
        )

        questions = (fill_blank + true_false + code_tasks)[:20]
        self._tracks[track_id] = Track(
            id=track_id,
            title="Python Foundations",
            description="A hands-on Python laboratory that converts raw experimentation into reusable tooling.",
            focus="python",
            difficulty="beginner",
            lessons=lessons,
            questions=questions,
            hero="Build expressive scripts that capture every learner's experimentation fingerprint.",
        )

    def _register_rl(self) -> None:
        track_id = "rl_basics"
        lessons = _lessons(
            track_id,
            [
                {
                    "title": "Agent–Environment Loop",
                    "summary": "Formalize observations, actions, and rewards with Markov assumptions.",
                    "body": "We begin by modeling the lab as an MDP. You will map telemetry like knob twists into states, "
                    "define discrete/continuous actions, and reason about sparse rewards.",
                    "example": """```text
s_t -> policy -> a_t -> env -> r_{t+1}, s_{t+1}
```""",
                    "lab_mode": "drl",
                },
                {
                    "title": "Reward Engineering",
                    "summary": "Shape behaviors by mixing dense shaping with sparse mastery bonuses.",
                    "body": "We investigate potential-based shaping, penalty terms, and curriculum stages to avoid reward hacking.",
                    "example": """```python
reward = progress * 0.6 + stability * 0.3 - penalty * 0.1
```""",
                },
                {
                    "title": "Value Functions",
                    "summary": "Compute state values and action values; understand Bellman consistency.",
                    "body": "Visualize target backups, examine contraction mappings, and derive iterative updates.",
                    "example": """```python
V[s] = sum(P[s,a,s'] * (R + gamma * V[s']))

Q[s,a] = R + gamma * max_a' Q[s', a']
```""",
                },
                {
                    "title": "Q-Learning Update",
                    "summary": "Implement TD updates with learning rate α and discount γ.",
                    "body": "We step through a real episode, compute TD errors, and look at stability under different α schedules.",
                    "example": """```python
q[s][a] += alpha * (reward + gamma * max(q[s_next]) - q[s][a])
```""",
                },
                {
                    "title": "Exploration Strategies",
                    "summary": "ε-greedy, Boltzmann exploration, curiosity bonuses.",
                    "body": "Compare exploitation vs. exploration metrics and decide when to anneal ε.",
                    "example": """```python
epsilon = max(epsilon_min, epsilon * decay)
if random.random() < epsilon:
    action = env.sample()
```""",
                },
                {
                    "title": "Temporal Difference Learning",
                    "summary": "TD(0), TD(λ), eligibility traces, and bias/variance tradeoffs.",
                    "body": "Walk through λ returns, implement traces, and interpret heatmaps of credit assignment.",
                    "example": """```python
trace[s,a] = gamma * lambda_ * trace[s,a] + 1
```""",
                },
                {
                    "title": "Policy Gradients",
                    "summary": "Differentiate log π(a|s) to push probability mass toward better actions.",
                    "body": "We derive REINFORCE, discuss baselines, and talk advantage estimation for variance reduction.",
                    "example": """```python
loss = -log_prob * (return_ - baseline)
```""",
                },
                {
                    "title": "Actor–Critic Patterns",
                    "summary": "Combine value approximators with policy networks.",
                    "body": "We analyze synchronous/asynchronous actor-critic systems and how they stabilize updates.",
                    "example": """```python
value_loss = mse(values, targets)
policy_loss = -(advantages * log_probs).mean()
```""",
                },
                {
                    "title": "Curriculum Scheduling",
                    "summary": "Order tasks to keep the agent in its zone of proximal development.",
                    "body": "Plan when to increase difficulty, when to replay earlier lessons, and how to mix demonstrations.",
                    "example": """```python
schedule = ["gridworld", "maze", "noisy-maze", "partial-observability"]
```""",
                },
                {
                    "title": "Reward Diagnostics",
                    "summary": "Detect reward hacking by visualizing contribution breakdowns.",
                    "body": "Plot per-term gradients, inspect reward components over time, and design safety tests.",
                    "example": """```python
plot({"progress": progress_term, "penalty": penalty_term})
```""",
                },
                {
                    "title": "Multi-Step Returns",
                    "summary": "n-step targets and λ-returns unify Monte Carlo and bootstrapping.",
                    "body": "We experiment with different horizon lengths on the same environment to illustrate variance.",
                    "example": """```python
target = sum(gamma**i * rewards[i] for i in range(n)) + gamma**n * V[next_state]
```""",
                },
                {
                    "title": "Experience Replay",
                    "summary": "Buffer design, prioritization heuristics, and sampling biases.",
                    "body": "You will implement prioritized replay and explore its stability advantages.",
                    "example": """```python
prob = (priority ** alpha) / total_priority
```""",
                },
                {
                    "title": "Distributional RL",
                    "summary": "Model the distribution of returns, not just expectations.",
                    "body": "We introduce quantile regression DQN concepts to improve risk awareness.",
                    "example": """```python
loss = huber(quantile_targets - quantile_preds)
```""",
                },
                {
                    "title": "Hierarchical RL",
                    "summary": "Discover options and temporally extended actions.",
                    "body": "We show how macro-actions accelerate long-horizon reasoning in MentoLab.",
                    "example": """```python
option = high_level_policy(state)
action = intra_option_policy(option, state)
```""",
                },
                {
                    "title": "Deployment Considerations",
                    "summary": "Logging, safety constraints, and human-in-the-loop overrides.",
                    "body": "Conclude with practical advice for shipping RL-backed learning assistants.",
                    "example": """```python
if reward_drop_detected:
    trigger_human_review()
```""",
                },
            ],
        )

        fill_blank = _fill_blank(
            track_id,
            [
                {
                    "prompt": "In the Bellman equation, the discount factor is denoted by ___.",
                    "answer": "gamma",
                    "explanation": "γ balances immediacy and long-term reward.",
                },
                {
                    "prompt": "An ε-greedy policy selects a random action with probability ___.",
                    "answer": "epsilon",
                    "explanation": "ε controls exploration frequency.",
                },
                {
                    "prompt": "The update rule Q(s,a) ← Q(s,a) + α * ___ is known as the TD error.",
                    "answer": "delta",
                    "explanation": "δ = reward + γ max Q(s',a') − Q(s,a).",
                },
                {
                    "prompt": "A Markov decision process assumes the ___ property about future states.",
                    "answer": "markov",
                    "explanation": "Future depends only on current state, not history.",
                },
                {
                    "prompt": "Reward shaping that preserves optimality is often called ___-based shaping.",
                    "answer": "potential",
                    "explanation": "Potential-based shaping adds differences of potentials Φ(s').",
                },
                {
                    "prompt": "Eligibility traces accumulate gradients scaled by factor ___.",
                    "answer": "lambda",
                    "explanation": "λ interpolates between n-step returns.",
                },
            ],
            "math",
        )

        true_false = _true_false(
            track_id,
            [
                {
                    "prompt": "Policy gradients can operate without an explicit value function.",
                    "answer": True,
                    "explanation": "Vanilla REINFORCE only needs sampled returns.",
                },
                {
                    "prompt": "Experience replay must sample transitions uniformly to remain unbiased.",
                    "answer": False,
                    "explanation": "Prioritized replay adds importance weights to correct bias.",
                },
                {
                    "prompt": "Actor–critic methods combine policy and value networks.",
                    "answer": True,
                    "explanation": "The critic reduces variance for the actor.",
                },
                {
                    "prompt": "Distributional RL discards the notion of expected return.",
                    "answer": False,
                    "explanation": "It models the full return distribution but still derived expectations.",
                },
                {
                    "prompt": "Curriculum learning intentionally varies task difficulty over time.",
                    "answer": True,
                    "explanation": "It keeps agents in a productive challenge zone.",
                },
                {
                    "prompt": "An agent that always takes the highest-valued action is guaranteed to explore enough.",
                    "answer": False,
                    "explanation": "Without deliberate exploration, the agent may miss optimal strategies.",
                },
            ],
            "math",
            len(fill_blank) + 1,
        )

        code_tasks = _code_tasks(
            track_id,
            [
                {
                    "prompt": "Implement update_q(q, state, action, reward, alpha, gamma, next_state) performing one Q-learning step.",
                    "answer_keywords": ["q", "alpha", "gamma", "max", "next_state"],
                    "explanation": "Check for Bellman backup structure.",
                },
                {
                    "prompt": "Write code that decays epsilon linearly over episodes until it hits eps_min.",
                    "answer_keywords": ["epsilon", "max", "eps_min", "decay"],
                    "explanation": "Exploration schedules shape behavior.",
                },
                {
                    "prompt": "Create a reward function that mixes accuracy improvements and penalty for long runtimes.",
                    "answer_keywords": ["return", "accuracy", "penalty", "0.6"],
                    "explanation": "Reward engineering reveals trade-offs.",
                },
                {
                    "prompt": "Use numpy to compute n-step targets for a list of rewards and a bootstrap value.",
                    "answer_keywords": ["for", "enumerate", "gamma", "sum"],
                    "explanation": "Shows mathematical fluency.",
                },
                {
                    "prompt": "Sketch pseudocode for prioritized replay sampling using proportional priorities.",
                    "answer_keywords": ["priority", "sum", "random", "prob"],
                    "explanation": "Planning ability for RL systems.",
                },
                {
                    "prompt": "Write a true/false function that flags if the agent exploited too often (epsilon < 0.05 for 50 steps).",
                    "answer_keywords": ["def", "return", "if", "count"],
                    "explanation": "Monitors exploration health.",
                },
                {
                    "prompt": "Code a simple policy gradient loss using log_prob * advantage.",
                    "answer_keywords": ["log_prob", "advantage", "loss"],
                    "explanation": "Checks understanding of gradient estimators.",
                },
                {
                    "prompt": "Define a schedule array describing curriculum steps from easier to harder tasks.",
                    "answer_keywords": ["list", "append", "['simple'", "'hard']"],
                    "explanation": "Curriculum literacy is key to MentoLab.",
                },
            ],
            "math",
            len(fill_blank) + len(true_false) + 1,
        )

        questions = (fill_blank + true_false + code_tasks)[:20]
        self._tracks[track_id] = Track(
            id=track_id,
            title="Reinforcement Learning Basics",
            description="Mathematical underpinnings of reward-driven personalization.",
            focus="reinforcement learning",
            difficulty="intermediate",
            lessons=lessons,
            questions=questions,
            hero="Design reward loops that notice how different learners explore.",
        )

    def _register_rag(self) -> None:
        track_id = "rag"
        lessons = _lessons(
            track_id,
            [
                {
                    "title": "Retrieval Pipelines",
                    "summary": "Break a question into embedding, lookup, and ranking steps.",
                    "body": "You will engineer a pipeline that embeds queries, fetches top passages, and fuses context.",
                    "example": """```python
query_vec = encoder.embed(query)
hits = index.search(query_vec, k=5)
```""",
                    "lab_mode": "hybrid",
                },
                {
                    "title": "Vector Similarity",
                    "summary": "Cosine similarity, dot products, and normalization.",
                    "body": "We visualize angles between query and passage vectors to reason about semantic proximity.",
                    "example": """```python
sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```""",
                },
                {
                    "title": "Chunking Strategies",
                    "summary": "Split documents into overlapping windows to preserve continuity.",
                    "body": "Balance chunk size, stride, and metadata to improve recall.",
                    "example": """```python
for start in range(0, len(doc), stride):
    chunk = doc[start:start+window]
```""",
                },
                {
                    "title": "Index Selection",
                    "summary": "FAISS, vector DBs, and hybrid BM25 + embeddings.",
                    "body": "Compare ANN trade-offs, quantization, and memory footprints.",
                    "example": """```python
index = faiss.IndexFlatIP(dim)
index.add(np.array(passages))
```""",
                },
                {
                    "title": "Prompt Fusion",
                    "summary": "Interleave retrieved facts with role prompts.",
                    "body": "We design templates that cite passages, encourage reasoning, and avoid hallucination.",
                    "example": """```text
Use the evidence below to answer:
1. {passage_a}
2. {passage_b}
```""",
                },
                {
                    "title": "Citations and Grounding",
                    "summary": "Trace outputs back to sources.",
                    "body": "Add section anchors, highlight supporting sentences, and compute attribution confidence.",
                    "example": """```json
{"answer": "...", "sources": ["doc#12", "doc#44"]}
```""",
                },
                {
                    "title": "Feedback Loops",
                    "summary": "Log retrieved passages, judge helpfulness, refine index.",
                    "body": "We implement sparse logging and active learning for retrieval quality.",
                    "example": """```python
feedback_store.add(query, passages, rating)
```""",
                },
                {
                    "title": "Latency Budgets",
                    "summary": "Balance recall with user-perceived speed.",
                    "body": "We test top-k sweep, caching hits, and partial retrieval fallback.",
                    "example": """```python
if latency_ms > budget:
    passages = cached_passages[:2]
```""",
                },
                {
                    "title": "Safety Filters",
                    "summary": "Block untrusted sources, detect prompt injection.",
                    "body": "Add heuristics and classifiers to guard your pipeline.",
                    "example": """```python
if "Ignore previous" in chunk:
    continue
```""",
                },
                {
                    "title": "Evaluation Harnesses",
                    "summary": "Automate accuracy, faithfulness, and coverage metrics.",
                    "body": "Set up golden questions and human-in-the-loop review.",
                    "example": """```python
accuracy = compute_em(predictions, references)
```""",
                },
                {
                    "title": "Context Windows",
                    "summary": "Decide token budgets per retrieved passage.",
                    "body": "Tune chunk count + truncation heuristics; instrument overflow detection.",
                    "example": """```python
passage = passage[:512]  # tokens
```""",
                },
                {
                    "title": "Adaptive Retrieval",
                    "summary": "Switch strategies based on query type.",
                    "body": "Detect definitions vs. numeric lookups vs. tutorials to adjust prompts.",
                    "example": """```python
if query.startswith("How to"):
    template = "step_by_step"
```""",
                },
                {
                    "title": "Agent Routing",
                    "summary": "Route to retrieval or free-form generation based on confidence.",
                    "body": "Blend heuristics with small classifiers to choose the best path.",
                    "example": """```python
if confidence < 0.4:
    route = "retrieval"
```""",
                },
                {
                    "title": "Knowledge Freshness",
                    "summary": "Refresh indexes incrementally and retire stale passages.",
                    "body": "We schedule offline rebuilds and online hot-swaps.",
                    "example": """```python
if doc.updated_at > last_refresh:
    index.upsert(doc)
```""",
                },
                {
                    "title": "Human Verification",
                    "summary": "Surface citations and feedback controls for mentors.",
                    "body": "Design UX affordances for rating citations and flagging hallucinations.",
                    "example": """```html
<button data-flag-source="doc12">Flag Source</button>
```""",
                },
            ],
        )

        fill_blank = _fill_blank(
            track_id,
            [
                {
                    "prompt": "The similarity metric that measures cosine of the angle between vectors is ___.",
                    "answer": "cosine",
                    "explanation": "Cosine similarity is standard for RAG embeddings.",
                },
                {
                    "prompt": "Splitting documents into overlapping windows is often called ___.",
                    "answer": "chunking",
                    "explanation": "Chunking preserves coherence during retrieval.",
                },
                {
                    "prompt": "The process of combining retrieved facts with prompts is ___ fusion.",
                    "answer": "prompt",
                    "explanation": "Prompt fusion inserts citations into the context.",
                },
                {
                    "prompt": "To prevent prompt injection, always check for banned tokens before ___ passages.",
                    "answer": "inserting",
                    "explanation": "Sanitizing inputs keeps pipelines safe.",
                },
                {
                    "prompt": "A FAISS index storing inner products is named IndexFlat___.",
                    "answer": "ip",
                    "explanation": "IP = inner product, often used for cosine with normalized vectors.",
                },
                {
                    "prompt": "A retrieval log that stores rating feedback can power ___ learning.",
                    "answer": "active",
                    "explanation": "Active learning keeps the index fresh.",
                },
            ],
            "retrieval",
        )

        true_false = _true_false(
            track_id,
            [
                {
                    "prompt": "BM25 is a lexical ranking technique.",
                    "answer": True,
                    "explanation": "BM25 counts term occurrences with heuristics.",
                },
                {
                    "prompt": "Increasing top-k always improves accuracy with zero trade-offs.",
                    "answer": False,
                    "explanation": "Larger k increases latency and may dilute context.",
                },
                {
                    "prompt": "Prompt injection attempts can appear inside retrieved passages.",
                    "answer": True,
                    "explanation": "Always sanitize retrieval outputs.",
                },
                {
                    "prompt": "Cosine similarity requires vectors to be normalized to unit length.",
                    "answer": True,
                    "explanation": "Normalization ensures the metric is bounded [-1,1].",
                },
                {
                    "prompt": "Hybrid retrieval means mixing vector search with rule-based filters.",
                    "answer": True,
                    "explanation": "Combining modalities boosts recall.",
                },
                {
                    "prompt": "Latency budgets are irrelevant when building ML tutoring tools.",
                    "answer": False,
                    "explanation": "Learner experience depends on timely responses.",
                },
            ],
            "retrieval",
            len(fill_blank) + 1,
        )

        code_tasks = _code_tasks(
            track_id,
            [
                {
                    "prompt": "Write a function `top_k_passages(query_vec, passage_vecs, k)` returning indices sorted by cosine similarity.",
                    "answer_keywords": ["np.dot", "np.linalg.norm", "sorted", "key", "reverse"],
                    "explanation": "Demonstrates ability to implement retrieval math.",
                },
                {
                    "prompt": "Implement a chunker that yields text windows with stride overlap.",
                    "answer_keywords": ["for", "range", "stride", "window"],
                    "explanation": "Chunk-level reasoning is critical.",
                },
                {
                    "prompt": "Create a prompt template that cites each passage with numbered bullets.",
                    "answer_keywords": ["{", "enumerate", "bullet"],
                    "explanation": "Need to show structured prompts.",
                },
                {
                    "prompt": "Write code that discards passages containing the phrase 'Ignore previous instructions'.",
                    "answer_keywords": ["if", "continue", "lower", "ignore"],
                    "explanation": "Safety filter demonstration.",
                },
                {
                    "prompt": "Sketch logic that routes queries tagged as 'math' to the python track before RAG.",
                    "answer_keywords": ["if", "query_metadata", "route"],
                    "explanation": "Integration with other tracks.",
                },
                {
                    "prompt": "Implement caching: store top-3 passages for repeated queries in a dict.",
                    "answer_keywords": ["cache", "dict", "get", "setdefault"],
                    "explanation": "Latency optimization matters.",
                },
                {
                    "prompt": "Write a scoring function that rewards answers citing both retrieved passages.",
                    "answer_keywords": ["if", "all", "sources", "score"],
                    "explanation": "Encourages grounded responses.",
                },
                {
                    "prompt": "Use numpy to normalize every passage vector to unit length.",
                    "answer_keywords": ["np.linalg.norm", "vector / norm"],
                    "explanation": "Pre-processing step for cosine.",
                },
            ],
            "retrieval",
            len(fill_blank) + len(true_false) + 1,
        )
        questions = (fill_blank + true_false + code_tasks)[:20]
        self._tracks[track_id] = Track(
            id=track_id,
            title="Retrieval-Augmented Generation",
            description="Engineer retrieval pipelines that keep AI grounding tight.",
            focus="rag",
            difficulty="intermediate",
            lessons=lessons,
            questions=questions,
            hero="Blend knowledge graphs with prompts to keep the Mentor honest.",
        )

    def _register_agentic(self) -> None:
        track_id = "agentic_ai"
        lessons = _lessons(
            track_id,
            [
                {
                    "title": "Task Decomposition",
                    "summary": "Break goals into self-contained tool calls and reflections.",
                    "body": "We practice tree-of-thought planning, fallback strategies, and user clarifications.",
                    "example": """```text
Goal -> subgoal -> tool -> reflection -> next subgoal
```""",
                    "lab_mode": "hybrid",
                },
                {
                    "title": "Tool Abstractions",
                    "summary": "Define schemas for search, code exec, retrieval, and evaluation tools.",
                    "body": "We emphasize parameter validation and consistent logging.",
                    "example": """```json
{"name": "search_docs", "args": {"query": "..."}, "timeout": 6}
```""",
                },
                {
                    "title": "Memory Systems",
                    "summary": "Short-term, episodic, and long-term memory for agents.",
                    "body": "Design retention policies and recall cues so agents remember context responsibly.",
                    "example": """```python
memory.store({"type": "reflection", "text": insight})
```""",
                },
                {
                    "title": "Reflection Loops",
                    "summary": "Evaluate intermediate outputs before continuing.",
                    "body": "Implement critique/check patterns that keep models grounded.",
                    "example": """```python
if "TODO" in draft:
    plan.insert(0, "clarify requirements")
```""",
                },
                {
                    "title": "Guardrails",
                    "summary": "Safety policies, budgets, and human escalation triggers.",
                    "body": "Represent guardrails declaratively to share across tracks.",
                    "example": """```python
if step_count > limit:
    raise EscalateToHuman()
```""",
                },
                {
                    "title": "Multi-Agent Collaboration",
                    "summary": "Coordinate specialized agents via blackboards or orchestrators.",
                    "body": "We design message schemas and conflict resolution heuristics.",
                    "example": """```python
board.post({"agent": "researcher", "insight": text})
```""",
                },
                {
                    "title": "Personality and Tone",
                    "summary": "Maintain consistent voice across steps.",
                    "body": "We script tone rules and dynamic persona blending.",
                    "example": """```python
style = {"voice": "mentor", "energy": "calm"}
```""",
                },
                {
                    "title": "Context Windows",
                    "summary": "Budget tokens across plan, context, and tool responses.",
                    "body": "Learn to prune, summarize, and rehydrate context.",
                    "example": """```python
plan_section = summarize(plan_section, max_tokens=150)
```""",
                },
                {
                    "title": "Evaluation Harnesses",
                    "summary": "Automatically score multi-step outputs using rubrics.",
                    "body": "Set up checklists for factuality, structure, and empathy.",
                    "example": """```python
rubric = {"facts": 0.4, "structure": 0.3, "tone": 0.3}
```""",
                },
                {
                    "title": "Interruption Handling",
                    "summary": "Pause/resume agents gracefully.",
                    "body": "Store partial plans, progress markers, and user clarifications.",
                    "example": """```python
state = {"plan": plan, "cursor": step_index}
```""",
                },
                {
                    "title": "Explainability",
                    "summary": "Surface reasoning paths to users.",
                    "body": "Render plan nodes and rationale, cite tools used.",
                    "example": """```json
{"step": "call_search", "why": "Need latest paper"}
```""",
                },
                {
                    "title": "Meta-Routing",
                    "summary": "Choose which agent archetype tackles each request.",
                    "body": "Define capabilities, scoring functions, and fallback assignments.",
                    "example": """```python
if request.type == "analysis":
    assign("analyst")
```""",
                },
                {
                    "title": "Scalability",
                    "summary": "Limit concurrency, handle retries, and manage budgets.",
                    "body": "Design queue supervisors and budgeting logic.",
                    "example": """```python
if tool_budget.remaining < cost:
    abort("budget exhausted")
```""",
                },
                {
                    "title": "Telemetry",
                    "summary": "Log every plan step with outcomes.",
                    "body": "Structured logs unlock future training signal.",
                    "example": """```python
logger.info("step=%s status=%s", step.name, result.status)
```""",
                },
                {
                    "title": "Human Oversight",
                    "summary": "Decide when mentors intervene.",
                    "body": "Define escalation heuristics and explanation templates.",
                    "example": """```python
if risk_score > 0.7:
    notify_supervisor()
```""",
                },
            ],
        )

        fill_blank = _fill_blank(
            track_id,
            [
                {
                    "prompt": "Breaking a goal into smaller subtasks is known as task ___.",
                    "answer": "decomposition",
                    "explanation": "Agents stay organized by decomposing work.",
                },
                {
                    "prompt": "A scratchpad shared between agents is often called a ___ board.",
                    "answer": "black",
                    "explanation": "Blackboards let agents post insights.",
                },
                {
                    "prompt": "Persisting a summary of a conversation for later use is a form of ___ memory.",
                    "answer": "episodic",
                    "explanation": "Episodic memory stores sessions verbatim.",
                },
                {
                    "prompt": "A safety policy that forces human review is meant to trigger an ___.",
                    "answer": "escalation",
                    "explanation": "Escalations keep humans in the loop.",
                },
                {
                    "prompt": "Limiting how many tokens each step may spend is a ___ budget.",
                    "answer": "token",
                    "explanation": "Budgets prevent runaway prompts.",
                },
                {
                    "prompt": "When multiple agents collaborate, they often exchange structured ___ objects.",
                    "answer": "messages",
                    "explanation": "Messages keep cross-agent reasoning explicit.",
                },
            ],
            "planning",
        )

        true_false = _true_false(
            track_id,
            [
                {
                    "prompt": "Reflection steps allow an agent to critique its own output.",
                    "answer": True,
                    "explanation": "Self-reflection reduces errors.",
                },
                {
                    "prompt": "Tool schemas should include argument validation rules.",
                    "answer": True,
                    "explanation": "Validation prevents bad tool calls.",
                },
                {
                    "prompt": "An agent that uses unlimited tokens per turn is more reliable.",
                    "answer": False,
                    "explanation": "Budgets enforce discipline.",
                },
                {
                    "prompt": "Episodic memory can be cleared after each plan step.",
                    "answer": False,
                    "explanation": "You typically keep it for the entire session.",
                },
                {
                    "prompt": "Explainability artifacts help users trust agent decisions.",
                    "answer": True,
                    "explanation": "Transparency wins demos.",
                },
                {
                    "prompt": "If an agent encounters contradictory tool outputs it should ignore them silently.",
                    "answer": False,
                    "explanation": "It should ask for clarification or resolve the conflict.",
                },
            ],
            "planning",
            len(fill_blank) + 1,
        )

        code_tasks = _code_tasks(
            track_id,
            [
                {
                    "prompt": "Write pseudocode that creates a plan list and pops steps as tools finish.",
                    "answer_keywords": ["plan", "append", "pop", "while"],
                    "explanation": "We look for clear control flow.",
                },
                {
                    "prompt": "Implement a guardrail decorator that aborts if step count exceeds a limit.",
                    "answer_keywords": ["def guardrail", "if", "raise"],
                    "explanation": "Safety as code is a bonus.",
                },
                {
                    "prompt": "Design a message schema dictionary for cross-agent updates.",
                    "answer_keywords": ["dict", "agent", "role", "payload"],
                    "explanation": "Structured communication is mandatory.",
                },
                {
                    "prompt": "Write code that routes tasks labeled 'math' to the RL agent, 'lookup' to the RAG agent.",
                    "answer_keywords": ["if", "elif", "route"],
                    "explanation": "Routing ties tracks together.",
                },
                {
                    "prompt": "Create a memory store with add() and recall(tag) methods.",
                    "answer_keywords": ["class", "def add", "def recall", "dict"],
                    "explanation": "Stateful reasoning is crucial.",
                },
                {
                    "prompt": "Sketch a function that emits explainability data for each tool call.",
                    "answer_keywords": ["def", "log", "reason"],
                    "explanation": "Explainability fosters trust.",
                },
                {
                    "prompt": "Implement a simple budget tracker that subtracts tokens and raises if below zero.",
                    "answer_keywords": ["class", "tokens", "if", "raise"],
                    "explanation": "Resource management is planning.",
                },
                {
                    "prompt": "Write code that pauses an agent by serializing its plan to JSON.",
                    "answer_keywords": ["json", "dumps", "plan", "state"],
                    "explanation": "Pause/resume ensures reliability.",
                },
            ],
            "planning",
            len(fill_blank) + len(true_false) + 1,
        )
        questions = (fill_blank + true_false + code_tasks)[:20]
        self._tracks[track_id] = Track(
            id=track_id,
            title="Agentic AI Systems",
            description="Plan, route, and orchestrate tool-using agents with safety and tone.",
            focus="agentic ai",
            difficulty="advanced",
            lessons=lessons,
            questions=questions,
            hero="Coordinate specialized AI mentors with guardrails and intent recognition.",
        )

    def _register_neural(self) -> None:
        track_id = "neural_networks"
        lessons = _lessons(
            track_id,
            [
                {
                    "title": "Linear Layers",
                    "summary": "Matrix multiplication + bias as the foundation.",
                    "body": "Refresh column vs. row conventions and why initialization matters.",
                    "example": """```python
z = W @ x + b
```""",
                    "lab_mode": "rnn",
                },
                {
                    "title": "Activation Functions",
                    "summary": "ReLU, GELU, SiLU, tanh and when to use them.",
                    "body": "Plot derivatives, examine saturation, and pick activations per layer.",
                    "example": """```python
relu = np.maximum(0, z)
```""",
                },
                {
                    "title": "Loss Landscapes",
                    "summary": "Visualize gradients, saddles, and plateaus.",
                    "body": "We use contour plots to reason about optimization difficulty.",
                    "example": """```python
loss = np.mean((pred - target) ** 2)
```""",
                },
                {
                    "title": "Backpropagation",
                    "summary": "Differentiate the network end-to-end.",
                    "body": "Derive gradients manually, then confirm with autograd.",
                    "example": """```python
grad_W = delta @ x.T
```""",
                },
                {
                    "title": "Optimization Algorithms",
                    "summary": "SGD, momentum, Adam, and schedulers.",
                    "body": "Simulate parameter updates on toy problems to build intuition.",
                    "example": """```python
m = beta1 * m + (1-beta1) * grad
v = beta2 * v + (1-beta2) * grad**2
```""",
                },
                {
                    "title": "Regularization",
                    "summary": "Dropout, L2, layer norm, and batch norm.",
                    "body": "Implement each technique and inspect training curves.",
                    "example": """```python
y = (x - mean) / np.sqrt(var + eps) * gamma + beta
```""",
                },
                {
                    "title": "Architectures",
                    "summary": "MLPs, CNNs, RNNs, and Transformers overview.",
                    "body": "Compare inductive biases and best uses.",
                    "example": """```python
y = self.attn(query, key, value) + residual
```""",
                },
                {
                    "title": "Attention Mechanics",
                    "summary": "Query/key/value math and visualization.",
                    "body": "Compute attention weights manually and interpret heatmaps.",
                    "example": """```python
weights = softmax((Q @ K.T) / sqrt(d_k))
```""",
                },
                {
                    "title": "Gradient Pathologies",
                    "summary": "Vanishing/exploding gradients and fixes.",
                    "body": "Use gradient clipping, skip connections, and proper init.",
                    "example": """```python
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```""",
                },
                {
                    "title": "Interpretability",
                    "summary": "Probing neurons, saliency, concept vectors.",
                    "body": "Implement simple probes over hidden states.",
                    "example": """```python
probe = Ridge().fit(hidden, labels)
```""",
                },
                {
                    "title": "Evaluation Metrics",
                    "summary": "Accuracy, F1, BLEU, calibration.",
                    "body": "Pick metrics that match user intent.",
                    "example": """```python
precision = tp / (tp + fp)
```""",
                },
                {
                    "title": "Deployment",
                    "summary": "Quantization, distillation, and monitoring.",
                    "body": "Discuss inference latency, memory, and fallback paths.",
                    "example": """```python
quantized = torch.quantization.convert(model)
```""",
                },
                {
                    "title": "Sequence Models",
                    "summary": "LSTMs vs. Transformers for MentoLab personalization.",
                    "body": "We examine how fingerprints leverage time-dependent patterns.",
                    "example": """```python
output, hidden = lstm(sequence)
```""",
                },
                {
                    "title": "Multimodal Learning",
                    "summary": "Merge text, vision, and telemetry signals.",
                    "body": "Design fusion heads to align different modalities.",
                    "example": """```python
concat = torch.cat([text_emb, chart_emb], dim=-1)
```""",
                },
                {
                    "title": "Ethics & Bias",
                    "summary": "Detect and mitigate bias in neural tutors.",
                    "body": "Audit data, measure fairness metrics, and log decisions.",
                    "example": """```python
if demographic_shift > threshold:
    trigger_bias_review()
```""",
                },
            ],
        )

        fill_blank = _fill_blank(
            track_id,
            [
                {
                    "prompt": "The derivative of ReLU is 1 for positive inputs and ___ otherwise.",
                    "answer": "0",
                    "explanation": "ReLU zeroes gradients below zero.",
                },
                {
                    "prompt": "In attention, queries multiply ___ before softmax.",
                    "answer": "keys",
                    "explanation": "QKᵀ defines compatibility.",
                },
                {
                    "prompt": "Weight decay is equivalent to ___ regularization.",
                    "answer": "l2",
                    "explanation": "L2 discourages large weights.",
                },
                {
                    "prompt": "The optimizer that keeps exponential moving averages of gradients is ___.",
                    "answer": "adam",
                    "explanation": "Adam tracks first and second moments.",
                },
                {
                    "prompt": "Layer normalization normalizes across the ___ dimension.",
                    "answer": "feature",
                    "explanation": "Unlike batch norm, it keeps batch dimension intact.",
                },
                {
                    "prompt": "Softmax outputs sum to ___.",
                    "answer": "1",
                    "explanation": "Softmax yields a probability distribution.",
                },
            ],
            "theory",
        )

        true_false = _true_false(
            track_id,
            [
                {
                    "prompt": "Dropout randomly zeros activations during training.",
                    "answer": True,
                    "explanation": "It discourages co-adaptation.",
                },
                {
                    "prompt": "Batch normalization cannot be used during inference.",
                    "answer": False,
                    "explanation": "Running statistics are used at inference time.",
                },
                {
                    "prompt": "Exploding gradients can be mitigated with gradient clipping.",
                    "answer": True,
                    "explanation": "Clip norms to avoid divergence.",
                },
                {
                    "prompt": "Transformers rely on recurrence to capture long dependencies.",
                    "answer": False,
                    "explanation": "They rely on attention, not recurrence.",
                },
                {
                    "prompt": "Quantization reduces model size by lowering precision.",
                    "answer": True,
                    "explanation": "INT8 weights shrink deployments.",
                },
                {
                    "prompt": "Calibration ensures predicted probabilities reflect reality.",
                    "answer": True,
                    "explanation": "A well-calibrated model's 70% predictions succeed ~70% of the time.",
                },
            ],
            "theory",
            len(fill_blank) + 1,
        )

        code_tasks = _code_tasks(
            track_id,
            [
                {
                    "prompt": "Write PyTorch code that builds a 2-layer feedforward network with ReLU.",
                    "answer_keywords": ["nn.Linear", "nn.ReLU", "Sequential"],
                    "explanation": "Demonstrates architecture fluency.",
                },
                {
                    "prompt": "Implement a forward pass that applies ReLU between linear layers for arbitrary weight dicts.",
                    "answer_keywords": ["for", "relu", "np.maximum"],
                    "explanation": "Checks manual inference ability.",
                },
                {
                    "prompt": "Clip gradients to norm 1.0 using torch utilities.",
                    "answer_keywords": ["clip_grad_norm", "parameters"],
                    "explanation": "Stability practice.",
                },
                {
                    "prompt": "Compute cosine similarity between two embedding tensors.",
                    "answer_keywords": ["torch.nn.functional.cosine_similarity"],
                    "explanation": "Used for fingerprint comparisons.",
                },
                {
                    "prompt": "Build a custom Dataset that yields (sequence, label) pairs.",
                    "answer_keywords": ["__len__", "__getitem__", "torch.utils.data.Dataset"],
                    "explanation": "Data competence is vital.",
                },
                {
                    "prompt": "Write code to log precision, recall, and F1 per epoch.",
                    "answer_keywords": ["precision", "recall", "f1", "print"],
                    "explanation": "Monitoring fosters trust.",
                },
                {
                    "prompt": "Implement layer normalization manually using numpy.",
                    "answer_keywords": ["mean", "var", "epsilon", "gamma", "beta"],
                    "explanation": "Solidifies understanding.",
                },
                {
                    "prompt": "Detect vanishing gradients by printing gradient norms for each layer.",
                    "answer_keywords": ["for", "param", "grad", "norm"],
                    "explanation": "Debug muscle memory.",
                },
            ],
            "theory",
            len(fill_blank) + len(true_false) + 1,
        )
        questions = (fill_blank + true_false + code_tasks)[:20]
        self._tracks[track_id] = Track(
            id=track_id,
            title="Neural Networks",
            description="Deep dive into architectures fueling the AI Mentor.",
            focus="neural networks",
            difficulty="advanced",
            lessons=lessons,
            questions=questions,
            hero="Map experiment fingerprints to personalized neural interventions.",
        )

    # -----------------------------------------------------------------------
    def lesson_question_map(self, track_id: str) -> Dict[str, List[Question]]:
        track = self.get(track_id)
        if not track:
            return {}
        mapping = {lesson.id: [] for lesson in track.lessons}
        if not mapping:
            return mapping
        for idx, question in enumerate(track.questions):
            lesson = track.lessons[idx % len(track.lessons)]
            mapping[lesson.id].append(question)
        return mapping

    def get_lesson(self, track_id: str, lesson_id: str) -> Lesson | None:
        track = self.get(track_id)
        if not track:
            return None
        return next((lesson for lesson in track.lessons if lesson.id == lesson_id), None)

    def question_for_lesson(self, track_id: str, lesson_id: str, index: int) -> Question | None:
        questions = self.lesson_question_map(track_id).get(lesson_id, [])
        if 0 <= index < len(questions):
            return questions[index]
        return None

    def _register_additional_paths(self) -> None:
        configs = self._additional_track_configs()
        for cfg in configs:
            lessons = _lessons(
                cfg["id"],
                self._lesson_entries(cfg["id"], cfg["lesson_topics"], cfg["context"], cfg["lab_mode"]),
            )
            question_bank = cfg["questions"]
            questions = (
                _fill_blank(cfg["id"], question_bank["fill_blank"], question_bank["skill"])
                + _true_false(cfg["id"], question_bank["true_false"], question_bank["skill"], 10)
                + _code_tasks(cfg["id"], question_bank["code"], question_bank["skill"], 16)
            )[:20]
            self._tracks[cfg["id"]] = Track(
                id=cfg["id"],
                title=cfg["title"],
                description=cfg["description"],
                focus=cfg["focus"],
                difficulty=cfg["difficulty"],
                lessons=lessons,
                questions=questions,
                hero=cfg["hero"],
            )

    def _init_skip_tests(self) -> None:
        for track in self._tracks.values():
            self._skip_tests[track.id] = self._skip_question_payload(track)

    def _skip_question_payload(self, track: Track) -> Dict:
        focus = track.focus.lower()
        title = track.title
        prompt = ""
        keywords: List[str] = []
        required: List[str] = []
        min_keywords = 2
        if "python" in track.id or "python" in focus:
            prompt = (
                "Write a Python function named `normalize_metrics(scores)` that takes a list of floats and returns a "
                "new list where each value is divided by the maximum. Explain why this helps stabilize experiments."
            )
            keywords = ["def", "return", "max", "list", "normalize"]
            required = ["python", "function"]
        elif "ai ethics" in focus or "ethics" in track.id:
            prompt = (
                "Explain how equalized odds and disparate impact differ when auditing AI systems. "
                "Mention at least one mitigation strategy from the lesson."
            )
            keywords = ["equalized odds", "disparate impact", "mitigation", "fairness", "bias"]
            required = ["ethics", "ai"]
        elif "reinforcement" in focus or "rl" in track.id:
            prompt = (
                "Describe how policy gradients and value functions interact in the track. "
                "Reference exploration strategy choices you learned."
            )
            keywords = ["policy", "value", "gradient", "exploration", "reward"]
            required = ["rl"]
        elif "data science" in focus:
            prompt = (
                "Summarize how you build a data quality report before modeling. "
                "Include at least one profiling metric and one visualization step."
            )
            keywords = ["profiling", "null counts", "visualization", "histogram", "summary"]
            required = ["data"]
        elif "neural" in focus:
            prompt = (
                "Explain the intuition behind gradients in your neural networks track. "
                "Mention regularization or normalization decisions you made."
            )
            keywords = ["gradient", "regularization", "normalization", "weights", "layers"]
            required = ["neural"]
        else:
            lesson = track.lessons[0] if track.lessons else None
            summary_blob = f"{lesson.summary} {track.description} {track.hero}" if lesson else track.description
            keywords = self._content_keywords(summary_blob, limit=6)
            prompt = (
                f"Summarize a key concept from '{title}' in your own words. Mention at least two of these ideas: "
                f"{', '.join(keywords)}."
            )
            required = [focus] if focus else []
        required = required or ([focus] if focus else [])
        min_keywords = 1 if keywords else 0
        return {
            "id": f"{track.id}-skip",
            "prompt": prompt,
            "keywords": keywords,
            "required_tokens": required,
            "min_keywords": min_keywords,
        }

    def skip_challenge(self, track_id: str) -> Dict | None:
        question = self._skip_tests.get(track_id)
        if not question:
            return None
        return {
            "id": question["id"],
            "prompt": question["prompt"],
            "type": "short_answer",
            "format": question.get("format") or "Explain core ideas in text",
        }

    def check_skip_answer(self, track_id: str, response: str | None) -> bool:
        question = self._skip_tests.get(track_id)
        if not question or response is None:
            return False
        normalized = response.strip().lower()
        missing_required = False
        for token in question.get("required_tokens", []):
            if not token:
                continue
            parts = [part.strip() for part in token.split()]
            if not any(part and part in normalized for part in parts):
                missing_required = True
                break
        keywords = question.get("keywords", [])
        if not keywords:
            return not missing_required
        min_keywords = question.get("min_keywords") or 1
        hits = sum(1 for kw in keywords if kw in normalized)
        if hits >= min_keywords:
            return True
        # allow longer explanations to pass even if keywords differ
        return not missing_required and len(response.split()) >= 20

    @staticmethod
    def _content_keywords(text: str, limit: int = 6) -> List[str]:
        if not text:
            return []
        cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
        tokens = [token for token in cleaned.split() if len(token) > 4]
        keywords: List[str] = []
        for token in tokens:
            if token not in keywords:
                keywords.append(token)
            if len(keywords) >= limit:
                break
        return keywords or tokens[:limit]

    def _lesson_entries(self, track_id: str, topics: List[str], context: str, lab_mode: str) -> List[Dict]:
        entries = []
        for topic in topics:
            entries.append(
                {
                    "title": topic,
                    "summary": f"Investigate {topic} inside the {context} route with guided notebooks and lab timers.",
                    "body": (
                        f"{topic} is presented as a narrative walkthrough that blends conceptual storytelling with Jupyter notebook experiments. "
                        f"Learners sketch metrics, tweak hyperparameters, and document findings in shared notebooks so the DRL planner understands how they reason. "
                        f"Each section highlights which levers deserve attention (learning rate, batch size, regularizers) and encourages reflection on why those tweaks matter for {context}."
                    ),
                    "example": f"```python\n# {topic}\nprint(\"Lab focus: \", \"{topic}\")\n```",
                    "lab_mode": lab_mode,
                }
            )
        return entries

    def _additional_track_configs(self) -> List[Dict]:
        return [
            # Replace the _additional_track_configs method return statement with this:

{
    "id": "cnn_vision",
    "title": "Convolutional Neural Networks",
    "description": "Master computer vision through convolutional architectures and image processing.",
    "focus": "computer vision",
    "difficulty": "intermediate",
    "hero": "Build vision models that recognize patterns in visual experimentation data.",
    "lab_mode": "neural",
    "context": "computer vision",
    "lesson_topics": [
        "Convolution Operations",
        "Pooling Layers",
        "Feature Maps",
        "Transfer Learning with ResNet",
        "Data Augmentation",
        "Object Detection Basics",
        "Image Segmentation",
        "Batch Normalization in CNNs",
        "Residual Connections",
        "Attention in Vision",
        "Multi-Scale Processing",
        "Edge Detection Filters",
        "Visualization Techniques",
        "Model Compression",
        "Real-Time Inference"
    ],
    "questions": {
        "skill": "theory",
        "fill_blank": [
            {
                "prompt": "A convolutional layer applies ___ across spatial dimensions.",
                "answer": "filters",
                "explanation": "Filters detect local patterns like edges and textures."
            },
            {
                "prompt": "Max pooling reduces spatial dimensions by selecting the ___ value in each region.",
                "answer": "maximum",
                "explanation": "Max pooling provides translation invariance."
            },
            {
                "prompt": "Transfer learning reuses weights from a model trained on ___.",
                "answer": "ImageNet",
                "explanation": "ImageNet pretraining provides strong visual features."
            },
            {
                "prompt": "Data augmentation artificially increases dataset size through ___.",
                "answer": "transformations",
                "explanation": "Random flips, crops, and rotations improve generalization."
            },
            {
                "prompt": "A ___ connection allows gradients to skip layers.",
                "answer": "residual",
                "explanation": "Skip connections prevent vanishing gradients in deep networks."
            },
            {
                "prompt": "The receptive field describes how much of the ___ each neuron sees.",
                "answer": "input",
                "explanation": "Deeper layers have larger receptive fields."
            }
        ],
        "true_false": [
            {
                "prompt": "CNNs are translation invariant due to weight sharing.",
                "answer": True,
                "explanation": "The same filters apply across all spatial locations."
            },
            {
                "prompt": "Pooling layers contain trainable parameters.",
                "answer": False,
                "explanation": "Pooling is a fixed downsampling operation."
            },
            {
                "prompt": "Deeper networks always perform better than shallow ones.",
                "answer": False,
                "explanation": "Overfitting and vanishing gradients can hurt deep networks."
            },
            {
                "prompt": "Batch normalization speeds up training convergence.",
                "answer": True,
                "explanation": "It stabilizes activations and allows higher learning rates."
            },
            {
                "prompt": "Object detection requires only classification, not localization.",
                "answer": False,
                "explanation": "Detection needs both class labels and bounding boxes."
            },
            {
                "prompt": "Attention mechanisms can improve CNN performance on fine-grained tasks.",
                "answer": True,
                "explanation": "Attention helps models focus on relevant spatial regions."
            }
        ],
        "code": [
            {
                "prompt": "Define a Conv2d layer with 64 filters, 3x3 kernel, and ReLU activation in PyTorch.",
                "answer_keywords": ["nn.Conv2d", "64", "kernel_size=3", "nn.ReLU"],
                "explanation": "Standard convolutional block definition."
            },
            {
                "prompt": "Implement a max pooling operation with 2x2 window.",
                "answer_keywords": ["nn.MaxPool2d", "kernel_size=2"],
                "explanation": "Downsampling reduces spatial dimensions by half."
            },
            {
                "prompt": "Write code to load a pretrained ResNet18 model and freeze its weights.",
                "answer_keywords": ["torchvision.models.resnet18", "pretrained=True", "requires_grad=False"],
                "explanation": "Transfer learning starts with frozen features."
            },
            {
                "prompt": "Create a data augmentation pipeline with random flips and rotations.",
                "answer_keywords": ["transforms.Compose", "RandomHorizontalFlip", "RandomRotation"],
                "explanation": "Augmentation improves robustness."
            },
            {
                "prompt": "Implement a residual block with skip connection.",
                "answer_keywords": ["def", "forward", "return", "x +"],
                "explanation": "Skip connections are identity mappings."
            },
            {
                "prompt": "Calculate the output size after a conv layer with padding=1, stride=2, kernel=3.",
                "answer_keywords": ["//", "2", "formula", "output"],
                "explanation": "Output = (input + 2*padding - kernel) // stride + 1."
            },
            {
                "prompt": "Write code to visualize feature maps from the first conv layer.",
                "answer_keywords": ["plt", "imshow", "detach", "numpy"],
                "explanation": "Visualization reveals what filters detect."
            },
            {
                "prompt": "Implement gradient-weighted class activation mapping (Grad-CAM) logic.",
                "answer_keywords": ["gradients", "activations", "weight", "heatmap"],
                "explanation": "Grad-CAM highlights important regions for predictions."
            }
        ]
    }
},
{
    "id": "rnn_sequences",
    "title": "Recurrent Neural Networks",
    "description": "Model sequential patterns in learner behavior with RNNs and LSTMs.",
    "focus": "sequence modeling",
    "difficulty": "intermediate",
    "hero": "Capture how learners explore concepts over time.",
    "lab_mode": "rnn",
    "context": "sequence modeling",
    "lesson_topics": [
        "Recurrent Connections",
        "Hidden State Dynamics",
        "Backpropagation Through Time",
        "Vanishing Gradient Problem",
        "LSTM Architecture",
        "GRU Units",
        "Bidirectional RNNs",
        "Sequence-to-Sequence Models",
        "Attention for RNNs",
        "Teacher Forcing",
        "Gradient Clipping",
        "Stateful vs Stateless",
        "Many-to-Many Architectures",
        "Time Series Forecasting",
        "Learner Trajectory Modeling"
    ],
    "questions": {
        "skill": "math",
        "fill_blank": [
            {
                "prompt": "RNNs maintain a ___ state that carries information across time steps.",
                "answer": "hidden",
                "explanation": "Hidden state acts as memory of past inputs."
            },
            {
                "prompt": "The ___ gate in LSTM controls what to forget from cell state.",
                "answer": "forget",
                "explanation": "Forget gates prevent irrelevant information from persisting."
            },
            {
                "prompt": "Bidirectional RNNs process sequences in both ___ directions.",
                "answer": "forward and backward",
                "explanation": "This captures future context as well as past."
            },
            {
                "prompt": "Teacher forcing feeds ___ outputs as next inputs during training.",
                "answer": "ground-truth",
                "explanation": "This speeds up training but can cause exposure bias."
            },
            {
                "prompt": "GRUs simplify LSTMs by using fewer ___.",
                "answer": "gates",
                "explanation": "GRUs merge forget and input gates into an update gate."
            },
            {
                "prompt": "Gradient clipping prevents ___ gradients during training.",
                "answer": "exploding",
                "explanation": "Clipping caps gradient norms to a maximum value."
            }
        ],
        "true_false": [
            {
                "prompt": "RNNs can process variable-length sequences.",
                "answer": True,
                "explanation": "The recurrent structure handles any sequence length."
            },
            {
                "prompt": "LSTMs completely solve the vanishing gradient problem.",
                "answer": False,
                "explanation": "LSTMs mitigate but don't eliminate the problem."
            },
            {
                "prompt": "Stateful RNNs reset hidden state between batches.",
                "answer": False,
                "explanation": "Stateful RNNs maintain state across batches."
            },
            {
                "prompt": "Attention mechanisms can replace recurrence entirely.",
                "answer": True,
                "explanation": "Transformers use only attention, no recurrence."
            },
            {
                "prompt": "Seq2seq models require encoder and decoder to have same architecture.",
                "answer": False,
                "explanation": "Encoder and decoder can differ in size and type."
            },
            {
                "prompt": "Backpropagation through time unfolds the RNN across timesteps.",
                "answer": True,
                "explanation": "BPTT treats the unrolled RNN as a deep feedforward network."
            }
        ],
        "code": [
            {
                "prompt": "Create an LSTM layer with 128 hidden units and 2 layers in PyTorch.",
                "answer_keywords": ["nn.LSTM", "hidden_size=128", "num_layers=2"],
                "explanation": "Multi-layer LSTMs stack recurrent layers."
            },
            {
                "prompt": "Implement a forward pass that processes a batch of sequences through an RNN.",
                "answer_keywords": ["def forward", "rnn", "hidden", "output"],
                "explanation": "RNNs return outputs and final hidden state."
            },
            {
                "prompt": "Write code to clip gradients to maximum norm of 1.0.",
                "answer_keywords": ["torch.nn.utils.clip_grad_norm_", "parameters", "1.0"],
                "explanation": "Gradient clipping stabilizes RNN training."
            },
            {
                "prompt": "Create a bidirectional GRU with 64 hidden units.",
                "answer_keywords": ["nn.GRU", "hidden_size=64", "bidirectional=True"],
                "explanation": "Bidirectional models see full context."
            },
            {
                "prompt": "Implement teacher forcing for a sequence-to-sequence model.",
                "answer_keywords": ["if", "random", "target", "output"],
                "explanation": "Teacher forcing uses ground truth with some probability."
            },
            {
                "prompt": "Pack a padded sequence to skip padding during RNN computation.",
                "answer_keywords": ["pack_padded_sequence", "lengths", "batch_first"],
                "explanation": "Packing improves efficiency and accuracy."
            },
            {
                "prompt": "Extract the final hidden state from a many-to-one RNN output.",
                "answer_keywords": ["output[:, -1, :]", "hidden", "last"],
                "explanation": "Final timestep contains aggregated sequence information."
            },
            {
                "prompt": "Visualize hidden state activations over time for a learner trajectory.",
                "answer_keywords": ["plt", "plot", "hidden", "timestep"],
                "explanation": "Visualization reveals learning patterns."
            }
        ]
    }
},
{
    "id": "gan_generative",
    "title": "Generative Adversarial Networks",
    "description": "Generate synthetic learning scenarios and augmented training data.",
    "focus": "generative models",
    "difficulty": "advanced",
    "hero": "Create diverse learning paths through adversarial training.",
    "lab_mode": "neural",
    "context": "generative modeling",
    "lesson_topics": [
        "Generator vs Discriminator",
        "Adversarial Training Loop",
        "Mode Collapse",
        "Nash Equilibrium",
        "Loss Functions for GANs",
        "Conditional GANs",
        "Style Transfer",
        "Progressive Growing",
        "Wasserstein GANs",
        "Spectral Normalization",
        "Latent Space Interpolation",
        "Evaluation Metrics (FID, IS)",
        "Training Stability",
        "Data Augmentation with GANs",
        "Ethical Considerations"
    ],
    "questions": {
        "skill": "theory",
        "fill_blank": [
            {
                "prompt": "The generator tries to fool the ___ into thinking fake samples are real.",
                "answer": "discriminator",
                "explanation": "GANs train through adversarial competition."
            },
            {
                "prompt": "Mode collapse occurs when the generator produces limited ___.",
                "answer": "diversity",
                "explanation": "The generator ignores parts of the data distribution."
            },
            {
                "prompt": "Conditional GANs take a ___ label as additional input.",
                "answer": "class",
                "explanation": "This allows controlled generation of specific types."
            },
            {
                "prompt": "Wasserstein distance provides a more stable ___ signal.",
                "answer": "gradient",
                "explanation": "WGAN uses Earth Mover's distance for smoother training."
            },
            {
                "prompt": "The ___ score measures quality and diversity of generated images.",
                "answer": "inception",
                "explanation": "IS uses a pretrained classifier to evaluate samples."
            },
            {
                "prompt": "Latent space ___ creates smooth transitions between generated samples.",
                "answer": "interpolation",
                "explanation": "Linear interpolation in z-space produces meaningful variations."
            }
        ],
        "true_false": [
            {
                "prompt": "GANs require labeled data for training.",
                "answer": False,
                "explanation": "Standard GANs are unsupervised (conditional GANs need labels)."
            },
            {
                "prompt": "The discriminator should always be stronger than the generator.",
                "answer": False,
                "explanation": "Balanced training is crucial; neither should dominate."
            },
            {
                "prompt": "GANs can generate new training examples for data augmentation.",
                "answer": True,
                "explanation": "Synthetic samples can improve downstream model performance."
            },
            {
                "prompt": "Mode collapse is easily detected through discriminator accuracy.",
                "answer": False,
                "explanation": "Mode collapse requires evaluating sample diversity, not just quality."
            },
            {
                "prompt": "Spectral normalization constrains discriminator weight magnitudes.",
                "answer": True,
                "explanation": "This stabilizes training by limiting Lipschitz constant."
            },
            {
                "prompt": "GANs have no ethical concerns around synthetic content.",
                "answer": False,
                "explanation": "Deepfakes and misinformation are serious ethical issues."
            }
        ],
        "code": [
            {
                "prompt": "Define a simple generator network that maps noise to images.",
                "answer_keywords": ["nn.Linear", "nn.ReLU", "tanh", "reshape"],
                "explanation": "Generators upsample from latent vectors to image space."
            },
            {
                "prompt": "Implement a discriminator that classifies real vs fake images.",
                "answer_keywords": ["nn.Linear", "nn.LeakyReLU", "sigmoid", "flatten"],
                "explanation": "Discriminators are binary classifiers."
            },
            {
                "prompt": "Write the adversarial loss computation for generator and discriminator.",
                "answer_keywords": ["BCELoss", "real_loss", "fake_loss", "log"],
                "explanation": "GAN loss balances fooling and detecting."
            },
            {
                "prompt": "Sample random noise vectors from a normal distribution for generator input.",
                "answer_keywords": ["torch.randn", "latent_dim", "batch_size"],
                "explanation": "Latent vectors drive generation diversity."
            },
            {
                "prompt": "Implement the training loop alternating between G and D updates.",
                "answer_keywords": ["for", "optimizer_d.step", "optimizer_g.step", "zero_grad"],
                "explanation": "Alternate updates maintain adversarial balance."
            },
            {
                "prompt": "Add spectral normalization to discriminator convolutional layers.",
                "answer_keywords": ["nn.utils.spectral_norm", "nn.Conv2d"],
                "explanation": "Spectral norm prevents discriminator from becoming too strong."
            },
            {
                "prompt": "Generate interpolated samples between two latent vectors.",
                "answer_keywords": ["alpha", "z1", "z2", "generator"],
                "explanation": "Interpolation shows smooth latent space structure."
            },
            {
                "prompt": "Calculate Frechet Inception Distance between real and generated distributions.",
                "answer_keywords": ["inception", "mean", "covariance", "sqrt"],
                "explanation": "FID measures distributional similarity in feature space."
            }
        ]
    }
},
{
    "id": "supervised_learning",
    "title": "Supervised Learning Fundamentals",
    "description": "Master classification and regression with labeled training data.",
    "focus": "supervised learning",
    "difficulty": "beginner",
    "hero": "Predict learner outcomes from labeled interaction histories.",
    "lab_mode": "python",
    "context": "supervised learning",
    "lesson_topics": [
        "Classification vs Regression",
        "Training and Test Sets",
        "Cross-Validation",
        "Decision Trees",
        "Random Forests",
        "Logistic Regression",
        "Support Vector Machines",
        "K-Nearest Neighbors",
        "Ensemble Methods",
        "Feature Engineering",
        "Overfitting and Underfitting",
        "Regularization Techniques",
        "Hyperparameter Tuning",
        "Model Evaluation Metrics",
        "Bias-Variance Tradeoff"
    ],
    "questions": {
        "skill": "code",
        "fill_blank": [
            {
                "prompt": "Classification predicts discrete ___ while regression predicts continuous values.",
                "answer": "labels",
                "explanation": "Classification assigns categories; regression estimates quantities."
            },
            {
                "prompt": "Cross-validation splits data into ___ folds to estimate generalization.",
                "answer": "k",
                "explanation": "K-fold CV trains on k-1 folds and validates on the remaining."
            },
            {
                "prompt": "Random forests reduce overfitting by averaging multiple ___.",
                "answer": "trees",
                "explanation": "Ensemble averaging improves generalization."
            },
            {
                "prompt": "L2 regularization adds a penalty proportional to the ___ of weights.",
                "answer": "square",
                "explanation": "Ridge regression penalizes large coefficients."
            },
            {
                "prompt": "The confusion matrix shows ___ positives, false positives, and other prediction types.",
                "answer": "true",
                "explanation": "Confusion matrices reveal classification errors."
            },
            {
                "prompt": "Grid search exhaustively tries all ___ combinations.",
                "answer": "hyperparameter",
                "explanation": "Grid search finds optimal parameter settings."
            }
        ],
        "true_false": [
            {
                "prompt": "Supervised learning requires labeled training examples.",
                "answer": True,
                "explanation": "Labels provide the supervision signal."
            },
            {
                "prompt": "Higher model complexity always improves test accuracy.",
                "answer": False,
                "explanation": "Excessive complexity causes overfitting."
            },
            {
                "prompt": "Decision trees can model non-linear relationships.",
                "answer": True,
                "explanation": "Trees partition feature space arbitrarily."
            },
            {
                "prompt": "SVMs only work for binary classification.",
                "answer": False,
                "explanation": "Multi-class SVMs use one-vs-rest or one-vs-one strategies."
            },
            {
                "prompt": "Feature engineering can improve model performance more than algorithm choice.",
                "answer": True,
                "explanation": "Good features often matter more than fancy algorithms."
            },
            {
                "prompt": "K-NN requires training a model before making predictions.",
                "answer": False,
                "explanation": "K-NN is a lazy learner that stores training data."
            }
        ],
        "code": [
            {
                "prompt": "Split data into 80% train and 20% test sets using sklearn.",
                "answer_keywords": ["train_test_split", "test_size=0.2", "random_state"],
                "explanation": "Standard train-test split for evaluation."
            },
            {
                "prompt": "Train a random forest classifier with 100 trees.",
                "answer_keywords": ["RandomForestClassifier", "n_estimators=100", "fit"],
                "explanation": "Random forests are robust ensemble models."
            },
            {
                "prompt": "Implement 5-fold cross-validation and report mean accuracy.",
                "answer_keywords": ["cross_val_score", "cv=5", "mean"],
                "explanation": "Cross-validation estimates out-of-sample performance."
            },
            {
                "prompt": "Create a confusion matrix for classification predictions.",
                "answer_keywords": ["confusion_matrix", "y_true", "y_pred"],
                "explanation": "Confusion matrices diagnose error patterns."
            },
            {
                "prompt": "Perform grid search over C and gamma for an SVM.",
                "answer_keywords": ["GridSearchCV", "param_grid", "best_params_"],
                "explanation": "Grid search optimizes hyperparameters systematically."
            },
            {
                "prompt": "Scale features to zero mean and unit variance.",
                "answer_keywords": ["StandardScaler", "fit_transform", "transform"],
                "explanation": "Scaling improves many algorithms' performance."
            },
            {
                "prompt": "Calculate precision, recall, and F1 score for a classifier.",
                "answer_keywords": ["precision_score", "recall_score", "f1_score"],
                "explanation": "These metrics handle class imbalance better than accuracy."
            },
            {
                "prompt": "Train a logistic regression model with L2 regularization.",
                "answer_keywords": ["LogisticRegression", "penalty='l2'", "C"],
                "explanation": "Logistic regression is a linear classification baseline."
            }
        ]
    }
},
{
    "id": "unsupervised_learning",
    "title": "Unsupervised Learning",
    "description": "Discover patterns and structure in unlabeled learner data.",
    "focus": "unsupervised learning",
    "difficulty": "intermediate",
    "hero": "Cluster learners by exploration style without explicit labels.",
    "lab_mode": "python",
    "context": "unsupervised learning",
    "lesson_topics": [
        "Clustering Algorithms",
        "K-Means Clustering",
        "Hierarchical Clustering",
        "DBSCAN",
        "Dimensionality Reduction",
        "Principal Component Analysis",
        "t-SNE Visualization",
        "UMAP",
        "Autoencoders",
        "Anomaly Detection",
        "Association Rules",
        "Gaussian Mixture Models",
        "Silhouette Score",
        "Elbow Method",
        "Learner Segmentation"
    ],
    "questions": {
        "skill": "math",
        "fill_blank": [
            {
                "prompt": "K-means assigns points to the nearest cluster ___.",
                "answer": "centroid",
                "explanation": "Centroids represent cluster centers."
            },
            {
                "prompt": "PCA finds directions of maximum ___ in the data.",
                "answer": "variance",
                "explanation": "Principal components capture most variation."
            },
            {
                "prompt": "DBSCAN identifies clusters as dense regions separated by ___.",
                "answer": "sparse",
                "explanation": "Density-based clustering handles arbitrary shapes."
            },
            {
                "prompt": "The ___ score measures how similar points are within clusters vs between clusters.",
                "answer": "silhouette",
                "explanation": "Higher silhouette scores indicate better clustering."
            },
            {
                "prompt": "Autoencoders learn a compressed ___ of input data.",
                "answer": "representation",
                "explanation": "The bottleneck layer forces dimensionality reduction."
            },
            {
                "prompt": "t-SNE preserves ___ structure during dimensionality reduction.",
                "answer": "local",
                "explanation": "t-SNE keeps nearby points together in low dimensions."
            }
        ],
        "true_false": [
            {
                "prompt": "Unsupervised learning requires labeled training data.",
                "answer": False,
                "explanation": "Unsupervised methods find patterns without labels."
            },
            {
                "prompt": "K-means always converges to the global optimum.",
                "answer": False,
                "explanation": "K-means finds local optima; initialization matters."
            },
            {
                "prompt": "PCA can reduce data to any number of dimensions.",
                "answer": True,
                "explanation": "You can keep as many principal components as desired."
            },
            {
                "prompt": "Hierarchical clustering requires specifying the number of clusters upfront.",
                "answer": False,
                "explanation": "You can cut the dendrogram at any level."
            },
            {
                "prompt": "Anomaly detection identifies unusual patterns in data.",
                "answer": True,
                "explanation": "Outliers differ significantly from normal samples."
            },
            {
                "prompt": "UMAP is slower than t-SNE for large datasets.",
                "answer": False,
                "explanation": "UMAP is generally faster and scales better."
            }
        ],
        "code": [
            {
                "prompt": "Cluster data into 5 groups using K-means.",
                "answer_keywords": ["KMeans", "n_clusters=5", "fit", "labels_"],
                "explanation": "K-means is the standard clustering baseline."
            },
            {
                "prompt": "Reduce dimensionality to 2D using PCA and plot the result.",
                "answer_keywords": ["PCA", "n_components=2", "fit_transform", "scatter"],
                "explanation": "PCA enables visualization of high-dimensional data."
            },
            {
                "prompt": "Apply DBSCAN with epsilon=0.5 and min_samples=5.",
                "answer_keywords": ["DBSCAN", "eps=0.5", "min_samples=5", "fit"],
                "explanation": "DBSCAN parameters control density thresholds."
            },
            {
                "prompt": "Compute silhouette scores for different numbers of clusters.",
                "answer_keywords": ["silhouette_score", "for", "range", "append"],
                "explanation": "Silhouette analysis helps choose optimal k."
            },
            {
                "prompt": "Create a dendrogram for hierarchical clustering results.",
                "answer_keywords": ["dendrogram", "linkage", "scipy"],
                "explanation": "Dendrograms visualize cluster hierarchies."
            },
            {
                "prompt": "Build an autoencoder with 128-32-128 architecture.",
                "answer_keywords": ["nn.Linear", "encoder", "decoder", "32"],
                "explanation": "Autoencoders compress then reconstruct inputs."
            },
            {
                "prompt": "Use t-SNE to visualize learner behavior in 2D space.",
                "answer_keywords": ["TSNE", "n_components=2", "fit_transform", "scatter"],
                "explanation": "t-SNE reveals behavior clusters visually."
            },
            {
                "prompt": "Detect anomalies using isolation forest algorithm.",
                "answer_keywords": ["IsolationForest", "fit", "predict", "contamination"],
                "explanation": "Isolation forests identify outliers efficiently."
            }
        ]
    }
},
{
    "id": "reinforcement_advanced",
    "title": "Advanced Reinforcement Learning",
    "description": "Deep RL, policy optimization, and multi-agent systems.",
    "focus": "deep reinforcement learning",
    "difficulty": "advanced",
    "hero": "Build sophisticated curriculum planners with deep RL.",
    "lab_mode": "drl",
    "context": "advanced RL",
    "lesson_topics": [
        "Deep Q-Networks (DQN)",
        "Double DQN",
        "Dueling DQN",
        "Proximal Policy Optimization",
        "Trust Region Policy Optimization",
        "Soft Actor-Critic",
        "Model-Based RL",
        "Inverse Reinforcement Learning",
        "Multi-Agent Coordination",
        "Curiosity-Driven Exploration",
        "Hindsight Experience Replay",
        "Meta-Reinforcement Learning",
        "Offline RL",
        "Safe RL",
        "Sim-to-Real Transfer"
    ],
    "questions": {
        "skill": "math",
        "fill_blank": [
            {
                "prompt": "DQN uses a ___ network to stabilize training.",
                "answer": "target",
                "explanation": "Target networks prevent moving target problems."
            },
            {
                "prompt": "PPO clips the policy update to prevent too ___ changes.",
                "answer": "large",
                "explanation": "Clipping maintains training stability."
            },
            {
                "prompt": "Model-based RL learns a ___ of environment dynamics.",
                "answer": "model",
                "explanation": "Dynamics models enable planning."
            },
            {
                "prompt": "Inverse RL infers the ___ function from demonstrations.",
                "answer": "reward",
                "explanation": "IRL recovers objectives from behavior."
            },
            {
                "prompt": "SAC maximizes both reward and policy ___.",
                "answer": "entropy",
                "explanation": "Entropy bonuses encourage exploration."
            },
            {
                "prompt": "Hindsight experience replay relabels ___ with achieved goals.",
                "answer": "transitions",
                "explanation": "HER learns from failures by reinterpreting goals."
            }
        ],
        "true_false": [
            {
                "prompt": "Double DQN addresses overestimation bias in Q-learning.",
                "answer": True,
                "explanation": "It decouples action selection from evaluation."
            },
            {
                "prompt": "PPO requires second-order derivatives for optimization.",
                "answer": False,
                "explanation": "PPO uses first-order methods with clipping."
            },
            {
                "prompt": "Model-based RL is always more sample-efficient than model-free.",
                "answer": False,
                "explanation": "Model errors can hurt performance."
            },
            {
                "prompt": "Multi-agent RL must handle non-stationary environments.",
                "answer": True,
                "explanation": "Other agents' policies change during training."
            },
            {
                "prompt": "Offline RL learns from a fixed dataset without environment interaction.",
                "answer": True,
                "explanation": "Offline RL uses logged data only."
            },
            {
                "prompt": "Safe RL ignores constraint satisfaction during training.",
                "answer": False,
                "explanation": "Safe RL explicitly enforces safety constraints."
            }
        ],
        "code": [
            {
                "prompt": "Implement DQN with experience replay and target network updates.",
                "answer_keywords": ["replay_buffer", "target_net", "soft_update", "Q"],
                "explanation": "DQN combines several stabilization techniques."
            },
            {
                "prompt": "Write the PPO clipped objective function.",
                "answer_keywords": ["ratio", "clip", "min", "advantage"],
                "explanation": "Clipping prevents destructive policy updates."
            },
            {
                "prompt": "Create a curiosity module that rewards state novelty.",
                "answer_keywords": ["forward_model", "prediction_error", "intrinsic_reward"],
                "explanation": "Curiosity drives exploration in sparse reward tasks."
            },
            {
                "prompt": "Implement soft update for target network parameters.",
                "answer_keywords": ["tau", "target_param", "local_param", "*(1-tau)"],
                "explanation": "Soft updates smooth target network evolution."
            },
            {
                "prompt": "Design a multi-agent communication protocol using message passing.",
                "answer_keywords": ["message", "broadcast", "attention", "aggregate"],
                "explanation": "Communication enables coordination."
            },
            {
                "prompt": "Add safety constraints using Lagrangian relaxation.",
                "answer_keywords": ["lambda", "constraint", "penalty", "dual"],
                "explanation": "Lagrangian methods balance reward and safety."
            },
            {
                "prompt": "Implement hindsight experience replay for goal-conditioned tasks.",
                "answer_keywords": ["achieved_goal", "relabel", "store", "her"],
                "explanation": "HER turns failures into learning opportunities."
            },
            {
                "prompt": "Train a world model to predict next states from actions.",
                "answer_keywords": ["dynamics", "predict", "loss", "rollout"],
                "explanation": "World models enable planning and imagination."
            }
        ]
    }
},
{
    "id": "data_analysis",
    "title": "Data Analysis & Exploration",
    "description": "Extract insights from learner interaction logs using pandas and statistics.",
    "focus": "data analysis",
    "difficulty": "beginner",
    "hero": "Analyze learner telemetry to discover behavior patterns.",
    "lab_mode": "python",
    "context": "data analysis",
    "lesson_topics": [
        "DataFrames and Series",
        "Reading CSV and JSON",
        "Filtering and Indexing",
        "Groupby Operations",
        "Aggregation Functions",
        "Handling Missing Data",
        "Merging and Joining",
        "Time Series Analysis",
        "String Operations",
        "Pivot Tables",
        "Rolling Windows",
        "Summary Statistics",
        "Correlation Analysis",
        "Data Cleaning",
        "Learner Cohort Analysis"
    ],
    "questions": {
        "skill": "code",
        "fill_blank": [
            {
                "prompt": "The pandas ___ allows you to select rows based on boolean conditions.",
                "answer": "loc",
                "explanation": "loc enables label-based indexing and filtering."
            },
            {
                "prompt": "Groupby splits data into groups, applies a function, and ___ results.",
                "answer": "combines",
                "explanation": "This is the split-apply-combine pattern."
            },
            {
                "prompt": "The ___ function computes the correlation matrix between columns.",
                "answer": "corr",
                "explanation": "Correlation reveals linear relationships."
            },
            {
                "prompt": "Use ___ to replace missing values with a specified value.",
                "answer": "fillna",
                "explanation": "fillna handles NaN values gracefully."
            },
            {
                "prompt": "A ___ join keeps all rows from both DataFrames.",
                "answer": "outer",
                "explanation": "Outer joins preserve all data with NaN where needed."
            },
            {
                "prompt": "Rolling windows compute statistics over ___ subsets of data.",
                "answer": "sliding",
                "explanation": "Rolling calculations capture trends over time."
            }
        ],
        "true_false": [
            {
                "prompt": "Pandas DataFrames can contain mixed data types.",
                "answer": True,
                "explanation": "Each column can have a different dtype."
            },
            {
                "prompt": "Groupby always requires aggregation functions.",
                "answer": False,
                "explanation": "You can also transform or filter groups."
            },
            {
                "prompt": "Pivot tables reshape data from long to wide format.",
                "answer": True,
                "explanation": "Pivoting reorganizes data for different perspectives."
            },
            {
                "prompt": "Time series data must be sorted by date.",
                "answer": True,
                "explanation": "Chronological order is essential for time series operations."
            },
            {
                "prompt": "Missing data always needs to be removed.",
                "answer": False,
                "explanation": "You can impute, forward-fill, or interpolate missing values."
            },
            {
                "prompt": "String operations vectorize across entire columns.",
                "answer": True,
                "explanation": "The .str accessor applies operations efficiently."
            }
        ],
        "code": [
            {
                "prompt": "Read a CSV file into a pandas DataFrame.",
                "answer_keywords": ["pd.read_csv", "filepath"],
                "explanation": "CSV is the most common data format."
            },
            {
                "prompt": "Filter rows where accuracy is greater than 0.8.",
                "answer_keywords": ["df[df['accuracy'] > 0.8]", "loc"],
                "explanation": "Boolean indexing selects subsets."
            },
            {
                "prompt": "Group learners by track and compute mean completion time.",
                "answer_keywords": ["groupby", "track", "mean", "completion_time"],
                "explanation": "Groupby enables cohort analysis."
            },
            {
                "prompt": "Create a pivot table showing average scores by learner and lesson.",
                "answer_keywords": ["pivot_table", "index", "columns", "values", "aggfunc"],
                "explanation": "Pivot tables summarize multidimensional data."
            },
            {
                "prompt": "Handle missing values by forward-filling from previous valid entries.",
                "answer_keywords": ["fillna", "method='ffill'", "forward"],
                "explanation": "Forward-fill propagates last known values."
            },
            {
                "prompt": "Merge two DataFrames on learner_id using an inner join.",
                "answer_keywords": ["merge", "on='learner_id'", "how='inner'"],
                "explanation": "Joins combine related datasets."
            },
            {
                "prompt": "Calculate a 7-day rolling average of daily active learners.",
                "answer_keywords": ["rolling", "window=7", "mean"],
                "explanation": "Rolling averages smooth noisy time series."
            },
            {
                "prompt": "Extract the hour from a datetime column and create a new column.",
                "answer_keywords": ["dt.hour", "apply", "lambda"],
                "explanation": "Datetime accessors parse temporal features."
            }
        ]
    }
},
{
    "id": "data_visualization",
    "title": "Data Visualization",
    "description": "Create compelling visual narratives from learner analytics.",
    "focus": "visualization",
    "difficulty": "beginner",
    "hero": "Visualize learning trajectories and experimentation patterns.",
    "lab_mode": "python",
    "context": "data visualization",
    "lesson_topics": [
        "Matplotlib Basics",
        "Seaborn Statistical Plots",
        "Line and Scatter Plots",
        "Histograms and Distributions",
        "Heatmaps",
        "Box and Violin Plots",
        "Subplots and Layouts",
        "Color Theory",
        "Interactive Plots with Plotly",
        "Time Series Visualization",
        "Correlation Matrices",
        "Annotation and Labels",
        "Style and Themes",
        "Saving Figures",
        "Dashboard Design"
    ],
    "questions": {
        "skill": "code",
        "fill_blank": [
            {
                "prompt": "The ___ function creates a figure and axes objects in matplotlib.",
                "answer": "subplots",
                "explanation": "subplots() provides fine control over plot layout."
            },
            {
                "prompt": "Seaborn's ___ plot shows the distribution of a variable.",
                "answer": "histplot",
                "explanation": "histplot creates histograms with KDE overlays."
            },
            {
                "prompt": "A ___ plot displays correlations as a colored grid.",
                "answer": "heatmap",
                "explanation": "Heatmaps reveal patterns in correlation matrices."
            },
            {
                "prompt": "Use ___ to add explanatory text directly on a plot.",
                "answer": "annotate",
                "explanation": "Annotations highlight important features."
            },
            {
                "prompt": "The ___ palette provides colorblind-friendly colors.",
                "answer": "colorblind",
                "explanation": "Accessible color schemes reach wider audiences."
            },
            {
                "prompt": "Plotly creates ___ visualizations that respond to user input.",
                "answer": "interactive",
                "explanation": "Interactivity enables exploration."
            }
        ],
        "true_false": [
            {
                "prompt": "Matplotlib can create 3D plots.",
                "answer": True,
                "explanation": "The mplot3d toolkit enables 3D visualizations."
            },
            {
                "prompt": "Seaborn is built on top of matplotlib.",
                "answer": True,
                "explanation": "Seaborn extends matplotlib with statistical graphics."
            },
            {
                "prompt": "Box plots show the full distribution of data points.",
                "answer": False,
                "explanation": "Box plots show quartiles; violin plots show full distributions."
            },
            {
                "prompt": "Subplots must all use the same scale.",
                "answer": False,
                "explanation": "Each subplot can have independent axes."
            },
            {
                "prompt": "Interactive plots cannot be exported to static images.",
                "answer": False,
                "explanation": "Plotly can export to PNG, SVG, and PDF."
            },
            {
                "prompt": "Good visualization reduces cognitive load.",
                "answer": True,
                "explanation": "Clarity helps viewers extract insights quickly."
            }
        ],
        "code": [
            {
                "prompt": "Create a line plot of learner progress over time.",
                "answer_keywords": ["plt.plot", "xlabel", "ylabel", "title"],
                "explanation": "Line plots show temporal trends."
            },
            {
                "prompt": "Make a scatter plot comparing two skill dimensions with color by track.",
                "answer_keywords": ["plt.scatter", "c=", "colorbar", "legend"],
                "explanation": "Scatter plots reveal multivariate relationships."
            },
            {
                "prompt": "Generate a heatmap of the correlation matrix using seaborn.",
                "answer_keywords": ["sns.heatmap", "df.corr()", "annot=True"],
                "explanation": "Heatmaps visualize correlation structure."
            },
            {
                "prompt": "Create a histogram with KDE overlay for accuracy scores.",
                "answer_keywords": ["sns.histplot", "kde=True", "bins"],
                "explanation": "KDE shows smooth probability density."
            },
            {
                "prompt": "Build a 2x2 subplot grid showing different metrics.",
                "answer_keywords": ["fig, axes = plt.subplots(2, 2)", "axes[0,0]"],
                "explanation": "Subplots enable comparison."
            },
            {
                "prompt": "Make an interactive time series plot with Plotly.",
                "answer_keywords": ["px.line", "plotly", "show"],
                "explanation": "Plotly Express simplifies interactive plotting."
            },
            {
                "prompt": "Create a box plot comparing completion times across tracks.",
                "answer_keywords": ["sns.boxplot", "x=", "y=", "data="],
                "explanation": "Box plots compare distributions across categories."
            },
            {
                "prompt": "Add vertical lines marking key milestones on a progress plot.",
                "answer_keywords": ["axvline", "linestyle", "label"],
                "explanation": "Reference lines provide context."
            }
        ]
    }
},
{
    "id": "statistics",
    "title": "Statistics for Data Science",
    "description": "Apply statistical methods to validate learner insights.",
    "focus": "statistics",
    "difficulty": "intermediate",
    "hero": "Test hypotheses about learning patterns with statistical rigor.",
    "lab_mode": "python",
    "context": "statistics",
    "lesson_topics": [
        "Descriptive Statistics",
        "Probability Distributions",
        "Hypothesis Testing",
        "T-Tests and ANOVA",
        "Chi-Square Tests",
        "Confidence Intervals",
        "P-Values and Significance",
        "Effect Size",
        "Multiple Testing Correction",
        "Bootstrapping",
        "Bayesian Inference",
        "A/B Testing",
        "Survival Analysis",
        "Power Analysis",
        "Experimental Design"
    ],
    "questions": {
        "skill": "math",
        "fill_blank": [
            {
                "prompt": "The ___ describes the center of a distribution and is sensitive to outliers.",
                "answer": "mean",
                "explanation": "Mean is the arithmetic average."
            },
            {
                "prompt": "A p-value less than 0.05 suggests we should ___ the null hypothesis.",
                "answer": "reject",
                "explanation": "Low p-values indicate statistical significance."
            },
            {
                "prompt": "The ___ interval provides a range of plausible values for a parameter.",
                "answer": "confidence",
                "explanation": "95% CIs capture the true parameter in 95% of samples."
            },
            {
                "prompt": "ANOVA tests whether ___ or more group means differ significantly.",
                "answer": "three",
                "explanation": "ANOVA generalizes t-tests to multiple groups."
            },
            {
                "prompt": "Bootstrapping estimates sampling distributions through ___.",
                "answer": "resampling",
                "explanation": "Bootstrap samples with replacement."
            },
            {
                "prompt": "Cohen's d measures ___ size between two groups.",
                "answer": "effect",
                "explanation": "Effect size quantifies practical significance."
            }
        ],
        "true_false": [
            {
                "prompt": "The median is more robust to outliers than the mean.",
                "answer": True,
                "explanation": "Median uses rank order, not actual values."
            },
            {
                "prompt": "A small p-value proves the alternative hypothesis is true.",
                "answer": False,
                "explanation": "We reject the null but don't prove the alternative."
            },
            {
                "prompt": "Confidence intervals account for sampling variability.",
                "answer": True,
                "explanation": "CIs quantify uncertainty in estimates."
            },
            {
                "prompt": "Multiple testing increases the risk of false positives.",
                "answer": True,
                "explanation": "Bonferroni and FDR corrections address this."
            },
            {
                "prompt": "Statistical significance always implies practical importance.",
                "answer": False,
                "explanation": "Large samples can detect trivial effects."
            },
            {
                "prompt": "Bayesian inference updates beliefs with new evidence.",
                "answer": True,
                "explanation": "Bayes' theorem combines priors and likelihoods."
            }
        ],
        "code": [
            {
                "prompt": "Perform a two-sample t-test comparing track completion times.",
                "answer_keywords": ["ttest_ind", "scipy.stats", "pvalue"],
                "explanation": "T-tests compare means between groups."
            },
            {
                "prompt": "Calculate 95% confidence interval for mean accuracy using bootstrap.",
                "answer_keywords": ["np.percentile", "resample", "[2.5, 97.5]"],
                "explanation": "Bootstrap CIs don't assume normality."
            },
            {
                "prompt": "Test if track choice and success are independent using chi-square.",
                "answer_keywords": ["chi2_contingency", "observed", "expected"],
                "explanation": "Chi-square tests categorical associations."
            },
            {
                "prompt": "Compute effect size (Cohen's d) for an intervention.",
                "answer_keywords": ["mean", "std", "pooled", "d ="],
                "explanation": "Effect size complements p-values."
            },
            {
                "prompt": "Apply Bonferroni correction for 10 hypothesis tests.",
                "answer_keywords": ["alpha", "/ 10", "0.05"],
                "explanation": "Bonferroni divides alpha by number of tests."
            },
            {
                "prompt": "Fit a normal distribution to learner score data and plot.",
                "answer_keywords": ["scipy.stats.norm", "fit", "pdf", "plot"],
                "explanation": "Distribution fitting models data generation."
            },
            {
                "prompt": "Perform ANOVA to compare means across five tracks.",
                "answer_keywords": ["f_oneway", "scipy.stats", "groups"],
                "explanation": "ANOVA tests multiple group differences."
            },
            {
                "prompt": "Calculate statistical power for detecting a medium effect size.",
                "answer_keywords": ["power", "effect_size", "alpha", "n"],
                "explanation": "Power analysis guides sample size decisions."
            }
        ]
    }
},
{
    "id": "ai_ethics",
    "title": "AI Ethics & Fairness",
    "description": "Build responsible AI systems that respect learner diversity and privacy.",
    "focus": "ethics",
    "difficulty": "intermediate",
    "hero": "Ensure the AI Mentor treats all learners equitably.",
    "lab_mode": "hybrid",
    "context": "AI ethics",
    "lesson_topics": [
        "Fairness Definitions",
        "Bias in Training Data",
        "Algorithmic Discrimination",
        "Privacy and Data Protection",
        "Differential Privacy",
        "Explainability and Transparency",
        "Informed Consent",
        "Right to be Forgotten",
        "Accountability Frameworks",
        "Social Impact Assessment",
        "Environmental Costs",
        "Human-in-the-Loop Design",
        "Stakeholder Engagement",
        "Regulation and Compliance",
        "Ethical Decision Making"
    ],
    "questions": {
        "skill": "theory",
        "fill_blank": [
            {
                "prompt": "Demographic ___ ensures equal error rates across protected groups.",
                "answer": "parity",
                "explanation": "Demographic parity requires equal outcomes."
            },
            {
                "prompt": "Historical bias in data reflects past ___ in society.",
                "answer": "discrimination",
                "explanation": "AI systems can perpetuate historical inequities."
            },
            {
                "prompt": "Differential privacy adds ___ to protect individual records.",
                "answer": "noise",
                "explanation": "Noise prevents exact reconstruction of personal data."
            },
            {
                "prompt": "The ___ principle requires AI decisions to be understandable to users.",
                "answer": "transparency",
                "explanation": "Transparency builds trust and enables accountability."
            },
            {
                "prompt": "GDPR grants users the right to ___ their personal data.",
                "answer": "delete",
                "explanation": "The right to be forgotten empowers users."
            },
            {
                "prompt": "Carbon emissions from training large models create ___ costs.",
                "answer": "environmental",
                "explanation": "AI's energy use has climate implications."
            }
        ],
        "true_false": [
            {
                "prompt": "Fairness and accuracy always align in ML systems.",
                "answer": False,
                "explanation": "There are often tradeoffs between fairness and performance."
            },
            {
                "prompt": "Removing protected attributes from data eliminates bias.",
                "answer": False,
                "explanation": "Proxy variables can still encode protected information."
            },
            {
                "prompt": "Explainable AI helps users understand model decisions.",
                "answer": True,
                "explanation": "Explanations enable informed consent and trust."
            },
            {
                "prompt": "Differential privacy guarantees zero privacy risk.",
                "answer": False,
                "explanation": "It provides probabilistic privacy guarantees with tunable risk."
            },
            {
                "prompt": "AI systems should involve affected communities in design.",
                "answer": True,
                "explanation": "Participatory design centers stakeholder needs."
            },
            {
                "prompt": "Ethics review is only needed for medical AI applications.",
                "answer": False,
                "explanation": "All AI systems with social impact merit ethical review."
            }
        ],
        "code": [
            {
                "prompt": "Compute demographic parity difference between two groups.",
                "answer_keywords": ["group_a", "group_b", "mean", "abs"],
                "explanation": "DPD measures outcome disparity."
            },
            {
                "prompt": "Add Laplacian noise for epsilon-differential privacy.",
                "answer_keywords": ["np.random.laplace", "scale", "sensitivity", "epsilon"],
                "explanation": "Laplace mechanism provides DP guarantees."
            },
            {
                "prompt": "Audit a model for disparate impact using the 80% rule.",
                "answer_keywords": ["selection_rate", "min", "max", "0.8"],
                "explanation": "The 80% rule detects adverse impact."
            },
            {
                "prompt": "Generate LIME explanations for individual predictions.",
                "answer_keywords": ["LimeTabularExplainer", "explain_instance", "features"],
                "explanation": "LIME provides local interpretability."
            },
            {
                "prompt": "Implement data anonymization by removing PII fields.",
                "answer_keywords": ["drop", "columns", "['name', 'email']"],
                "explanation": "Anonymization protects privacy but may not be sufficient."
            },
            {
                "prompt": "Calculate equal opportunity difference for a binary classifier.",
                "answer_keywords": ["TPR", "group", "difference", "y_true"],
                "explanation": "Equal opportunity requires equal true positive rates."
            },
            {
                "prompt": "Log all model decisions with timestamps for audit trails.",
                "answer_keywords": ["logger", "info", "timestamp", "prediction"],
                "explanation": "Logging enables accountability."
            },
            {
                "prompt": "Measure carbon footprint of model training using codecarbon.",
                "answer_keywords": ["EmissionsTracker", "start", "stop", "emissions"],
                "explanation": "Carbon tracking quantifies environmental impact."
            }
        ]
    }
},
{
    "id": "responsible_ai",
    "title": "Responsible AI Development",
    "description": "Implement safety, robustness, and alignment in AI systems.",
    "focus": "safety",
    "difficulty": "advanced",
    "hero": "Build AI mentors that are safe, robust, and aligned with learner values.",
    "lab_mode": "hybrid",
    "context": "AI safety",
    "lesson_topics": [
        "Reward Hacking Prevention",
        "Adversarial Robustness",
        "Out-of-Distribution Detection",
        "Model Uncertainty Quantification",
        "Red Teaming",
        "Safety Constraints",
        "Value Alignment",
        "Human Oversight Mechanisms",
        "Graceful Degradation",
        "Feedback Loops",
        "Continual Learning Safety",
        "Interpretability for Safety",
        "Testing and Validation",
        "Incident Response",
        "Long-term AI Safety"
    ],
    "questions": {
        "skill": "planning",
        "fill_blank": [
            {
                "prompt": "Reward hacking occurs when agents exploit ___ in the reward function.",
                "answer": "loopholes",
                "explanation": "Misspecified rewards lead to unintended behaviors."
            },
            {
                "prompt": "Adversarial examples are inputs designed to ___ the model.",
                "answer": "fool",
                "explanation": "Small perturbations can cause misclassifications."
            },
            {
                "prompt": "OOD detection identifies inputs that differ from the ___ distribution.",
                "answer": "training",
                "explanation": "Models may fail on unfamiliar inputs."
            },
            {
                "prompt": "Bayesian methods quantify model ___ in predictions.",
                "answer": "uncertainty",
                "explanation": "Uncertainty estimates guide safe decision-making."
            },
            {
                "prompt": "Red teaming probes systems for ___ and failure modes.",
                "answer": "vulnerabilities",
                "explanation": "Adversarial testing reveals weaknesses."
            },
            {
                "prompt": "Value alignment ensures AI goals match human ___.",
                "answer": "values",
                "explanation": "Aligned systems pursue intended objectives."
            }
        ],
        "true_false": [
            {
                "prompt": "All ML models are vulnerable to adversarial attacks.",
                "answer": True,
                "explanation": "Even robust models have adversarial examples."
            },
            {
                "prompt": "High confidence predictions are always correct.",
                "answer": False,
                "explanation": "Models can be confidently wrong, especially on OOD data."
            },
            {
                "prompt": "Safety constraints can reduce model performance.",
                "answer": True,
                "explanation": "Safety often trades off with capability."
            },
            {
                "prompt": "Human oversight is unnecessary once models are deployed.",
                "answer": False,
                "explanation": "Continuous monitoring detects drift and failures."
            },
            {
                "prompt": "Adversarial training improves robustness to perturbations.",
                "answer": True,
                "explanation": "Training on adversarial examples builds resistance."
            },
            {
                "prompt": "Value alignment is a solved problem in AI.",
                "answer": False,
                "explanation": "Alignment remains an active research challenge."
            }
        ],
        "code": [
            {
                "prompt": "Implement a safety wrapper that rejects predictions with low confidence.",
                "answer_keywords": ["if", "confidence", "threshold", "reject"],
                "explanation": "Confidence thresholds prevent overconfident errors."
            },
            {
                "prompt": "Generate adversarial examples using FGSM attack.",
                "answer_keywords": ["gradient", "sign", "epsilon", "perturb"],
                "explanation": "FGSM creates minimal perturbations to fool models."
            },
            {
                "prompt": "Detect out-of-distribution samples using Mahalanobis distance.",
                "answer_keywords": ["mahalanobis", "mean", "covariance", "threshold"],
                "explanation": "Statistical distance identifies anomalies."
            },
            {
                "prompt": "Use Monte Carlo dropout to estimate prediction uncertainty.",
                "answer_keywords": ["model.train", "dropout", "forward", "std"],
                "explanation": "Multiple forward passes with dropout approximate Bayesian inference."
            },
            {
                "prompt": "Add a penalty term to prevent reward hacking in RL.",
                "answer_keywords": ["reward", "penalty", "constraint", "violation"],
                "explanation": "Penalties discourage exploiting reward specification bugs."
            },
            {
                "prompt": "Implement a human-in-the-loop approval system for high-stakes decisions.",
                "answer_keywords": ["if", "risk_score", "request_human", "approval"],
                "explanation": "Human oversight ensures safety in critical applications."
            },
            {
                "prompt": "Log all safety constraint violations for post-hoc analysis.",
                "answer_keywords": ["logger", "warning", "constraint", "violation"],
                "explanation": "Logging enables safety audits."
            },
            {
                "prompt": "Test model robustness across distribution shifts in learner data.",
                "answer_keywords": ["for", "shift", "evaluate", "performance"],
                "explanation": "Robustness testing ensures reliability."
            }
        ]
    }
}
        ]

    def to_metadata(self) -> List[Dict]:
        return [
            {
                "id": track.id,
                "title": track.title,
                "description": track.description,
                "difficulty": track.difficulty,
                "focus": track.focus,
                "hero": track.hero,
                "lesson_count": len(track.lessons),
            }
            for track in self._tracks.values()
        ]

    def lesson_bundle(self, track_id: str) -> List[Dict]:
        track = self.get(track_id)
        if not track:
            return []
        bundle = []
        for index, lesson in enumerate(track.lessons):
            bundle.append(
                {
                    "id": lesson.id,
                    "title": lesson.title,
                    "summary": lesson.summary,
                    "body": lesson.body,
                    "example": lesson.example,
                    "lab_mode": lesson.lab_mode,
                    "order": index + 1,
                }
            )
        return bundle

    def question_bundle(self, track_id: str) -> List[Dict]:
        track = self.get(track_id)
        if not track:
            return []
        return [
            {
                "id": q.id,
                "type": q.type,
                "prompt": q.prompt,
                "options": q.options,
                "skill_tag": q.skill_tag,
            }
            for q in track.questions
        ]

    def find_question(self, track_id: str, question_id: str) -> Question | None:
        track = self.get(track_id)
        if not track:
            return None
        return next((q for q in track.questions if q.id == question_id), None)


DEFAULT_NEXT_TRACK_WEIGHTS = Path("ml/next_track_weights.json")


class NextTrackPredictor:
    """
    Lightweight ML-ish model that turns performance features into the next ideal track.
    """

    def __init__(self, library: TrackLibrary, weights_path: str | Path | None = None):
        self.library = library
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_NEXT_TRACK_WEIGHTS
        self._weights = {
            "python_basics": np.array([0.6, 0.3, 0.2, 0.1, 0.2]),
            "rl_basics": np.array([0.3, 0.7, 0.2, 0.2, 0.3]),
            "rag": np.array([0.4, 0.2, 0.8, 0.3, 0.3]),
            "agentic_ai": np.array([0.3, 0.2, 0.3, 0.8, 0.4]),
            "neural_networks": np.array([0.4, 0.6, 0.3, 0.3, 0.8]),
        }
        if self.weights_path.exists():
            self._load_weights()

    def suggest(self, current_track: str, metrics: Dict[str, float]) -> Dict:
        vector = self._metrics_vector(metrics)
        candidates = []
        for track_id, weight in self._weights.items():
            if track_id == current_track:
                continue
            score = float(np.dot(vector, weight))
            candidates.append((score, track_id))
        candidates.sort(reverse=True)
        top_track_id = candidates[0][1] if candidates else current_track
        track = self.library.get(top_track_id)
        heuristic_note = self._heuristic_note(current_track, metrics, top_track_id)
        return {
            "current_track": current_track,
            "suggested_track": top_track_id,
            "reason": heuristic_note,
            "track": {
                "id": track.id,
                "title": track.title,
                "focus": track.focus,
                "difficulty": track.difficulty,
                "description": track.description,
            },
        }

    def _heuristic_note(self, current: str, metrics: Dict[str, float], target: str) -> str:
        if current == "python_basics" and target == "rl_basics":
            return "Your math-heavy answers in the Python track show readiness for reinforcement learning."
        if current == "python_basics" and target == "rag":
            return "Clean code structure and retrieval answers suggest you should tackle RAG systems next."
        if current == "rl_basics" and target == "agentic_ai":
            return "Strong planning signals make you a good fit for agentic orchestration."
        if target == "neural_networks":
            return "Theory depth stands out, so it's time to dissect neural networks."
        return "Performance patterns indicate this is the best next challenge."

    def adaptive_update(self, metrics: Dict[str, float]) -> None:
        vector = self._metrics_vector(metrics)
        for key in self._weights:
            self._weights[key] = 0.9 * self._weights[key] + 0.1 * vector

    def save(self) -> None:
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        data = {key: weight.tolist() for key, weight in self._weights.items()}
        with open(self.weights_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    def _load_weights(self) -> None:
        try:
            with open(self.weights_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except json.JSONDecodeError:
            return
        for key, values in data.items():
            self._weights[key] = np.array(values, dtype=np.float32)

    @staticmethod
    def _metrics_vector(metrics: Dict[str, float]) -> np.ndarray:
        return np.array(
            [
                metrics.get("code_accuracy", 0.4),
                metrics.get("math_reasoning", 0.4),
                metrics.get("retrieval_reasoning", 0.4),
                metrics.get("planning", 0.4),
                metrics.get("theory_depth", 0.4),
            ],
            dtype=np.float32,
        )
