from __future__ import annotations

from copy import deepcopy
from typing import Dict, List


def _clone_questions(template: Dict) -> Dict:
    """Return a deep copy so each track owns its own prompts."""
    return {
        "skill": template["skill"],
        "fill_blank": [dict(item) for item in template["fill_blank"]],
        "true_false": [dict(item) for item in template["true_false"]],
        "code": [dict(item) for item in template["code"]],
    }


DEEP_LEARNING_QUESTIONS = {
    "skill": "code",
    "fill_blank": [
        {
            "prompt": "Gradient clipping prevents exploding values when norms exceed ___.",
            "answer": "threshold",
            "explanation": "Clip-by-norm uses a scalar threshold.",
        },
        {
            "prompt": "Curriculum schedulers often warm up the ___ rate before cosine decay.",
            "answer": "learning",
            "explanation": "Learning-rate warmups stabilize sequence models.",
        },
    ],
    "true_false": [
        {
            "prompt": "Teacher forcing injects ground-truth tokens during training.",
            "answer": True,
            "explanation": "It accelerates convergence when tuned well.",
        },
        {
            "prompt": "Notebook checkpoints should never include optimizer states.",
            "answer": False,
            "explanation": "Optimizer states are required for reproducibility.",
        },
    ],
    "code": [
        {
            "prompt": "Write a PyTorch training step that clips gradients at 1.0 and logs loss to a notebook scalar chart.",
            "answer_keywords": ["clip_grad_norm_", "loss.backward", "writer.add_scalar"],
            "explanation": "Hands-on gradient hygiene matters.",
        },
        {
            "prompt": "Show how to attach a cosine learning-rate scheduler to an Adam optimizer and record the schedule.",
            "answer_keywords": ["torch.optim.lr_scheduler.CosineAnnealingLR", "get_last_lr"],
            "explanation": "Schedulers feed the adaptive mentor signal.",
        },
    ],
}


NEURAL_NETWORK_QUESTIONS = {
    "skill": "theory",
    "fill_blank": [
        {
            "prompt": "LSTM cells maintain a ___ state to preserve long-term information.",
            "answer": "cell",
            "explanation": "The cell state solves vanishing gradients.",
        },
        {
            "prompt": "Kernel inspection notebooks typically rely on ___ visualizations.",
            "answer": "heatmap",
            "explanation": "Heatmaps highlight activation strength.",
        },
    ],
    "true_false": [
        {
            "prompt": "Bidirectional RNNs process sequences forward and backward.",
            "answer": True,
            "explanation": "They double the context window.",
        },
        {
            "prompt": "Even-sized kernels are invalid for convolutional networks.",
            "answer": False,
            "explanation": "Even kernels are valid though less common.",
        },
    ],
    "code": [
        {
            "prompt": "Instrument an LSTM to log hidden-state norms every five steps.",
            "answer_keywords": ["hidden", "norm", "step % 5"],
            "explanation": "Sequence telemetry feeds the mentor brain.",
        },
        {
            "prompt": "Plot Grad-CAM maps for two notebook samples and display side-by-side.",
            "answer_keywords": ["plt.subplot", "imshow", "cam"],
            "explanation": "Visual QA is core to this atelier.",
        },
    ],
}


MACHINE_LEARNING_QUESTIONS = {
    "skill": "code",
    "fill_blank": [
        {
            "prompt": "Cross-validation splits are orchestrated with sklearn.model_selection.___.",
            "answer": "kfold",
            "explanation": "KFold is a common sampler for notebook demos.",
        },
        {
            "prompt": "DBSCAN requires epsilon and minimum ___ parameters.",
            "answer": "samples",
            "explanation": "They define density thresholds.",
        },
    ],
    "true_false": [
        {
            "prompt": "Regularization helps mitigate overfitting in supervised tasks.",
            "answer": True,
            "explanation": "It constrains complexity.",
        },
        {
            "prompt": "Silhouette score measures cluster separation.",
            "answer": True,
            "explanation": "Higher is better.",
        },
    ],
    "code": [
        {
            "prompt": "Train a scikit-learn RandomForestClassifier and print classification_report.",
            "answer_keywords": ["RandomForestClassifier", "fit", "classification_report"],
            "explanation": "Baseline routines go into every supervised notebook.",
        },
        {
            "prompt": "Plot policy loss and value loss on the same Matplotlib axes every epoch.",
            "answer_keywords": ["plt.plot", "policy_loss", "value_loss"],
            "explanation": "Comparing curves reveals instability early.",
        },
    ],
}


DATA_SCIENCE_QUESTIONS = {
    "skill": "planning",
    "fill_blank": [
        {
            "prompt": "Pandas combines tables with the ___ function.",
            "answer": "merge",
            "explanation": "merge handles joins with clarity.",
        },
        {
            "prompt": "Notebook analysts document assumptions inside ___ cells for reviewers.",
            "answer": "markdown",
            "explanation": "Narrative context is critical.",
        },
    ],
    "true_false": [
        {
            "prompt": "Data profiling should include null counts and range checks.",
            "answer": True,
            "explanation": "Quality gates protect downstream models.",
        },
        {
            "prompt": "Color palettes should encode meaning, not decoration.",
            "answer": True,
            "explanation": "Intentional palettes reduce cognitive load.",
        },
    ],
    "code": [
        {
            "prompt": "Write a pandas pipeline that chains assign, query, and groupby statements.",
            "answer_keywords": ["assign", "query", "groupby"],
            "explanation": "Chained operations reflect analytic rigor.",
        },
        {
            "prompt": "Build an Altair chart that updates via a Jupyter widget slider.",
            "answer_keywords": ["alt.Chart", "interactive", "slider"],
            "explanation": "Interactive views expose thinking styles.",
        },
    ],
}


AI_ETHICS_QUESTIONS = {
    "skill": "theory",
    "fill_blank": [
        {
            "prompt": "Equalized odds requires equal ___ rates across groups.",
            "answer": "error",
            "explanation": "Both false positive and false negative rates.",
        },
        {
            "prompt": "Risk registers pair likelihood with ___ impact.",
            "answer": "business",
            "explanation": "Impact quantifies severity.",
        },
    ],
    "true_false": [
        {
            "prompt": "Threshold moving is a mitigation strategy for bias.",
            "answer": True,
            "explanation": "Different cutoffs can rebalance outcomes.",
        },
        {
            "prompt": "Governance templates never change once published.",
            "answer": False,
            "explanation": "They evolve with regulation.",
        },
    ],
    "code": [
        {
            "prompt": "Slice model predictions by sensitive features and report disparate impact.",
            "answer_keywords": ["groupby", "impact", "ratio"],
            "explanation": "Practical audits inform governance.",
        },
        {
            "prompt": "Generate a markdown compliance checklist from a JSON policy definition.",
            "answer_keywords": ["json.load", "template", "markdown"],
            "explanation": "Automation keeps policies actionable.",
        },
    ],
}


def _deep_learning_tracks() -> List[Dict]:
    return [
        {
            "id": "deep_learning_cnn_workbench",
            "title": "Deep Learning - CNN Workbench",
            "description": "Master convolutional vision models with notebook-guided labs and live hyperparameter sweeps.",
            "focus": "deep learning",
            "difficulty": "advanced",
            "lab_mode": "hybrid",
            "context": "the CNN workbench",
            "lesson_topics": [
                "Spatial Kernels",
                "Feature Hierarchies",
                "Transfer Learning in Notebooks",
                "Hyperparameter Dashboards",
            ],
            "hero": "Tinker with convolutional layers the same way you tweak lab equipment.",
        },
        {
            "id": "deep_learning_transformer_lab",
            "title": "Deep Learning - Transformer Lab",
            "description": "Explore attention blocks, prompt conditioning, and gradient hygiene for transformer-scale projects.",
            "focus": "deep learning",
            "difficulty": "advanced",
            "lab_mode": "hybrid",
            "context": "the transformer lab",
            "lesson_topics": [
                "Self-Attention Heatmaps",
                "Sequence-to-Sequence Planning",
                "Prompt Conditioning Strategies",
                "Notebook-based Evaluation",
            ],
            "hero": "Turn attention diagrams into actionable intuition.",
        },
        {
            "id": "deep_learning_sequence_foundry",
            "title": "Deep Learning - Sequence Foundry",
            "description": "Prototype hybrid CNN-RNN stacks, diagnose vanishing gradients, and design curriculum schedulers.",
            "focus": "deep learning",
            "difficulty": "advanced",
            "lab_mode": "hybrid",
            "context": "the sequence foundry",
            "lesson_topics": [
                "Gated Recurrent Units",
                "Seq2Seq Notebooks",
                "Curriculum Schedulers",
                "Sequence Evaluation Dashboards",
            ],
            "hero": "Fuse convolutions, recurrence, and reward shaping in one console.",
        },
    ]


def _neural_network_tracks() -> List[Dict]:
    return [
        {
            "id": "neural_networks_cnn_atelier",
            "title": "Neural Networks - CNN Atelier",
            "description": "Sketch convolution intuition, receptive fields, and batch visualization habits for neural architects.",
            "focus": "neural networks",
            "difficulty": "intermediate",
            "lab_mode": "studio",
            "context": "the CNN atelier",
            "lesson_topics": [
                "Receptive Field Mapping",
                "Feature Map Debugging",
                "Notebook Visualization Rituals",
            ],
            "hero": "Whiteboard kernels and instantly replay them in the notebook canvas.",
        },
        {
            "id": "neural_networks_rnn_foundry",
            "title": "Neural Networks - RNN Foundry",
            "description": "Tune gated cells, visualize activations, and study gradient health hands-on.",
            "focus": "neural networks",
            "difficulty": "intermediate",
            "lab_mode": "studio",
            "context": "the RNN foundry",
            "lesson_topics": [
                "GRU Gates",
                "Sequence Diagnostics",
                "Activation Drift Journals",
            ],
            "hero": "See how every timestep edits the learner fingerprint.",
        },
        {
            "id": "neural_networks_gan_studio",
            "title": "Neural Networks - GAN Studio",
            "description": "Stabilize GAN training, visualize latent codes, and share curated notebook galleries.",
            "focus": "neural networks",
            "difficulty": "advanced",
            "lab_mode": "hybrid",
            "context": "the GAN studio",
            "lesson_topics": [
                "Generator vs Discriminator Roles",
                "Latent Space Walkthroughs",
                "Training Stabilization Tricks",
            ],
            "hero": "Sketch adversarial showdowns with live notebook charts.",
        },
    ]


def _machine_learning_tracks() -> List[Dict]:
    return [
        {
            "id": "machine_learning_supervised_clinic",
            "title": "Machine Learning - Supervised Clinic",
            "description": "Compare classical learners, calibrate metrics, and document notebook experiments.",
            "focus": "machine learning",
            "difficulty": "intermediate",
            "lab_mode": "python",
            "context": "the supervised clinic",
            "lesson_topics": [
                "Feature Engineering Playbooks",
                "Model Selection Checklists",
                "Hyperparameter Tracking in Jupyter",
            ],
            "hero": "Coach models like patients—observe, diagnose, iterate.",
        },
        {
            "id": "machine_learning_unsupervised_lab",
            "title": "Machine Learning - Unsupervised Lab",
            "description": "Cluster patterns, compress embeddings, and narrate notebook findings for unlabeled data.",
            "focus": "machine learning",
            "difficulty": "intermediate",
            "lab_mode": "python",
            "context": "the unsupervised lab",
            "lesson_topics": [
                "Dimensionality Reduction",
                "Clustering Rituals",
                "Notebook Diagnostics",
            ],
            "hero": "Surface structure from mystery datasets.",
        },
        {
            "id": "machine_learning_reinforcement_field",
            "title": "Machine Learning - Reinforcement Field",
            "description": "Prototype reward functions, plot policy gradients, and compare exploration schedules.",
            "focus": "machine learning",
            "difficulty": "advanced",
            "lab_mode": "hybrid",
            "context": "the reinforcement field",
            "lesson_topics": [
                "Reward Sculpting",
                "Policy Diagnostics",
                "Exploration Dashboards",
            ],
            "hero": "See dopamine curves the moment you adjust rewards.",
        },
    ]


def _data_science_tracks() -> List[Dict]:
    return [
        {
            "id": "data_science_analysis_core",
            "title": "Data Science - Analysis Core",
            "description": "Build exploratory notebooks that clean, join, and narrate datasets with precision.",
            "focus": "data science",
            "difficulty": "beginner",
            "lab_mode": "notebook",
            "context": "the analysis core",
            "lesson_topics": [
                "Data Contracts",
                "Profiling Rituals",
                "Experiment Journals",
            ],
            "hero": "Every cell answers why the next experiment matters.",
        },
        {
            "id": "data_science_visualization_lab",
            "title": "Data Science - Visualization Lab",
            "description": "Wire dashboards, animate lab metrics, and teach storytelling through charts.",
            "focus": "data science",
            "difficulty": "intermediate",
            "lab_mode": "notebook",
            "context": "the visualization lab",
            "lesson_topics": [
                "Chart Taxonomy",
                "Interactive Widgets",
                "Experiment Storyboards",
            ],
            "hero": "Learners see their fingerprints animate in real time.",
        },
        {
            "id": "data_science_statistics_ops",
            "title": "Data Science - Statistics Ops",
            "description": "Stand up experimentation guardrails, compute interval estimates, and reason about uncertainty.",
            "focus": "data science",
            "difficulty": "advanced",
            "lab_mode": "notebook",
            "context": "statistics ops",
            "lesson_topics": [
                "Sampling Playbooks",
                "Bayesian vs Frequentist Notes",
                "Metric Stability Dashboards",
            ],
            "hero": "Quantify ambiguity before shipping AI labs.",
        },
    ]


def _ai_ethics_tracks() -> List[Dict]:
    return [
        {
            "id": "ai_ethics_bias_audits",
            "title": "AI Ethics - Bias Audits",
            "description": "Run fairness diagnostics, slice notebook results, and surface mitigating levers.",
            "focus": "ai ethics",
            "difficulty": "intermediate",
            "lab_mode": "studio",
            "context": "bias audit pods",
            "lesson_topics": [
                "Fairness Taxonomy",
                "Sensitive Feature Logging",
                "Mitigation Playbooks",
            ],
            "hero": "Audits plug straight into the DRL planner so it avoids biased paths.",
        },
        {
            "id": "ai_ethics_policy_lab",
            "title": "AI Ethics - Policy Lab",
            "description": "Translate responsible AI frameworks into engineering checklists and governance rituals.",
            "focus": "ai ethics",
            "difficulty": "intermediate",
            "lab_mode": "studio",
            "context": "policy lab",
            "lesson_topics": [
                "Risk Registers",
                "Incident Playbooks",
                "Alignment Narratives",
            ],
            "hero": "Bridge legal, research, and engineering teams through shared notebooks.",
        },
        {
            "id": "ai_ethics_alignment_sim",
            "title": "AI Ethics - Alignment Simulations",
            "description": "Prototype sandbox scenarios to test how agents behave under governance constraints.",
            "focus": "ai ethics",
            "difficulty": "advanced",
            "lab_mode": "hybrid",
            "context": "alignment simulations",
            "lesson_topics": [
                "Scenario Modeling",
                "Incident Timelines",
                "Governance Telemetry",
            ],
            "hero": "Stress-test policies with reinforcement-style experiments.",
        },
    ]


def _build_configs() -> List[Dict]:
    configs: List[Dict] = []
    for factory, template in [
        (_deep_learning_tracks, DEEP_LEARNING_QUESTIONS),
        (_neural_network_tracks, NEURAL_NETWORK_QUESTIONS),
        (_machine_learning_tracks, MACHINE_LEARNING_QUESTIONS),
        (_data_science_tracks, DATA_SCIENCE_QUESTIONS),
        (_ai_ethics_tracks, AI_ETHICS_QUESTIONS),
    ]:
        for track in factory():
            config = deepcopy(track)
            config["questions"] = _clone_questions(template)
            configs.append(config)
    return configs


ADDITIONAL_TRACK_CONFIGS = _build_configs()
