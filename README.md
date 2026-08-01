# 🎓 Integrated AI-Driven Adaptive Mathematics Tutoring System

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![GitHub License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

An end-to-end, multi-agent AI system combining **Transformer Knowledge Tracing**, **Reinforcement Learning Path Progression**, **Misconception Detection & Tutoring Feedback**, and **Knowledge Graph Prerequisite Validation**.

---

## 🚀 Quickstart: How to Run in Google Colab

Open [Google Colab](https://colab.research.google.com/), create a new notebook, and run these **3 simple commands** in a single code cell:

```python
# 1. Clone this GitHub Repository
!git clone https://github.com/sanmithlaksh/Adaptive_Learning.git

# 2. Navigate to project folder & install requirements
%cd Adaptive_Learning
!pip install -r requirements.txt

# 3. Launch the Web Application with Live Heatmaps
!python app_gradio.py
```

> 💡 **What Happens:**
> - Automatically trains the SAINT+ Transformer & PPO Reinforcement Learning models.
> - Launches the interactive **Gradio Web Application** directly inside Colab.
> - Generates a public `https://xxxx.gradio.live` link to interact with the quiz, model thinking trace, live Student Cognitive Memory Heatmap, and Neural Model Weight Adaptation Heatmap!

---

## 📁 Directory Structure & Member Task Breakdown

```
Adaptive_Learning/
├── README.md                                 # Documentation & Colab Quickstart guide
├── requirements.txt                          # Project dependency specifications
├── main.py                                   # End-to-End Command-Line Pipeline Execution Script
├── app_gradio.py                             # Gradio Interactive Web UI & Heatmap Dashboard
│
├── member1_knowledge_tracing/                # Member 1 Contribution
│   ├── __init__.py
│   ├── dataset.py                            # Data preprocessing & interaction sequence builder
│   ├── saint_plus.py                         # SAINT+ Transformer Encoder-Decoder model
│   └── train_kt.py                           # Training loop & student topic mastery generator
│
├── member2_rl_path/                          # Member 2 Contribution
│   ├── __init__.py
│   ├── math_env.py                           # Gymnasium Adaptive Learning Environment (13-dim state)
│   └── ppo_agent.py                          # Stable-Baselines3 PPO Policy Agent Training
│
├── member3_remediation/                      # Member 3 Contribution
│   ├── __init__.py
│   ├── question_bank.json                    # 25 Math Questions (5/topic) with Misconception Maps
│   ├── misconception_detector.py             # Error classification & misconception matching logic
│   └── feedback_engine.py                    # Human-like tutoring response & follow-up generator
│
└── member4_integration_eval/                 # Member 4 Contribution
    ├── __init__.py
    ├── knowledge_graph.py                    # NetworkX Prerequisite Dependency Graph (DAG)
    ├── evaluator.py                          # 10 Evaluation Metrics (Accuracy, F1, MSE, Z-score, Gain)
    └── pipeline_orchestrator.py              # Full Member 1 ➔ 2 ➔ 4 ➔ 3 Workflow Pipeline
```

---

## 🛠️ Member Contributions & Responsibilities

### Member 1 — Transformer-Based Knowledge Tracing & Data Processing
* **Responsibilities**: Preprocess dataset, prepare interaction sequences, implement SAINT+ Transformer architecture, train model using BCE loss, output student confidence state.
* **Files**: `member1_knowledge_tracing/dataset.py`, `saint_plus.py`, `train_kt.py`

### Member 2 — Reinforcement Learning & Adaptive Learning Path
* **Responsibilities**: Define Gymnasium RL environment, integrate SAINT+ state vector, train PPO reinforcement learning agent, optimize next chapter and difficulty selection.
* **Files**: `member2_rl_path/math_env.py`, `ppo_agent.py`

### Member 3 — Question Selection, Misconception Detection & Feedback
* **Responsibilities**: Build categorized mathematics question bank (25 questions), map wrong answers to misconceptions, generate human-like tutoring feedback and corrective questions.
* **Files**: `member3_remediation/question_bank.json`, `misconception_detector.py`, `feedback_engine.py`

### Member 4 — Knowledge Graph, Evaluation & System Integration
* **Responsibilities**: Implement NetworkX topic dependency graph, integrate pipeline (Member 1 ➔ 2 ➔ 4 ➔ 3), calculate 10 evaluation metrics, visualize heatmaps and performance.
* **Files**: `member4_integration_eval/knowledge_graph.py`, `evaluator.py`, `pipeline_orchestrator.py`

---

## 💻 Local Execution Instructions

### 1. Run Command-Line Integrated Pipeline & Metrics Evaluation
```bash
python main.py
```

### 2. Launch Gradio Web Interface Locally
```bash
python app_gradio.py
```
Open your browser at `http://127.0.0.1:7860`.
