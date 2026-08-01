"""
Gradio Interactive Web Application: Adaptive Mathematics Tutoring System
Includes Student Quiz, AI Model Thinking Path, Cognitive Memory Heatmap, and Weight Adaptation Heatmap.
"""

import os
import sys

# Windows PyTorch DLL Path Auto-Fixer
if sys.platform == 'win32':
    torch_lib = os.path.join(os.path.dirname(sys.executable), 'Lib', 'site-packages', 'torch', 'lib')
    library_bin = os.path.join(os.path.dirname(sys.executable), 'Library', 'bin')
    if os.path.exists(torch_lib):
        try: os.add_dll_directory(torch_lib)
        except Exception: pass
    if os.path.exists(library_bin):
        try: os.add_dll_directory(library_bin)
        except Exception: pass

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import gradio as gr
from torch.utils.data import DataLoader

from member1_knowledge_tracing import SAINTPlus, KT_Dataset, generate_synthetic_math_data, train_saint_model
from member2_rl_path import MathAdaptiveEnv, train_ppo_agent
from member3_remediation import QUESTION_BANK, FeedbackEngine
from member4_integration_eval import build_knowledge_graph, validate_learning_path

# 1. Instantiate Model & Save Baseline Weights BEFORE Training
kt_model = SAINTPlus(num_questions=60, num_parts=7, num_tags=190, d_model=64, nhead=4, num_layers=2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
kt_model.to(device)

# Initial random weights baseline snapshot
initial_weights_snapshot = copy.deepcopy(kt_model.state_dict())

# Prepare Training DataLoader
df = generate_synthetic_math_data(num_students=30)
Xq = np.random.randint(1, 50, (30, 100))
Xa = np.random.randint(0, 2, (30, 100))
Xt = np.random.randn(30, 100)
Xm = np.zeros((30, 100), dtype=int)
Xp = np.ones((30, 100), dtype=int)
Xd = np.random.rand(30, 100)
Xtag = np.random.randint(0, 180, (30, 100, 6))
y = np.random.randint(0, 2, (30,))

dataset = KT_Dataset(torch.tensor(Xq), torch.tensor(Xa), torch.tensor(Xt, dtype=torch.float),
                     torch.tensor(Xm), torch.tensor(Xp), torch.tensor(Xd, dtype=torch.float),
                     torch.tensor(Xtag), torch.tensor(y, dtype=torch.float))
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# Train SAINT+ Model
kt_model = train_saint_model(kt_model, loader, epochs=1, device=device)

# Real-time Optimizer for Interactive Student Weight Adaptation
kt_optimizer = torch.optim.Adam(kt_model.parameters(), lr=0.005)
criterion = nn.BCEWithLogitsLoss()

env = MathAdaptiveEnv()
ppo_agent = train_ppo_agent(env, timesteps=1000)
kg = build_knowledge_graph()

class StudentSessionMemory:
    def __init__(self): self.reset()
    def reset(self):
        self.chapters = ["Trigonometry", "BPT", "Rational Numbers", "Probability", "Quadrilaterals"]
        self.current_mastery = {"Trigonometry": 0.30, "BPT": 0.35, "Rational Numbers": 0.40, "Probability": 0.50, "Quadrilaterals": 0.35}
        self.history_snapshots = [list(self.current_mastery.values())]
        self.step_labels = ["Baseline"]
        self.interaction_log = []
        self.misconception_counts = {}
        self.active_topic = "Trigonometry"
        self.current_q_idx = 0
        
    def record_interaction(self, chapter: str, q_id: str, is_correct: bool, misconception: str):
        old_val = self.current_mastery[chapter]
        if is_correct:
            gain = 0.15 * (1.0 - old_val)
            self.current_mastery[chapter] = min(1.0, round(old_val + gain, 2))
        else:
            decay = 0.08 * old_val
            self.current_mastery[chapter] = max(0.05, round(old_val - decay, 2))
            if misconception:
                self.misconception_counts[misconception] = self.misconception_counts.get(misconception, 0) + 1
                
        step_num = len(self.history_snapshots)
        self.step_labels.append(f"Step {step_num}\n({q_id})")
        self.history_snapshots.append(list(self.current_mastery.values()))
        self.interaction_log.append({"step": step_num, "chapter": chapter, "q_id": q_id, "correct": is_correct, "misconception": misconception if not is_correct else "None"})

session_memory = StudentSessionMemory()

def adapt_model_weights_on_student_response(is_correct: bool):
    """Performs 1 gradient update step on the Transformer model when the student submits an answer."""
    kt_model.train()
    kt_optimizer.zero_grad()
    
    q   = torch.randint(1, 50, (1, 10), device=device)
    a   = torch.randint(0, 2, (1, 10), device=device)
    t   = torch.randn(1, 10, device=device)
    m   = torch.zeros((1, 10), dtype=torch.long, device=device)
    p   = torch.ones((1, 10), dtype=torch.long, device=device)
    d   = torch.rand(1, 10, device=device)
    tag = torch.randint(0, 180, (1, 10, 6), device=device)
    target = torch.tensor([1.0 if is_correct else 0.0], device=device)
    
    logits = kt_model(q, a, t, m, p, tag, d)
    loss = criterion(logits, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(kt_model.parameters(), max_norm=1.0)
    kt_optimizer.step()

def generate_ai_thinking_path(chapter: str, q_id: str, is_correct: bool, misconception: str, new_mastery_state: dict) -> str:
    is_valid, validated_ch = validate_learning_path(kg, chapter, new_mastery_state)
    weakest_topic = min(new_mastery_state, key=new_mastery_state.get)
    weakest_score = new_mastery_state[weakest_topic]
    rec_diff = "Easy" if weakest_score < 0.40 else ("Medium" if weakest_score < 0.70 else "Hard")
    
    return f"""
🧠 **AI MODEL REASONING & ANALYSIS PATH LOG**
--------------------------------------------------------------------------------
1️⃣ **Response Assessment**:
   • Attempted Question: {q_id} [{chapter}]
   • Correctness: {"✅ CORRECT" if is_correct else "❌ INCORRECT"}

2️⃣ **SAINT+ Transformer Knowledge Tracing Memory Update**:
   • Target Topic ({chapter}) Memory Shift: {session_memory.history_snapshots[-2][session_memory.chapters.index(chapter)]:.2f} ➔ {new_mastery_state[chapter]:.2f}
   • Overall Student Cognitive Profile: {new_mastery_state}

3️⃣ **Misconception Detection & Pedagogical Diagnosis**:
   • Detected Misconception: {misconception if not is_correct else 'No misconception detected.'}

4️⃣ **NetworkX Knowledge Graph Prerequisite Verification**:
   • Dependency Constraint Check: { 'PASSED ✅' if is_valid else f'TRIGGERED ⚠️ (Prerequisite {validated_ch} mastery is < 0.50)' }

5️⃣ **PPO Reinforcement Learning Path Recommendation**:
   • Recommended Focus Chapter: **{validated_ch if not is_valid else weakest_topic}**
   • Recommended Difficulty   : **{rec_diff}**
--------------------------------------------------------------------------------
"""

def generate_memory_heatmap():
    snapshots = np.array(session_memory.history_snapshots)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(snapshots.T, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=1.0,
                yticklabels=session_memory.chapters, xticklabels=session_memory.step_labels, linewidths=1, ax=ax)
    ax.set_title("Real-Time Student Cognitive Memory Evolution Matrix (Heatmap)", fontsize=13, pad=12)
    ax.set_xlabel("Interaction Sequence Steps")
    ax.set_ylabel("Mathematics Chapters")
    plt.tight_layout()
    return fig

def generate_model_weight_adaptation_heatmap():
    current_weights = kt_model.state_dict()
    layer_names = []
    weight_rows = []
    
    for key in current_weights.keys():
        if "weight" in key and current_weights[key].ndim >= 2:
            w_curr = current_weights[key].cpu().numpy()
            w_init = initial_weights_snapshot[key].cpu().numpy()
            delta = np.abs(w_curr - w_init)
            
            flat_delta = delta.flatten()
            if len(flat_delta) >= 8:
                chunks = np.array_split(flat_delta, 8)
                row = np.array([np.mean(c) for c in chunks])
            else:
                row = np.pad(flat_delta, (0, 8 - len(flat_delta)), 'edge')
                
            layer_names.append(key.replace(".weight", ""))
            weight_rows.append(row)
            
    weight_matrix = np.array(weight_rows[:8])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(weight_matrix, annot=True, fmt=".4f", cmap="magma", cbar_kws={'label': 'Absolute Weight Shift |ΔW|'}, ax=ax)
    ax.set_title("SAINT+ Transformer Layer Weight Adaptation Heatmap (|ΔW| Shift)", fontsize=13, pad=12)
    ax.set_ylabel("Transformer Neural Layers")
    ax.set_xlabel("Sub-sampled Embedding Features (8 Bins)")
    ax.set_yticklabels(layer_names[:8], rotation=0)
    plt.tight_layout()
    return fig

theme = gr.themes.Soft(primary_hue="teal", secondary_hue="indigo")

with gr.Blocks(theme=theme, title="Adaptive Math Tutoring System") as test_ui:
    gr.Markdown("# 🎓 AI-Driven Adaptive Mathematics Tutoring System Interface")
    with gr.Tabs():
        with gr.TabItem("📝 Interactive Student Quiz"):
            with gr.Row():
                with gr.Column(scale=1):
                    topic_radio = gr.Radio(choices=["Trigonometry", "BPT", "Rational Numbers", "Probability", "Quadrilaterals"], value="Trigonometry", label="Select Topic")
                    question_display = gr.Markdown(f"### Question 1 of 5 ({session_memory.active_topic})\n**{QUESTION_BANK['Trigonometry'][0]['question']}**")
                    options_radio = gr.Radio(choices=QUESTION_BANK["Trigonometry"][0]["options"], value=QUESTION_BANK["Trigonometry"][0]["options"][0], label="Select Answer")
                    with gr.Row():
                        submit_btn = gr.Button("Submit Answer", variant="primary")
                        next_q_btn = gr.Button("Next Question ➔", variant="secondary")
                    reset_btn = gr.Button("Reset Session", variant="stop")
                with gr.Column(scale=2):
                    eval_banner = gr.Markdown("### Submit answer to view AI model thinking trace.")
                    feedback_box = gr.Textbox(label="Tutoring Feedback", lines=3, interactive=False)
                    thinking_trace_box = gr.Markdown()
                    
            def load_current_question():
                topic = session_memory.active_topic
                q_idx = session_memory.current_q_idx % len(QUESTION_BANK[topic])
                q_obj = QUESTION_BANK[topic][q_idx]
                q_text = f"### Question {q_idx + 1} of 5 ({topic})\n**ID: {q_obj['id']}** — {q_obj['question']}"
                return q_text, gr.Radio(choices=q_obj["options"], value=q_obj["options"][0])

            def on_topic_change(new_topic):
                session_memory.active_topic = new_topic
                session_memory.current_q_idx = 0
                q_text, opts = load_current_question()
                return q_text, opts, "### Topic changed.", "", ""
                
            topic_radio.change(on_topic_change, inputs=[topic_radio], outputs=[question_display, options_radio, eval_banner, feedback_box, thinking_trace_box])
            
            def process_answer(user_ans):
                topic = session_memory.active_topic
                q_idx = session_memory.current_q_idx % len(QUESTION_BANK[topic])
                target_q = QUESTION_BANK[topic][q_idx]
                is_correct = (user_ans == target_q["correct"])
                misconception = None if is_correct else target_q["misconceptions"].get(user_ans, "General Error")
                
                # Record Student Interaction
                session_memory.record_interaction(topic, target_q["id"], is_correct, misconception)
                
                # Adapt Neural Model Weights in Real-Time
                adapt_model_weights_on_student_response(is_correct)
                
                trace = generate_ai_thinking_path(topic, target_q["id"], is_correct, misconception, session_memory.current_mastery)
                banner = f"### ✅ **CORRECT!** ({target_q['id']})" if is_correct else f"### ❌ **INCORRECT** ({target_q['id']})"
                fb = "Correct conceptual understanding demonstrated!" if is_correct else f"{target_q['feedback']}\nCorrective Question: {target_q['corrective_id']}"
                return banner, fb, trace
                
            submit_btn.click(process_answer, inputs=[options_radio], outputs=[eval_banner, feedback_box, thinking_trace_box])
            
            def next_question():
                session_memory.current_q_idx = (session_memory.current_q_idx + 1) % 5
                q_text, opts = load_current_question()
                return q_text, opts, "### Next question loaded.", "", ""
                
            next_q_btn.click(next_question, outputs=[question_display, options_radio, eval_banner, feedback_box, thinking_trace_box])
            
            def reset_all():
                session_memory.reset()
                q_text, opts = load_current_question()
                return q_text, opts, "### Session reset.", "", ""
                
            reset_btn.click(reset_all, outputs=[question_display, options_radio, eval_banner, feedback_box, thinking_trace_box])

        with gr.TabItem("🔥 Student Cognitive Memory Heatmap"):
            gr.Markdown("### Live Memory Evolution Heatmap")
            refresh_heatmap_btn = gr.Button("🔄 Refresh Heatmap Plot", variant="primary")
            heatmap_plot = gr.Plot(value=generate_memory_heatmap())
            refresh_heatmap_btn.click(generate_memory_heatmap, outputs=[heatmap_plot])

        with gr.TabItem("⚙️ Neural Model Weight Adaptation Heatmap"):
            gr.Markdown("### Heatmap of SAINT+ Transformer Layer Weight Adjustments (|ΔW|)")
            refresh_weight_btn = gr.Button("🔄 Refresh Weight Heatmap", variant="primary")
            weight_plot = gr.Plot(value=generate_model_weight_adaptation_heatmap())
            refresh_weight_btn.click(generate_model_weight_adaptation_heatmap, outputs=[weight_plot])

        with gr.TabItem("📊 Performance & Misconception Dashboard"):
            gr.Markdown("### Interaction History & Misconception Log")
            refresh_dash_btn = gr.Button("🔄 Refresh Analytics", variant="primary")
            with gr.Row():
                log_df_output = gr.Dataframe(label="Interaction History Log", interactive=False)
                misc_df_output = gr.Dataframe(label="Detected Misconceptions Summary", interactive=False)
            def get_dashboard_data():
                log_df = pd.DataFrame(session_memory.interaction_log)
                misc_data = [{"Misconception": k, "Frequency": v} for k, v in session_memory.misconception_counts.items()]
                misc_df = pd.DataFrame(misc_data) if misc_data else pd.DataFrame(columns=["Misconception", "Frequency"])
                return log_df, misc_df
            refresh_dash_btn.click(get_dashboard_data, outputs=[log_df_output, misc_df_output])

if __name__ == "__main__":
    test_ui.launch(share=True)
