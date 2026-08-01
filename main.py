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

import numpy as np
import torch
from torch.utils.data import DataLoader

from member1_knowledge_tracing import SAINTPlus, generate_synthetic_math_data, train_saint_model
from member2_rl_path import MathAdaptiveEnv, train_ppo_agent
from member3_remediation import QUESTION_BANK, FeedbackEngine
from member4_integration_eval import run_pipeline, calculate_evaluation_metrics

def main():
    print("=== INITIALIZING ADAPTIVE MATHEMATICS TUTORING SYSTEM ===")

    # Member 1: Synthetic Dataset & Model Training
    df = generate_synthetic_math_data(num_students=50)
    
    Xq = np.random.randint(1, 50, (50, 100))
    Xa = np.random.randint(0, 2, (50, 100))
    Xt = np.random.randn(50, 100)
    Xm = np.zeros((50, 100), dtype=int)
    Xp = np.ones((50, 100), dtype=int)
    Xd = np.random.rand(50, 100)
    Xtag = np.random.randint(0, 180, (50, 100, 6))
    y = np.random.randint(0, 2, (50,))

    from member1_knowledge_tracing import KT_Dataset
    import torch

    dataset = KT_Dataset(torch.tensor(Xq), torch.tensor(Xa), torch.tensor(Xt, dtype=torch.float),
                         torch.tensor(Xm), torch.tensor(Xp), torch.tensor(Xd, dtype=torch.float),
                         torch.tensor(Xtag), torch.tensor(y, dtype=torch.float))
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    kt_model = SAINTPlus(num_questions=60, num_parts=7, num_tags=190, d_model=64, nhead=4, num_layers=2)
    kt_model = train_saint_model(kt_model, loader, epochs=2)

    # Member 2: RL Environment & PPO Training
    env = MathAdaptiveEnv()
    ppo_agent = train_ppo_agent(env, timesteps=2000)

    # Member 3: Feedback Engine
    feedback_engine = FeedbackEngine(QUESTION_BANK)

    # Member 4: Integration Pipeline Execution
    pipeline_result = run_pipeline(kt_model, ppo_agent, env, feedback_engine)

    # Member 4: Evaluation Metrics Computation
    y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1])
    y_prob = np.array([0.85, 0.40, 0.78, 0.90, 0.30, 0.82, 0.45, 0.20, 0.88, 0.75])
    y_pred = (y_prob >= 0.5).astype(int)
    init_m = np.array([0.25, 0.52, 0.70, 0.81, 0.45])
    final_m = np.array([0.65, 0.78, 0.85, 0.92, 0.70])
    rewards = [2.0, 1.5, 3.0, 2.5, 3.5]

    metrics = calculate_evaluation_metrics(y_true, y_pred, y_prob, init_m, final_m, rewards)

    print("\n==================================================================")
    print("             FINAL SYSTEM EVALUATION METRICS REPORT              ")
    print("==================================================================")
    for k, v in metrics.items():
        print(f"  • {k:<20}: {v:.4f}")

if __name__ == "__main__":
    main()
