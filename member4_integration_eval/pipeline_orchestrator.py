"""
Member 4: Knowledge Graph, Evaluation & System Integration
Module: Full Workflow Integration Pipeline
"""

from member1_knowledge_tracing import SAINTPlusKT, get_student_knowledge_state
from member2_rl_path import MathAdaptiveEnv, PPO, recommend_next_step
from member3_remediation import QUESTION_BANK, FeedbackEngine
from .knowledge_graph import build_knowledge_graph, validate_learning_path

def run_pipeline(kt_model: SAINTPlusKT, ppo_agent: PPO, env: MathAdaptiveEnv, feedback_engine: FeedbackEngine):
    print("\n==================================================================")
    print("      INTEGRATED MATHEMATICS ADAPTIVE TUTORING WORKFLOW PIPELINE  ")
    print("==================================================================")
    
    # 1. Member 1 Output
    student_state = get_student_knowledge_state(kt_model)
    print("\n[Step 1] Member 1 — Student Knowledge State Analysis:")
    for topic, score in student_state.items():
        status = "🔴 Weak" if score < 0.50 else "🟢 Mastered"
        print(f"   • {topic:<20}: {score:.2f} [{status}]")
        
    # 2. Member 2 Output
    ch_idx, diff_idx = recommend_next_step(ppo_agent, env)
    chapters = ["Trigonometry", "BPT", "Rational Numbers", "Probability", "Quadrilaterals"]
    diff_map = {0: "Easy", 1: "Medium", 2: "Hard"}
    raw_chapter = chapters[ch_idx]
    raw_diff = diff_map[diff_idx]
    
    print(f"\n[Step 2] Member 2 — RL Recommended Target:")
    print(f"   • Proposed Chapter   : {raw_chapter}")
    print(f"   • Proposed Difficulty: {raw_diff}")
    
    # 3. Member 4 Knowledge Graph Validation
    kg = build_knowledge_graph()
    is_valid, validated_ch = validate_learning_path(kg, raw_chapter, student_state)
    if not is_valid:
        print(f"\n[Step 3] Member 4 — Knowledge Graph Constraint Triggered!")
        print(f"   ⚠️ Prerequisite '{validated_ch}' mastery is < 0.50. Redirecting!")
        final_ch, final_diff = validated_ch, "Easy"
    else:
        print(f"\n[Step 3] Member 4 — Knowledge Graph Validation Passed!")
        final_ch, final_diff = raw_chapter, raw_diff
        
    print(f"   🎯 Final Validated Target: {final_ch} ({final_diff})")
    
    # 4. Member 3 Question Recommendation & Feedback
    q_list = QUESTION_BANK.get(final_ch, [])
    active_q = q_list[0] if q_list else {"id": "N/A", "question": "N/A"}
    print(f"\n[Step 4] Member 3 — Recommended Question:")
    print(f"   • Question ID: {active_q['id']}")
    print(f"   • Text       : {active_q['question']}")
    
    return {
        "student_state": student_state,
        "recommended_chapter": final_ch,
        "recommended_difficulty": final_diff,
        "active_question": active_q
    }
