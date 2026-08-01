"""
Member 3: Question Selection, Misconception Detection & Feedback System
Module: Human-like Feedback Template & Adaptive Remediation Engine
"""

from typing import Dict
from .misconception_detector import MisconceptionDetector

class FeedbackEngine:
    def __init__(self, question_bank: Dict):
        self.question_bank = question_bank
        self.detector = MisconceptionDetector(question_bank)
        
    def evaluate_and_generate_feedback(self, chapter: str, question_id: str, student_answer: str) -> Dict:
        questions = self.question_bank.get(chapter, [])
        target_q = next((q for q in questions if q["id"] == question_id), None)
        
        if not target_q:
            return {"error": "Question not found"}
            
        is_correct, misconception = self.detector.detect_misconception(chapter, question_id, student_answer)
        
        if is_correct:
            return {
                "correct": True,
                "misconception": None,
                "feedback": "Excellent job! You demonstrated correct conceptual understanding.",
                "corrective_id": None
            }
        else:
            return {
                "correct": False,
                "misconception": misconception,
                "feedback": f"That's not quite right.\nIt looks like you made an error: {misconception}\n\nTeacher Note: {target_q['feedback']}",
                "corrective_id": target_q.get("corrective_id")
            }
