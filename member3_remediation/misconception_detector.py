"""
Member 3: Question Selection, Misconception Detection & Feedback System
Module: Misconception Detection Logic
"""

from typing import Dict, Optional, Tuple

class MisconceptionDetector:
    def __init__(self, question_bank: Dict):
        self.question_bank = question_bank
        
    def detect_misconception(self, chapter: str, question_id: str, student_answer: str) -> Tuple[bool, Optional[str]]:
        questions = self.question_bank.get(chapter, [])
        target_q = next((q for q in questions if q["id"] == question_id), None)
        
        if not target_q:
            return False, "Question ID Not Found"
            
        if student_answer == target_q["correct"]:
            return True, None
        else:
            misconception = target_q["misconceptions"].get(student_answer, "General Calculation / Reasoning Error")
            return False, misconception
