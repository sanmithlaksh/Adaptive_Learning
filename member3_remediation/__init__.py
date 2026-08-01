import json
import os

def load_question_bank():
    json_path = os.path.join(os.path.dirname(__file__), 'question_bank.json')
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

QUESTION_BANK = load_question_bank()

from .misconception_detector import MisconceptionDetector
from .feedback_engine import FeedbackEngine
