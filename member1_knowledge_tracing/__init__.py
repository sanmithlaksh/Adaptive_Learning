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

from .dataset import generate_synthetic_math_data, prepare_sequences, pad_all, build_sequences, create_samples, KT_Dataset, CHAPTERS, CHAPTER_TO_IDX, IDX_TO_CHAPTER
from .saint_plus import SAINTPlus
from .train_kt import train_saint_model, get_student_knowledge_state

