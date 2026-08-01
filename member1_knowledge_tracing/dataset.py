"""
Member 1: Transformer-Based Knowledge Tracing & Data Processing
Module: Dataset Processing, Sequence Builder & PyTorch DataLoader
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from typing import Tuple, List, Dict

CHAPTERS = ["Trigonometry", "BPT", "Rational Numbers", "Probability", "Quadrilaterals"]
CHAPTER_TO_IDX = {ch: i for i, ch in enumerate(CHAPTERS)}
IDX_TO_CHAPTER = {i: ch for i, ch in enumerate(CHAPTERS)}

class KT_Dataset(Dataset):
    def __init__(self, Xq, Xa, Xt, Xm, Xp, Xd, Xtag, y):
        self.Xq, self.Xa, self.Xt = Xq, Xa, Xt
        self.Xm, self.Xp, self.Xd = Xm, Xp, Xd
        self.Xtag, self.y = Xtag, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (self.Xq[idx], self.Xa[idx], self.Xt[idx],
                self.Xm[idx], self.Xp[idx], self.Xd[idx],
                self.Xtag[idx], self.y[idx])

def prepare_sequences(df: pd.DataFrame, max_len: int = 15) -> List[Tuple]:
    """Converts student interaction logs into fixed-length sequence tensors."""
    sequences = []
    for user_id, group in df.groupby('user_id'):
        group = group.sort_values('timestamp')
        q, c, d, a, t = (
            group['question_id'].values,
            group['chapter_idx'].values if 'chapter_idx' in group else np.zeros(len(group), dtype=int),
            group['difficulty'].values,
            group['answered_correctly'].values,
            group['elapsed_time'].values if 'elapsed_time' in group else np.zeros(len(group), dtype=float)
        )
        for i in range(2, len(q) + 1):
            sub_q = q[max(0, i-max_len):i]
            sub_c = c[max(0, i-max_len):i]
            sub_d = d[max(0, i-max_len):i]
            sub_a = a[max(0, i-max_len):i]
            sub_t = t[max(0, i-max_len):i]
            
            target = sub_a[-1]
            pad_len = max_len - len(sub_q)
            
            q_pad = np.pad(sub_q, (pad_len, 0), 'constant', constant_values=0)
            c_pad = np.pad(sub_c, (pad_len, 0), 'constant', constant_values=0)
            d_pad = np.pad(sub_d, (pad_len, 0), 'constant', constant_values=0.0)
            a_pad = np.pad(sub_a[:-1], (pad_len + 1, 0), 'constant', constant_values=0)
            t_pad = np.pad(sub_t[:-1], (pad_len + 1, 0), 'constant', constant_values=0.0)
            
            sequences.append((q_pad, c_pad, d_pad, a_pad, t_pad, target))
    return sequences

def build_sequences(data: pd.DataFrame, tag2idx: Dict[int, int], max_tags: int = 6):
    seqs = []
    for user_id, user_df in data.groupby('user_id'):
        user_df = user_df.sort_values('timestamp')

        q = user_df['question_id'].values.astype(int) + 1
        a = user_df['answered_correctly'].values.astype(int)
        t = user_df['elapsed_norm'].values.astype(float) if 'elapsed_norm' in user_df else np.zeros(len(user_df))
        m = user_df['prior_question_elapsed_time'].isna().astype(int).values if 'prior_question_elapsed_time' in user_df else np.zeros(len(user_df), dtype=int)
        p = user_df['part'].values.astype(int) if 'part' in user_df else np.ones(len(user_df), dtype=int)
        d = user_df['difficulty'].values.astype(float)

        tags = []
        for tl in user_df['tag_list'].tolist():
            mapped  = [tag2idx.get(tag, 0) for tag in tl[:max_tags]]
            mapped += [0] * (max_tags - len(mapped))
            tags.append(mapped)
        tags = np.array(tags)

        if len(q) < 2:
            continue

        seqs.append((user_id, q, a, t, m, p, d, tags))
    return seqs

def create_samples(sequences, tail_histories=None, max_len: int = 100):
    X, y = [], []
    for idx, (user_id, q, a, t, m, p, d, tags) in enumerate(sequences):
        if tail_histories is not None and user_id in tail_histories:
            tq, ta, tt, tm, tp, td, ttags = tail_histories[user_id]
            q    = np.concatenate([tq, q])
            a    = np.concatenate([ta, a])
            t    = np.concatenate([tt, t])
            m    = np.concatenate([tm, m])
            p    = np.concatenate([tp, p])
            d    = np.concatenate([td, d])
            tags = np.concatenate([ttags, tags], axis=0)

        for i in range(1, len(q)):
            start = max(0, i - max_len)
            X.append((q[start:i], a[start:i], t[start:i],
                       m[start:i], p[start:i], d[start:i], tags[start:i]))
            y.append(a[i])
    return X, y

def pad_all(X, y, max_len=100, max_tags=6):
    Xq, Xa, Xt, Xm, Xp, Xd, Xtag, Y = [], [], [], [], [], [], [], []

    for (q, a, t, m, p, d, tags), target in zip(X, y):
        q    = q[-max_len:]
        a    = a[-max_len:]
        t    = t[-max_len:]
        m    = m[-max_len:]
        p    = p[-max_len:]
        d    = d[-max_len:]
        tags = tags[-max_len:]

        L = len(q)

        q_pad   = np.zeros(max_len, dtype=int)
        a_pad   = np.zeros(max_len, dtype=int)
        t_pad   = np.zeros(max_len, dtype=float)
        m_pad   = np.zeros(max_len, dtype=int)
        p_pad   = np.zeros(max_len, dtype=int)
        d_pad   = np.zeros(max_len, dtype=float)
        tag_pad = np.zeros((max_len, max_tags), dtype=int)

        q_pad[-L:]      = q
        a_pad[-L:]      = a
        t_pad[-L:]      = t
        m_pad[-L:]      = m
        p_pad[-L:]      = p
        d_pad[-L:]      = d
        tag_pad[-L:, :] = tags

        Xq.append(q_pad);    Xa.append(a_pad)
        Xt.append(t_pad);    Xm.append(m_pad)
        Xp.append(p_pad);    Xd.append(d_pad)
        Xtag.append(tag_pad); Y.append(target)

    return (np.array(Xq), np.array(Xa), np.array(Xt), np.array(Xm),
            np.array(Xp), np.array(Xd), np.array(Xtag), np.array(Y))

def generate_synthetic_math_data(num_students=100, max_seq_len=20):
    records = []
    for user_id in range(1, num_students + 1):
        user_ability = np.random.beta(2, 2)
        seq_len = np.random.randint(10, max_seq_len + 1)
        for t in range(seq_len):
            q_id = np.random.randint(1, 51)
            chapter_idx = (q_id - 1) % len(CHAPTERS)
            part = (chapter_idx % 7) + 1
            difficulty = np.random.choice([0.3, 0.5, 0.8])
            p_correct = 1.0 / (1.0 + np.exp(-(user_ability - difficulty) * 4))
            correct = 1 if np.random.rand() < p_correct else 0
            elapsed_time = float(np.random.randint(10, 90))
            tags_str = f"{q_id} {q_id + 5}"
            records.append({
                'user_id': user_id, 'timestamp': t, 'question_id': q_id,
                'chapter_idx': chapter_idx, 'part': part, 'difficulty': difficulty,
                'prior_question_elapsed_time': elapsed_time, 'elapsed_time': elapsed_time,
                'elapsed_norm': (elapsed_time - 40.0)/20.0,
                'answered_correctly': correct, 'tags': tags_str,
                'tag_list': [q_id, q_id + 5]
            })
    return pd.DataFrame(records)
