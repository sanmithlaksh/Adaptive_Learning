"""
Member 1: Transformer-Based Knowledge Tracing & Data Processing
Module: SAINT+ Transformer Architecture (Riiid Interaction Compatible)
"""

import torch
import torch.nn as nn

class SAINTPlus(nn.Module):
    """
    SAINT+ Transformer Model Architecture.
    Processes:
      - Encoder: Question ID (q), Part ID (p), Question Tags (tags), Positional Encodings
      - Decoder: Answer History (a), Elapsed Time (t), Missing Time Flag (m), Question Difficulty (d), Positional Encodings
    """
    def __init__(self, num_questions: int, num_parts: int, num_tags: int,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1, max_len: int = 100):
        super().__init__()
        self.d_model = d_model

        # ---- ENCODER EMBEDDINGS ----
        self.q_embed   = nn.Embedding(num_questions + 2, d_model, padding_idx=0)
        self.p_embed   = nn.Embedding(num_parts + 2,     d_model, padding_idx=0)
        self.tag_embed = nn.Embedding(num_tags + 2,      d_model, padding_idx=0)
        self.pos_enc_e = nn.Embedding(max_len,           d_model)

        # ---- DECODER EMBEDDINGS ----
        self.a_embed   = nn.Embedding(3, d_model, padding_idx=0)
        self.t_proj    = nn.Linear(1, d_model)
        self.m_proj    = nn.Linear(1, d_model)
        self.d_proj    = nn.Linear(1, d_model)
        self.pos_enc_d = nn.Embedding(max_len, d_model)

        # ---- TRANSFORMER ENCODER & DECODER ----
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dropout=dropout, batch_first=True,
                                                   norm_first=True)
        self.encoder  = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                                   dropout=dropout, batch_first=True,
                                                   norm_first=True)
        self.decoder  = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # ---- OUTPUT LAYER ----
        self.dropout      = nn.Dropout(dropout)
        self.output_layer = nn.Linear(d_model, 1)

        self._initialize_weights()

    def _initialize_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_causal_mask(self, seq_len: int, device: torch.device):
        return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

    def make_pad_mask(self, x: torch.Tensor):
        return (x == 0)

    def forward(self, q, a, t, m, p, tags, d):
        B, L = q.shape
        device = q.device
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)

        # ---- ENCODER ----
        q_emb   = self.q_embed(q)
        p_emb   = self.p_embed(p)
        tag_emb = self.tag_embed(tags).sum(dim=2) if tags.ndim == 3 else self.tag_embed(tags)
        pos_e   = self.pos_enc_e(positions)

        enc_input    = self.dropout(q_emb + p_emb + tag_emb + pos_e)
        enc_pad_mask = self.make_pad_mask(q)
        enc_out      = self.encoder(enc_input, src_key_padding_mask=enc_pad_mask)

        # ---- DECODER ----
        a_shifted = torch.zeros_like(a)
        a_shifted[:, 1:] = a[:, :-1]
        pad_mask_bool = (q == 0)
        a_shifted = (a_shifted + 1)
        a_shifted[pad_mask_bool] = 0

        a_emb = self.a_embed(a_shifted)

        # Input Projection Firewalls with Clamping
        t_emb = self.t_proj(torch.clamp(t.unsqueeze(-1).float(), -5, 5))
        m_emb = self.m_proj(torch.clamp(m.float().unsqueeze(-1), -1, 1))
        d_emb = self.d_proj(torch.clamp(d.unsqueeze(-1).float(), -5, 5))
        pos_d = self.pos_enc_d(positions)

        dec_input    = self.dropout(a_emb + t_emb + m_emb + d_emb + pos_d)
        dec_pad_mask = self.make_pad_mask(a_shifted)
        dec_caus     = self.make_causal_mask(L, device)

        dec_out = self.decoder(dec_input, enc_out, tgt_mask=dec_caus, tgt_key_padding_mask=dec_pad_mask)
        dec_out = torch.clamp(dec_out, -5, 5)
        logits  = self.output_layer(self.dropout(dec_out)).squeeze(-1)

        actual_lengths = (q != 0).sum(dim=1) - 1
        actual_lengths = torch.clamp(actual_lengths, min=0)

        final_logits = logits[torch.arange(q.size(0), device=device), actual_lengths]
        return final_logits
