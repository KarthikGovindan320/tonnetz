"""
Stage 3b — Chord Estimation Neural Model
=========================================
Key-conditioned Transformer encoder with:
  - Hierarchical output heads (root / quality / extension / bass)
  - CRF decoder for temporal consistency
  - Sinusoidal positional encoding

Architecture:
  Input features (148-dim)
      │
  Linear projection → d_model
      │
  Sinusoidal pos encoding
      │
  N × TransformerEncoderLayer
      │
  ┌───┴────┬────────┬──────────┐
 Root    Quality   Bass     No-chord
 head    head      head     gate
  (12)   (25)      (12)     (1)
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import (
    NO_CHORD_IDX,
    NUM_QUALITIES,
    NUM_ROOTS,
    VOCAB_SIZE,
)

# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 8192, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe     = torch.zeros(max_len, d_model)
        pos    = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div    = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Key conditioning module
# ---------------------------------------------------------------------------

class KeyConditioner(nn.Module):
    """
    Projects key information (root 0–11, mode 0/1) into a conditioning vector
    that is added to every frame's hidden representation.
    """
    def __init__(self, d_model: int, key_embed_dim: int = 32):
        super().__init__()
        self.root_embed = nn.Embedding(12, key_embed_dim)
        self.mode_embed = nn.Embedding(2,  key_embed_dim // 2)
        self.proj       = nn.Linear(key_embed_dim + key_embed_dim // 2, d_model)

    def forward(self, key_roots: torch.Tensor, key_modes: torch.Tensor) -> torch.Tensor:
        """
        key_roots : (batch, seq_len) LongTensor
        key_modes : (batch, seq_len) LongTensor  0=major 1=minor
        """
        r = self.root_embed(key_roots)   # (B, T, key_embed_dim)
        m = self.mode_embed(key_modes)   # (B, T, key_embed_dim//2)
        return self.proj(torch.cat([r, m], dim=-1))  # (B, T, d_model)


# ---------------------------------------------------------------------------
# Chord Transformer
# ---------------------------------------------------------------------------

class ChordTransformer(nn.Module):
    """
    Key-conditioned Transformer for chord sequence estimation.
    Outputs logits for hierarchical chord vocabulary.
    """

    def __init__(self, config):
        super().__init__()
        self.config   = config
        d_model       = config.hidden_dim
        self.d_model  = d_model

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(config.input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Positional encoding
        self.pos_enc = SinusoidalPositionalEncoding(d_model, dropout=config.dropout)

        # Key conditioning
        if config.use_key_conditioning:
            self.key_cond = KeyConditioner(d_model, config.key_embed_dim)
        else:
            self.key_cond = None

        # Transformer encoder (Pre-LN / norm_first=True for stability)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=config.num_heads,
            dim_feedforward=d_model * 4,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
            enable_nested_tensor=False,   # Pre-LN is incompatible with nested tensors
        )

        # Hierarchical output heads
        self.root_head    = nn.Linear(d_model, NUM_ROOTS)           # 12
        self.quality_head = nn.Linear(d_model, NUM_QUALITIES)       # 25
        self.bass_head    = nn.Linear(d_model, NUM_ROOTS + 1)       # 12 + "same as root"
        self.nochord_head = nn.Linear(d_model, 1)                   # no-chord gate

        # Flat head for CRF input (root × quality + N)
        self.flat_head = nn.Linear(d_model, VOCAB_SIZE)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        features:   torch.Tensor,          # (B, T, input_dim)
        key_roots:  Optional[torch.Tensor] = None,  # (B, T)
        key_modes:  Optional[torch.Tensor] = None,  # (B, T)
        src_key_padding_mask: Optional[torch.Tensor] = None,  # (B, T)
    ) -> dict:
        """
        Returns dict with:
          flat_logits    : (B, T, VOCAB_SIZE)  for CRF
          root_logits    : (B, T, 12)
          quality_logits : (B, T, 25)
          bass_logits    : (B, T, 13)
          nochord_logits : (B, T, 1)
          hidden         : (B, T, d_model)
        """
        x = self.input_proj(features)   # (B, T, d_model)
        x = self.pos_enc(x)

        # Add key conditioning if available
        if self.key_cond is not None and key_roots is not None:
            key_vec = self.key_cond(key_roots, key_modes)  # (B, T, d_model)
            x = x + key_vec

        hidden = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        return {
            'flat_logits':    self.flat_head(hidden),
            'root_logits':    self.root_head(hidden),
            'quality_logits': self.quality_head(hidden),
            'bass_logits':    self.bass_head(hidden),
            'nochord_logits': self.nochord_head(hidden),
            'hidden':         hidden,
        }


# ---------------------------------------------------------------------------
# CRF-based decoder
# ---------------------------------------------------------------------------

class ChordCRFDecoder(nn.Module):
    """
    Linear-chain CRF on top of Transformer logits.
    Learns chord transition scores, enforcing temporal consistency.
    """

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        # Transition matrix: [from_tag, to_tag]
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.1)
        # Start / end scores
        self.start_transitions = nn.Parameter(torch.randn(num_tags) * 0.1)
        self.end_transitions   = nn.Parameter(torch.randn(num_tags) * 0.1)

    def decode(self, emissions: torch.Tensor, mask: Optional[torch.Tensor] = None) -> List[List[int]]:
        """
        Viterbi decoding.

        Parameters
        ----------
        emissions : (batch, seq_len, num_tags)
        mask      : (batch, seq_len) bool, True = valid position

        Returns
        -------
        List of decoded tag sequences (one per batch item)
        """
        batch_size, seq_len, _ = emissions.shape
        if mask is None:
            mask = emissions.new_ones(batch_size, seq_len, dtype=torch.bool)

        # Viterbi forward pass
        viterbi_scores = emissions[:, 0] + self.start_transitions.unsqueeze(0)  # (B, T)
        backpointers   = []
        # Padded steps point each tag back to itself, so the backtrace passes through them unchanged.
        identity = torch.arange(self.num_tags, device=emissions.device).expand(batch_size, -1)

        for t in range(1, seq_len):
            # (B, cur_tags) = broadcast over prev tags
            # trans: (prev, cur) broadcast with (B, prev, 1)
            broadcast_scores = viterbi_scores.unsqueeze(2) + self.transitions.unsqueeze(0)
            best_scores, best_tags = broadcast_scores.max(dim=1)
            next_scores = best_scores + emissions[:, t]

            # Apply mask: if position is invalid, keep previous scores
            active = mask[:, t].unsqueeze(1)
            viterbi_scores = torch.where(active, next_scores, viterbi_scores)
            backpointers.append(torch.where(active, best_tags, identity))

        # End transitions
        viterbi_scores += self.end_transitions.unsqueeze(0)

        # Backtrace
        best_last_tags = viterbi_scores.argmax(dim=1)  # (B,)
        all_tags = []
        for b in range(batch_size):
            tags = [best_last_tags[b].item()]
            for bp in reversed(backpointers):
                tags.append(bp[b, tags[-1]].item())
            tags.reverse()
            all_tags.append(tags[: int(mask[b].sum())])

        return all_tags

    def neg_log_likelihood(
        self,
        emissions: torch.Tensor,
        tags:      torch.Tensor,
        mask:      Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Training loss."""
        if mask is None:
            mask = emissions.new_ones(tags.shape, dtype=torch.bool)
        return self._compute_score(emissions, tags, mask) - self._compute_normalizer(emissions, mask)

    def _compute_score(self, emissions, tags, mask):
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, seq_len):
            active = mask[:, t]
            score  += self.transitions[tags[:, t-1], tags[:, t]] * active
            score  += emissions[:, t].gather(1, tags[:, t:t+1]).squeeze(1) * active
        score += self.end_transitions[tags[:, -1]]
        return score.mean()

    def _compute_normalizer(self, emissions, mask):
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]
        for t in range(1, seq_len):
            broadcast = score.unsqueeze(2) + self.transitions.unsqueeze(0)
            next_score = torch.logsumexp(broadcast, dim=1) + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), next_score, score)
        score += self.end_transitions
        return torch.logsumexp(score, dim=1).mean()


# ---------------------------------------------------------------------------
# Full chord estimation model (Transformer + CRF)
# ---------------------------------------------------------------------------

class ChordEstimationModel(nn.Module):
    """
    End-to-end: features → chord labels.
    Combines ChordTransformer + ChordCRFDecoder.
    """

    def __init__(self, config):
        super().__init__()
        self.config      = config
        self.transformer = ChordTransformer(config)
        self.crf         = ChordCRFDecoder(VOCAB_SIZE)

    def forward(self, features, key_roots=None, key_modes=None, mask=None):
        out = self.transformer(features, key_roots=key_roots, key_modes=key_modes,
                               src_key_padding_mask=mask)
        return out

    def decode(
        self,
        features:   torch.Tensor,
        key_roots:  Optional[torch.Tensor] = None,
        key_modes:  Optional[torch.Tensor] = None,
    ) -> Tuple[List[List[int]], torch.Tensor]:
        """
        Full inference: features → Viterbi chord labels.

        Returns
        -------
        tag_sequences : List of integer tag sequences (batch)
        probabilities : (B, T, VOCAB_SIZE) softmax probabilities
        """
        with torch.no_grad():
            out  = self.forward(features, key_roots=key_roots, key_modes=key_modes)
            tags = self.crf.decode(out['flat_logits'])
            probs = F.softmax(out['flat_logits'], dim=-1)
        return tags, probs

    def training_loss(self, features, targets, key_roots=None, key_modes=None, mask=None):
        """
        Combined loss: CRF NLL + hierarchical auxiliary losses.
        """
        out = self.forward(features, key_roots=key_roots, key_modes=key_modes)

        # Primary CRF loss
        crf_loss = -self.crf.neg_log_likelihood(out['flat_logits'], targets)

        # Auxiliary: root classification
        root_targets = targets % NUM_ROOTS
        root_loss    = F.cross_entropy(
            out['root_logits'].view(-1, NUM_ROOTS),
            root_targets.view(-1),
            ignore_index=NO_CHORD_IDX % NUM_ROOTS
        )

        # Auxiliary: quality classification
        quality_targets = targets // NUM_ROOTS
        # Cap quality targets that exceed NUM_QUALITIES (no-chord case)
        quality_targets = quality_targets.clamp(0, NUM_QUALITIES - 1)
        quality_loss = F.cross_entropy(
            out['quality_logits'].view(-1, NUM_QUALITIES),
            quality_targets.view(-1)
        )

        # Auxiliary: no-chord gate
        no_chord_targets = (targets == NO_CHORD_IDX).float()
        nochord_loss = F.binary_cross_entropy_with_logits(
            out['nochord_logits'].squeeze(-1), no_chord_targets
        )

        total = crf_loss + 0.3 * root_loss + 0.2 * quality_loss + 0.1 * nochord_loss
        return total, {
            'crf':     crf_loss.item(),
            'root':    root_loss.item(),
            'quality': quality_loss.item(),
            'nochord': nochord_loss.item(),
        }
