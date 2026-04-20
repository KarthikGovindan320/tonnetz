"""
Training — ChordEstimationModel
=================================
Trains the Transformer + CRF chord model on annotated data.

Expected dataset format: list of dicts:
  {
    'features':    np.ndarray (T, feature_dim),
    'targets':     np.ndarray (T,) int chord indices,
    'key_roots':   np.ndarray (T,) int 0–11,
    'key_modes':   np.ndarray (T,) int 0=major 1=minor,
    'frame_times': List[float],
  }

Usage:
    trainer = ChordModelTrainer(model, config)
    trainer.train(train_dataset, val_dataset, epochs=50)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
from pathlib import Path
from typing import List, Optional, Dict
from tqdm import tqdm

from models.chord_model import ChordEstimationModel
from evaluation.metrics import ChordEvaluator
from configs.config import VOCAB_SIZE, NO_CHORD_IDX, IDX2CHORD

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ChordDataset(Dataset):
    """
    Wraps a list of annotated examples.
    Pads sequences to equal length within a batch via collate_fn.
    """

    def __init__(self, examples: List[dict], max_len: int = 2048):
        self.examples = examples
        self.max_len  = max_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        T  = len(ex['targets'])

        # Truncate if necessary
        if T > self.max_len:
            start = np.random.randint(0, T - self.max_len)
            sl    = slice(start, start + self.max_len)
        else:
            sl = slice(0, T)

        return {
            'features':  torch.from_numpy(ex['features'][sl]).float(),
            'targets':   torch.from_numpy(ex['targets'][sl]).long(),
            'key_roots': torch.from_numpy(ex['key_roots'][sl]).long(),
            'key_modes': torch.from_numpy(ex['key_modes'][sl]).long(),
            'length':    torch.tensor(min(T, self.max_len)),
        }


def collate_fn(batch: List[dict]) -> dict:
    """Pad variable-length sequences to the max length in the batch."""
    max_len    = max(b['length'].item() for b in batch)
    feat_dim   = batch[0]['features'].shape[-1]
    B          = len(batch)

    features   = torch.zeros(B, max_len, feat_dim)
    targets    = torch.full((B, max_len), NO_CHORD_IDX, dtype=torch.long)
    key_roots  = torch.zeros(B, max_len, dtype=torch.long)
    key_modes  = torch.zeros(B, max_len, dtype=torch.long)
    mask       = torch.ones(B, max_len, dtype=torch.bool)   # True = padding

    for i, b in enumerate(batch):
        L                 = b['length'].item()
        features[i, :L]   = b['features']
        targets[i, :L]    = b['targets']
        key_roots[i, :L]  = b['key_roots']
        key_modes[i, :L]  = b['key_modes']
        mask[i, :L]       = False   # valid positions = not masked

    return {
        'features':  features,
        'targets':   targets,
        'key_roots': key_roots,
        'key_modes': key_modes,
        'mask':      mask,
        'lengths':   torch.tensor([b['length'].item() for b in batch]),
    }


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ChordModelTrainer:

    def __init__(
        self,
        model:      ChordEstimationModel,
        config,
        device:     str = 'cpu',
        output_dir: str = './checkpoints',
    ):
        self.model      = model.to(device)
        self.config     = config
        self.device     = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.evaluator  = ChordEvaluator()

    def train(
        self,
        train_data: List[dict],
        val_data:   Optional[List[dict]] = None,
        epochs:     int  = 50,
        batch_size: int  = 16,
        lr:         float = 1e-4,
        weight_decay: float = 1e-2,
        warmup_steps: int = 500,
        patience:   int  = 8,
    ):
        train_ds = ChordDataset(train_data)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)

        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

        best_val_loss = float('inf')
        no_improve    = 0

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(train_dl, optimizer, warmup_steps, epoch)
            scheduler.step()

            log_msg = f"Epoch {epoch:03d} | Train loss: {train_loss:.4f}"

            if val_data:
                val_loss = self._val_epoch(val_data, batch_size)
                log_msg += f" | Val loss: {val_loss:.4f}"

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    no_improve    = 0
                    self._save_checkpoint(epoch, val_loss, 'best_model.pt')
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        logger.info("Early stopping at epoch %d", epoch)
                        break
            else:
                self._save_checkpoint(epoch, train_loss, f'model_ep{epoch:03d}.pt')

            logger.info(log_msg)

        logger.info("Training complete. Best val loss: %.4f", best_val_loss)

    def _train_epoch(self, dataloader, optimizer, warmup_steps, epoch) -> float:
        self.model.train()
        total_loss = 0.0
        step       = (epoch - 1) * len(dataloader)

        for batch in tqdm(dataloader, desc=f"Train epoch {epoch}", leave=False):
            # Warmup learning rate
            step += 1
            if step < warmup_steps:
                lr_scale = step / warmup_steps
                for pg in optimizer.param_groups:
                    pg['lr'] = pg['initial_lr'] * lr_scale if 'initial_lr' in pg else pg['lr']

            features   = batch['features'].to(self.device)
            targets    = batch['targets'].to(self.device)
            key_roots  = batch['key_roots'].to(self.device)
            key_modes  = batch['key_modes'].to(self.device)
            mask       = batch['mask'].to(self.device)

            optimizer.zero_grad()
            loss, loss_components = self.model.training_loss(
                features, targets, key_roots=key_roots, key_modes=key_modes, mask=mask
            )
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def _val_epoch(self, val_data: List[dict], batch_size: int) -> float:
        self.model.eval()
        val_ds = ChordDataset(val_data)
        val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        total_loss = 0.0

        with torch.no_grad():
            for batch in val_dl:
                features  = batch['features'].to(self.device)
                targets   = batch['targets'].to(self.device)
                key_roots = batch['key_roots'].to(self.device)
                key_modes = batch['key_modes'].to(self.device)
                mask      = batch['mask'].to(self.device)

                loss, _ = self.model.training_loss(
                    features, targets, key_roots=key_roots, key_modes=key_modes, mask=mask
                )
                total_loss += loss.item()

        return total_loss / len(val_dl)

    def _save_checkpoint(self, epoch: int, loss: float, filename: str):
        path = self.output_dir / filename
        torch.save({
            'epoch':      epoch,
            'loss':       loss,
            'state_dict': self.model.state_dict(),
            'model_config': self.model.config,
        }, path)
        logger.debug("Saved checkpoint: %s", path)

    @staticmethod
    def load_checkpoint(path: str, model: ChordEstimationModel, device: str = 'cpu'):
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
        logger.info("Loaded checkpoint from %s (epoch %d, loss %.4f)",
                    path, ckpt['epoch'], ckpt['loss'])
        return model
