import math
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score

from src.attention.tea_gru import SelfAttentionPooling, TEAGRUModel
from src.utils.logger import setup_logger

logger = setup_logger("DL_Models")


def set_reproducible_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularMLP(nn.Module):
    """Regularized Tabular MLP with BatchNorm, SiLU, and Dropout."""

    def __init__(self, input_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionLSTMModel(nn.Module):
    """Bidirectional/Unidirectional LSTM with Self-Attention temporal pooling."""

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 48,
        num_layers: int = 2,
        dropout: float = 0.25,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.num_directions = 2 if bidirectional else 1
        eff_dim = hidden_dim * self.num_directions
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.attention = SelfAttentionPooling(hidden_dim=eff_dim, attention_dim=32)
        self.classifier = nn.Sequential(
            nn.Linear(eff_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor):
        h_seq, _ = self.lstm(x)
        embedding, attn_weights = self.attention(h_seq)
        logits = self.classifier(embedding)
        return logits, embedding, attn_weights


class CompactTemporalTransformer(nn.Module):
    """Compact Transformer Encoder over 12-week student trajectories."""

    def __init__(
        self,
        input_dim: int = 6,
        seq_len: int = 12,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 1,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attention = SelfAttentionPooling(hidden_dim=d_model, attention_dim=16)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor):
        h = self.input_proj(x) + self.pos_emb[:, : x.size(1), :]
        h_seq = self.encoder(h)
        embedding, attn_weights = self.attention(h_seq)
        logits = self.classifier(embedding)
        return logits, embedding, attn_weights


def fit_predict_tabular_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_eval: np.ndarray,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
):
    """Trains TabularMLP with pos_weight, early stopping on PR-AUC, and returns (val_probs, eval_probs, model)."""
    set_reproducible_seed(seed)
    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    model = TabularMLP(input_dim=X_tr.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(X_tr) > batch_size,
    )

    best_score = -1.0
    best_state = None
    patience_cnt = 0

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            v_probs = torch.sigmoid(model(X_val_t)).numpy().flatten()
        score = float(average_precision_score(y_val, v_probs)) if len(np.unique(y_val)) > 1 else 0.5
        scheduler.step(score)
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= 10:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t)).numpy().flatten()
        eval_probs = torch.sigmoid(model(torch.tensor(X_eval, dtype=torch.float32))).numpy().flatten()
    return val_probs, eval_probs, model


def standardize_sequences_fold(X_seq_tr: np.ndarray, *others: np.ndarray):
    """Standardizes 3D [N, T, F] sequence tensors using training-fold channel mean/std only."""
    n_features = X_seq_tr.shape[2]
    means = np.zeros(n_features, dtype=np.float32)
    stds = np.ones(n_features, dtype=np.float32)
    tr_out = X_seq_tr.copy().astype(np.float32)
    for f in range(n_features):
        means[f] = float(np.mean(tr_out[:, :, f]))
        stds[f] = float(np.std(tr_out[:, :, f])) + 1e-6
        tr_out[:, :, f] = (tr_out[:, :, f] - means[f]) / stds[f]

    transformed = [tr_out]
    for arr in others:
        arr_out = arr.copy().astype(np.float32)
        for f in range(n_features):
            arr_out[:, :, f] = (arr_out[:, :, f] - means[f]) / stds[f]
        transformed.append(arr_out)
    return tuple(transformed), (means, stds)


def fit_predict_sequence_model(
    model_type: str,
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    X_seq_val: np.ndarray,
    y_val: np.ndarray,
    X_seq_eval: np.ndarray,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
):
    """
    Trains one of {'tea_gru_v2', 'attention_lstm', 'transformer'} with fold-local standardization,
    class-imbalance pos_weight, gradient clipping, LR scheduling, and early stopping.
    Returns (val_probs, eval_probs, val_emb, eval_emb, model, scaler_stats).
    """
    set_reproducible_seed(seed)
    (X_tr_s, X_val_s, X_eval_s), scaler_stats = standardize_sequences_fold(X_seq_tr, X_seq_val, X_seq_eval)

    input_dim = X_tr_s.shape[2]
    seq_len = X_tr_s.shape[1]

    if model_type == "tea_gru_v2":
        model = TEAGRUModel(input_dim=input_dim, hidden_dim=48, num_layers=2, dropout=0.25, bidirectional=True)
    elif model_type == "attention_lstm":
        model = AttentionLSTMModel(input_dim=input_dim, hidden_dim=48, num_layers=2, dropout=0.25, bidirectional=True)
    elif model_type == "transformer":
        model = CompactTemporalTransformer(input_dim=input_dim, seq_len=seq_len, d_model=32, nhead=4, num_layers=1)
    else:
        raise ValueError(f"Unknown sequence model_type: {model_type}")

    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_score = -1.0
    best_state = None
    patience_cnt = 0
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32)

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            logits, _, _ = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            v_logits, _, _ = model(X_val_t)
            v_probs = torch.sigmoid(v_logits).numpy().flatten()
        score = float(average_precision_score(y_val, v_probs)) if len(np.unique(y_val)) > 1 else 0.5
        scheduler.step(score)
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= 10:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        v_logits, v_emb, _ = model(X_val_t)
        e_logits, e_emb, _ = model(torch.tensor(X_eval_s, dtype=torch.float32))
        val_probs = torch.sigmoid(v_logits).numpy().flatten()
        eval_probs = torch.sigmoid(e_logits).numpy().flatten()
    return val_probs, eval_probs, v_emb.numpy(), e_emb.numpy(), model, scaler_stats
