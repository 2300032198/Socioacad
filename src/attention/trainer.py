import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from src.attention.tea_gru import TEAGRUModel
from src.utils.logger import setup_logger

logger = setup_logger("TEA_Trainer")


def train_tea_model(
    X_seq: np.ndarray,
    y_labels: np.ndarray,
    student_ids: np.ndarray,
    input_dim: int = 6,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    num_epochs: int = 35,
    save_dir: str = "models/tea",
    device: str = "cpu",
    train_indices: np.ndarray = None,
    bidirectional: bool = False,
    seed: int = 42,
) -> dict:
    """
    Trains the TEA-GRU model as an auxiliary classifier to learn predictive temporal embeddings.
    When train_indices is provided, training and internal validation happen STRICTLY within
    train_indices so held-out test labels are never seen during representation learning.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and device == "cuda" else "cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)

    if train_indices is None:
        pool_indices = np.arange(len(X_seq))
    else:
        pool_indices = np.asarray(train_indices)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    sub_tr, sub_val = next(sss.split(pool_indices, y_labels[pool_indices]))
    train_idx = pool_indices[sub_tr]
    val_idx = pool_indices[sub_val]

    logger.info(
        f"Training TEA-GRU on device={device} | Train={len(train_idx)} | Val={len(val_idx)} | Total={len(X_seq)}"
    )

    X_train_t = torch.tensor(X_seq[train_idx], dtype=torch.float32)
    y_train_t = torch.tensor(y_labels[train_idx], dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_seq[val_idx], dtype=torch.float32)
    y_val_t = torch.tensor(y_labels[val_idx], dtype=torch.float32).unsqueeze(1)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    model = TEAGRUModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional,
    ).to(device)

    n_pos = max(1, int(np.sum(y_labels[train_idx] == 1)))
    n_neg = max(1, int(np.sum(y_labels[train_idx] == 0)))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best_val_auc = 0.0
    best_weights_path = Path(save_dir) / "tea_model.pt"
    patience_cnt = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits, _, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                v_logits, _, _ = model(vx)
                val_preds.extend(torch.sigmoid(v_logits).cpu().numpy().flatten())
                val_targets.extend(vy.cpu().numpy().flatten())

        try:
            val_auc = float(roc_auc_score(val_targets, val_preds))
        except Exception:
            val_auc = 0.5
        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), best_weights_path)
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch % 5 == 0 or epoch == num_epochs:
            logger.info(
                f"Epoch {epoch:02d}/{num_epochs:02d} | Train Loss: {total_loss/len(train_loader):.4f} | "
                f"Val AUC-ROC: {val_auc:.4f} (Best: {best_val_auc:.4f})"
            )
        if patience_cnt >= 10:
            logger.info(f"Early stopping TEA-GRU at epoch {epoch}.")
            break

    model.load_state_dict(torch.load(best_weights_path, weights_only=True))
    model.eval()

    X_all_t = torch.tensor(X_seq, dtype=torch.float32).to(device)
    with torch.no_grad():
        all_logits, all_embeddings, all_attn = model(X_all_t)
        all_probs = torch.sigmoid(all_logits).cpu().numpy().flatten()
        embeddings_np = all_embeddings.cpu().numpy()
        attn_np = all_attn.cpu().numpy()

    embedding_cols = [f"tea_emb_{i}" for i in range(embeddings_np.shape[1])]
    emb_df = pd.DataFrame(embeddings_np, columns=embedding_cols)
    emb_df["id_student"] = student_ids
    emb_df["tea_aux_risk_prob"] = all_probs

    emb_path = Path(save_dir) / "tea_student_embeddings.csv"
    emb_df.to_csv(emb_path, index=False)
    logger.info(f"Saved {len(emb_df)} student TEA embeddings ({embeddings_np.shape[1]}-D) to {emb_path}")

    attn_cols = [f"attn_week_{w}" for w in range(1, attn_np.shape[1] + 1)]
    attn_df = pd.DataFrame(attn_np, columns=attn_cols)
    attn_df["id_student"] = student_ids
    attn_path = Path(save_dir) / "tea_attention_weights.csv"
    attn_df.to_csv(attn_path, index=False)

    return {
        "model": model,
        "best_val_auc": best_val_auc,
        "embeddings_df": emb_df,
        "attention_df": attn_df,
    }
