import numpy as np
import pandas as pd
import torch
from typing import Tuple, List

FEATURE_COLS = [
    "vle_clicks",
    "assessment_score",
    "forum_posts",
    "late_night_clicks",
    "spsvi_weekly",
    "peer_centrality"
]

def build_student_sequence_tensors(
    weekly_df: pd.DataFrame,
    student_ids: List[int],
    seq_len: int = 12,
    feature_cols: List[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforms multi-week longitudinal student records into a 3D NumPy array of shape:
    [N_students, seq_len, N_features]
    
    Returns:
    - X_seq: 3D float32 numpy array [N, seq_len, F]
    - valid_student_ids: 1D array of aligned student IDs
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS
        
    num_students = len(student_ids)
    num_features = len(feature_cols)
    
    X_seq = np.zeros((num_students, seq_len, num_features), dtype=np.float32)
    
    grouped = weekly_df.groupby("id_student")
    
    for i, sid in enumerate(student_ids):
        if sid in grouped.groups:
            s_data = grouped.get_group(sid).sort_values("week")
            weeks_present = s_data["week"].values
            
            for row_idx, w in enumerate(weeks_present):
                if 1 <= w <= seq_len:
                    vals = s_data.iloc[row_idx][feature_cols].values.astype(np.float32)
                    X_seq[i, w - 1, :] = vals
                    
    # Normalize features per channel across all students
    # (Avoid division by zero)
    for f in range(num_features):
        col_mean = np.mean(X_seq[:, :, f])
        col_std = np.std(X_seq[:, :, f]) + 1e-6
        X_seq[:, :, f] = (X_seq[:, :, f] - col_mean) / col_std
        
    return X_seq, np.array(student_ids)
