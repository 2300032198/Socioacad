import pytest
import torch
import numpy as np
from src.attention.tea_gru import TEAGRUModel, SelfAttentionPooling

def test_tea_gru_forward_shapes():
    """Verify tensor dimension integrity and attention sum normalization."""
    batch_size = 16
    seq_len = 12
    input_dim = 6
    hidden_dim = 64
    
    model = TEAGRUModel(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=2)
    x = torch.randn(batch_size, seq_len, input_dim)
    
    logits, embedding, attn_weights = model(x)
    
    # Check shapes
    assert logits.shape == (batch_size, 1)
    assert embedding.shape == (batch_size, hidden_dim)
    assert attn_weights.shape == (batch_size, seq_len)
    
    # Check attention weights sum to 1.0 per sequence
    attn_sums = attn_weights.sum(dim=-1).detach().numpy()
    np.testing.assert_allclose(attn_sums, np.ones(batch_size), atol=1e-5)

def test_tea_gru_gradient_flow():
    """Ensure end-to-end backpropagation through GRU and attention weights."""
    model = TEAGRUModel(input_dim=4, hidden_dim=32, num_layers=1)
    x = torch.randn(8, 10, 4)
    target = torch.ones(8, 1)
    
    criterion = torch.nn.BCEWithLogitsLoss()
    logits, _, _ = model(x)
    loss = criterion(logits, target)
    loss.backward()
    
    # Ensure gradients exist
    assert model.gru.weight_ih_l0.grad is not None
    assert model.attention.projection.weight.grad is not None
