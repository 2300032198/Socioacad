import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttentionPooling(nn.Module):
    """
    Self-Attention pooling mechanism over temporal hidden states:
    u_t = tanh(W_a * h_t + b_a)
    alpha_t = softmax(v^T * u_t)
    embedding = sum(alpha_t * h_t)
    """
    def __init__(self, hidden_dim: int, attention_dim: int = 32):
        super().__init__()
        self.projection = nn.Linear(hidden_dim, attention_dim)
        self.context_vector = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, h_seq: torch.Tensor):
        """
        Input:
          h_seq: [Batch, Seq_Len, Hidden_Dim]
        Output:
          embedding: [Batch, Hidden_Dim]
          attention_weights: [Batch, Seq_Len]
        """
        # u_t = tanh(W_a * h_t + b_a) -> [Batch, Seq_Len, Attention_Dim]
        u = torch.tanh(self.projection(h_seq))
        
        # scores = v^T * u_t -> [Batch, Seq_Len, 1]
        scores = self.context_vector(u).squeeze(-1) # [Batch, Seq_Len]
        
        # alpha_t = softmax(scores) -> [Batch, Seq_Len]
        attention_weights = F.softmax(scores, dim=-1)
        
        # Weighted sum: embedding = sum(alpha_t * h_t)
        # [Batch, 1, Seq_Len] x [Batch, Seq_Len, Hidden_Dim] -> [Batch, 1, Hidden_Dim]
        weights_expanded = attention_weights.unsqueeze(1)
        embedding = torch.bmm(weights_expanded, h_seq).squeeze(1) # [Batch, Hidden_Dim]
        
        return embedding, attention_weights


class TEAGRUModel(nn.Module):
    """
    Temporal Engagement Attention (TEA) Model with GRU and Self-Attention.
    """
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_directions = 2 if bidirectional else 1
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        
        effective_hidden = hidden_dim * self.num_directions
        self.attention = SelfAttentionPooling(hidden_dim=effective_hidden, attention_dim=32)
        
        # Auxiliary risk prediction head
        self.classifier = nn.Sequential(
            nn.Linear(effective_hidden, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor):
        """
        Input:
          x: [Batch, Seq_Len, Input_Dim]
        Output:
          logits: [Batch, 1] (Auxiliary binary classification logit)
          embedding: [Batch, Effective_Hidden] (Temporal embedding vector)
          attn_weights: [Batch, Seq_Len] (Attention distribution over weeks)
        """
        # GRU outputs all time-step hidden states
        h_seq, _ = self.gru(x) # [Batch, Seq_Len, Effective_Hidden]
        
        # Self-Attention weighted temporal pooling
        embedding, attn_weights = self.attention(h_seq)
        
        # Auxiliary classification logit
        logits = self.classifier(embedding)
        
        return logits, embedding, attn_weights

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts dense temporal embedding vector without gradients."""
        self.eval()
        with torch.no_grad():
            _, embedding, _ = self.forward(x)
        return embedding
