import torch.nn as nn
import torch
import math
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, model_dim, num_heads=8, dropout=0.0):
        super().__init__()
        assert model_dim % num_heads == 0, "model_dim must be divisible by num_heads"
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads

        self.q_proj = nn.Linear(model_dim, model_dim)
        self.k_proj = nn.Linear(model_dim, model_dim)
        self.v_proj = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)

        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, q, k, v, edge_emb=None, mask=None, need_weights=False):
        """
        q: (B, S_q, D)
        k: (B, S_k, D)
        v: (B, S_k, D)
        mask: broadcastable to (B, H, S_q, S_k). True/1 = keep, False/0 = mask.
        """
        B, S_q, _ = q.shape
        S_k = k.shape[1]

        # Projections
        q = self.q_proj(q).view(B, S_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,H,S_q,D_h)
        k = self.k_proj(k).view(B, S_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,H,S_k,D_h)
        v = self.v_proj(v).view(B, S_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,H,S_k,D_h)

        # Scaled dot-product attention
        if edge_emb is not None:
            # edge_emb = self.edge_proj(edge_emb).view(B, S_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            edge_emb = edge_emb.expand(self.num_heads, B, S_q, S_k).permute(1, 0, 2, 3)
            attn_scores = (torch.matmul(q, k.transpose(-2, -1)) + edge_emb) * self.scale  # (B,H,S_q,S_k)
        else:
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B,H,S_q,S_k)

        if mask is not None:
            # Expect mask as bool or 0/1; convert to bool and use -inf where False.
            # Broadcast to (B,H,S_q,S_k) if needed.
            if mask.dtype != torch.bool:
                mask = mask != 0
            attn_scores = attn_scores.masked_fill(~mask, float('-inf'))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        out = torch.matmul(attn_probs, v)  # (B,H,S_q,D_h)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, S_q, self.model_dim)  # (B,S_q,D)
        out = self.out_proj(out)

        if need_weights:
            # Average over heads like nn.MultiheadAttention for convenience
            return out, attn_probs.mean(dim=1)  # (B,S_q,S_k)
        else:
            return out, None


class SelfAttentionLayer(nn.Module):
    def __init__(
        self, model_dim, feed_forward_dim=2048, num_heads=8, dropout=0
    ):
        super().__init__()
        # self.attn = nn.MultiheadAttention(model_dim, num_heads, batch_first=True)
        self.attn = MultiHeadAttention(model_dim, num_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.GELU(),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch_size, time_step, model_dim) or (batch_size, num_nodes, model_dim)
        residual = x
        out, _ = self.attn(x, x, x, need_weights=False)
        out = self.dropout1(out)
        out = self.ln1(residual + out)
        residual = out
        out = self.feed_forward(out)  # (batch_size, ..., length, model_dim)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        return out


class VisiFold(nn.Module):
    def __init__(
        self,
        num_nodes,
        in_steps=12,
        out_steps=12,
        steps_per_day=288,
        input_dim=3,
        output_dim=1,
        input_embedding_dim=256,
        tod_embedding_dim=128,
        dow_embedding_dim=128,
        spatial_embedding_dim=256,
        feed_forward_dim=1024,
        num_heads=8,
        num_layers=1,
        mask_ratio=0.2,
        subgraph_size=50,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim  # 3  raw data, tod, dow
        self.output_dim = output_dim
        self.input_embedding_dim = input_embedding_dim
        self.tod_embedding_dim = tod_embedding_dim
        self.dow_embedding_dim = dow_embedding_dim
        self.spatial_embedding_dim = spatial_embedding_dim
        self.noise_embedding_dim = input_embedding_dim

        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
        )
        
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.mask_ratio = mask_ratio
        self.subgraph_size = subgraph_size
        self.dropout_indices = None
        assert self.mask_ratio >= 0.0 and self.mask_ratio < 1.0, "mask_ratio should be in [0.0, 1.0)"
        assert self.subgraph_size >= 0, "subgraph_size should be non-negative"
        if tod_embedding_dim > 0: # if use node-specific temporal_embedding, then muliply num_nodes for tod_embedding_dim 
            self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim, _weight=nn.init.xavier_normal_(nn.Parameter(torch.empty(steps_per_day, tod_embedding_dim))))
        if dow_embedding_dim > 0: # if use node-specific temporal_embedding, then muliply num_nodes for dow_embedding_dim 
            self.dow_embedding = nn.Embedding(7, dow_embedding_dim, _weight=nn.init.xavier_normal_(nn.Parameter(torch.empty(7, dow_embedding_dim))))
        if spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(
                torch.empty(self.num_nodes, self.spatial_embedding_dim)
            )
            nn.init.xavier_uniform_(self.node_emb)
    
        self.s_input = nn.Sequential(
            nn.Linear(self.in_steps, self.input_embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.input_embedding_dim, self.input_embedding_dim)
        )
        self.s_output = nn.Sequential(
            nn.Linear(self.model_dim, feed_forward_dim),
            nn.GELU(),
            nn.Linear(feed_forward_dim, feed_forward_dim),
            nn.GELU(),
            nn.Linear(feed_forward_dim, self.out_steps)    
        )
        self.attn_layers_s = nn.ModuleList(
            [  
                SelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads)
                for _ in range(num_layers)
            ]
        )
        
    def forward(self, x):
        # x: (batch_size, in_steps, num_nodes, input_dim+tod+dow=3)
        batch_size = x.shape[0]
        if self.tod_embedding_dim > 0:
            tod = x[:, -1, :, 1].squeeze(-1) # get the last time step's to denote the window-level time-of-day
        if self.dow_embedding_dim > 0:
            dow = x[:, -1, :, 2].squeeze(-1)         
        x   = x[:, :, :, 0].squeeze(-1) # tokenization is equal to squeeze(-1) and transpose(1, 2)
        x_s = x.transpose(1, 2)
        x_s = self.s_input(x_s)    # (batch_size, num_nodes, model_dim) inducing the token number
        features = [x_s]
        if self.tod_embedding_dim > 0:
            tod_emb = self.tod_embedding(
                (tod * self.steps_per_day).long()
            )  
            features.append(tod_emb)
        if self.dow_embedding_dim > 0:
            dow_emb = self.dow_embedding(
                dow.long()
            )  
            features.append(dow_emb)  
        if self.spatial_embedding_dim > 0: 
            spatial_emb = self.node_emb.expand(
                batch_size, *self.node_emb.shape
            )
            features.append(spatial_emb)
        x_s = torch.cat(features, dim=-1).contiguous()  # (batch_size, num_nodes, model_dim) 

        if self.training:
            x_s = self.random_mask_token(x_s, mask_ratio=self.mask_ratio)
            x_s, shuffled_idx = self.random_shuffle(x_s)
            x_s, num_groups, seq_len = self.split_group(x_s)
        for attn in self.attn_layers_s:     # Spatial Module SM 
            x_s = attn(x_s)
        x_s = self.s_output(x_s)            # MLP prediction head
        if self.training:
            x_s = self.recover_group(x_s, num_groups, seq_len)
            x_s = self.unshuffle(x_s, shuffled_idx)
        out = x_s 
        out =  out.transpose(1, 2) # (batch_size, out_steps, num_nodes)
        return out 

    def random_mask_token(self, x, mask_ratio=0.2):
        """
        node-level masking
        """
        if mask_ratio <= 0.0:
            return x
        B, L, D = x.shape

        keep_length = int(L * (1 - mask_ratio))
        keep_length = max(1, keep_length)  # ensure at least one token is kept

        # if self.subgraph_size > 0 and keep_length > self.subgraph_size: # no padding scheme 
            # keep_length = keep_length // self.subgraph_size * self.subgraph_size

        random_index = torch.randperm(L, device=x.device, dtype=torch.long)
        keep_indices = random_index[:keep_length]  # [B, keep_length]
        keep_indices_sorted, _ = torch.sort(keep_indices)  # random proper to shuffle function
        
        indices_expanded = keep_indices_sorted.unsqueeze(-1).unsqueeze(0).expand(B, -1, D)  # [B, keep_length, D]
        output = torch.gather(x, 1, indices_expanded)
        
        self.dropout_indices = keep_indices_sorted
        return output

    def random_token_dropout_y(self, y):
        """
        apply the same token mask on y as on x during training
        """
        if self.dropout_indices is None:
            return y
        else:
            
            y = y.transpose(1, 2)  # [B, L, D]
            B, L, D = y.shape
            
            indices_expanded = self.dropout_indices.unsqueeze(-1).unsqueeze(0).expand(B, -1, D)
            y = torch.gather(y, 1, indices_expanded)
            
            y = y.transpose(1, 2) 
            return y

    def random_shuffle(self, x: torch.Tensor):
        B, S, D = x.shape
        device = x.device
        # generate random scores for each row and sort -> get per-row random permutation indices
        # sort along dim=1 to get indices that would shuffle
        shuffled_idx = torch.argsort(torch.rand(B, S, device=device), dim=1)  # [B, S]

        idx_expanded = shuffled_idx.unsqueeze(-1).expand(-1, -1, D)          # [B, S, D]

        x_shuffled = torch.gather(x, dim=1, index=idx_expanded)               # [B, S, D]
        return x_shuffled, shuffled_idx

    def unshuffle(self, x: torch.Tensor, shuffled_idx: torch.Tensor):
    # reverse the shuffling operation
        B, S, D = x.shape
        device = x.device
        unshuffled_idx = torch.argsort(shuffled_idx, dim=1)                   # [B, S]
        inv_expanded   = unshuffled_idx.unsqueeze(-1).expand(-1, -1, D)       # [B, S, D]

        x_unshuffled = torch.gather(x, dim=1, index=inv_expanded)
        return x_unshuffled
    
    def split_group(self, x):
        """
        subgraph sampling
        """
        batch_size, seq_len, d_model = x.size()
        if seq_len <= self.subgraph_size:
            return x, 1, seq_len
        num_groups = (seq_len + self.subgraph_size - 1) // self.subgraph_size
        
        # Pad sequence if necessary
        padded_len = num_groups * self.subgraph_size
        if seq_len < padded_len:
            x_padded = torch.cat([x, torch.zeros(batch_size, padded_len - seq_len, d_model, device=x.device)], dim=1)
        else:
            x_padded = x
    
        # Reshape into groups: (batch_size, num_groups, subgraph_size, d_model)
        grouped_x = x_padded.view(batch_size * num_groups, self.subgraph_size, d_model)        
        return grouped_x, num_groups, seq_len
    
    def recover_group(self, x, num_groups, seq_len):
        """
        reverse the subgraph sampling
        """
        if seq_len <= self.subgraph_size:
            return x
        output = x.reshape(-1, num_groups * self.subgraph_size, x.shape[-1])
        output = output[:, :seq_len, :] # truncate to original sequence length, remove padding
        return output

if __name__ == "__main__":
    pass
