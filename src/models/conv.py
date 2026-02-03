from torch import Tensor
import torch
import torch.nn.functional as F

from torch_geometric.typing import Adj, OptTensor, SparseTensor
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.utils import spmm


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import degree


import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from torch.nn.functional import normalize, softmax

class MultiEmbeddingInterestConv(MessagePassing):
    def __init__(self, embedding_dim, num_interests=4, temperature=0.1, aggr='add'):
        super().__init__(aggr=aggr)  

        self.embedding_dim = embedding_dim
        self.num_interests = num_interests
        self.temperature = temperature

        # Global interest queries for each interest
        self.global_interests = nn.Parameter(torch.randn(num_interests, embedding_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.global_interests)

    def forward(self, x, edge_index):
        """
        x: center embeddings [num_nodes, d]
        """
        self.center_embeddings = x  
        return self.propagate(edge_index, x=x)

    def message(self, x_j, index, ptr, size_i):
        """
        For each neighbor v_n of node v:
            - Compute attention between global interest and neighbor embedding
            - Select best-matching interest (argmax)
            - Return corresponding virtual embedding
        """
        B = x_j.size(0)
        K = self.num_interests
        D = self.embedding_dim

        # [B, K]: cosine similarity between x_j and each global interest vector
        sim = torch.matmul(x_j, self.global_interests.T)  # [B, K]
        attn = softmax(sim / self.temperature, dim=1)  # [B, K]

        # Virtual embedding is weighted sum of center embeddings
        x_vj = torch.einsum('bk,bd->bkd', attn, x_j)  # [B, K, D]

        # For mid computation: match center embedding of node i to each x_vj[k]
        center_i = self.center_embeddings[index]  # [B, D]
        sim_mid = torch.einsum('bkd,bd->bk', x_vj, center_i)  # [B, K]
        mid = torch.argmax(sim_mid, dim=1)  # [B]

        # Select best-matching virtual embedding per neighbor
        x_selected = x_vj[torch.arange(B), mid]  # [B, D]

        return x_selected  # this will be aggregated by propagate

    def __repr__(self):
        return f'{self.__class__.__name__}(embedding_dim={self.embedding_dim}, num_interests={self.num_interests})'

class NGCFConv(MessagePassing):
    def __init__(self, in_channels: int, dropout: float = 0.1, bias: bool = True, normalize: bool = True, **kwargs):
        kwargs.setdefault('aggr', 'add')
        super().__init__(**kwargs)
        self.lin_1 = Linear(in_channels, in_channels, bias=bias, weight_initializer='glorot')
        self.lin_2 = Linear(in_channels, in_channels, bias=bias, weight_initializer='glorot')
        self.dropout = dropout
        self.normalize = normalize

    def reset_parameters(self):
        self.lin_1.reset_parameters()
        self.lin_2.reset_parameters()

    def forward(self, x: Tensor, edge_index: Adj, edge_weight: OptTensor = None) -> Tensor:
        if self.normalize:
            if isinstance(edge_index, Tensor):
                edge_index, edge_weight = gcn_norm(edge_index, edge_weight, x.size(self.node_dim),
                                                   add_self_loops=False, flow=self.flow, dtype=x.dtype)
            elif isinstance(edge_index, SparseTensor):
                edge_index = gcn_norm(edge_index, None, x.size(self.node_dim),
                                      add_self_loops=False, flow=self.flow, dtype=x.dtype)

        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        out += self.lin_1(x)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return F.leaky_relu(out)

    def message(self, x_j: Tensor, x_i: Tensor, edge_weight: OptTensor) -> Tensor:
        interaction = self.lin_2(x_j * x_i)
        message = self.lin_1(x_j)
        if edge_weight is not None:
            message = edge_weight.view(-1, 1) * message
        return message + interaction

    def message_and_aggregate(self, adj_t: Adj, x: Tensor) -> Tensor:
        return spmm(adj_t, x, reduce=self.aggr)


class UltraGCNConv(MessagePassing):
    def __init__(self, lambda_u=1.0, lambda_v=1.0, gamma=1.0, alpha=1.0):
        super().__init__(aggr='add')
        self.lambda_u = lambda_u
        self.lambda_v = lambda_v
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: OptTensor = None) -> Tensor:
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        out = out.clone() 

        # Constraint enforcement
        user_indices = edge_index[0].unique()
        item_indices = edge_index[1].unique()

        user_indices = user_indices[user_indices < x.size(0)]
        item_indices = item_indices[item_indices < x.size(0)]

        if user_indices.numel() > 0:
            out.index_add_(0, user_indices, self.lambda_u * x[user_indices])
        if item_indices.numel() > 0:
            out.index_add_(0, item_indices, self.lambda_v * x[item_indices])

        out = self.alpha * out + (1 - self.alpha) * x
        return F.normalize(out, p=2, dim=-1)

    def message(self, x_j: Tensor, edge_weight: OptTensor = None) -> Tensor:
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j

    def message_and_aggregate(self, adj_t: Adj, x: Tensor) -> Tensor:
        return spmm(adj_t, x, reduce=self.aggr)