import torch
import torch.nn as nn
from torch.nn import functional as F


from torch import Tensor
from torch.nn.functional import normalize, softmax

from models.recsys import RecSysGNN


class MultiEmbeddingInterest(RecSysGNN):
    def __init__(
        self,
        model_layer : str,
        num_nodes: int,
        num_users: int,
        embedding_dim: int,
        num_layers: int,
        num_interests: int = 4,
        temperature: float = 0.07,
        **kwargs,
    ):     
        
        

        super().__init__(
            model_layer=model_layer,
            num_nodes=num_nodes,
            num_users=num_users,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            **kwargs,
        )

        self.num_interests = num_interests
        self.temperature = temperature

        # Define global interests before calling reset
        self.global_interests = nn.ParameterList([
            nn.Parameter(torch.randn(num_interests, embedding_dim))
            for _ in range(num_layers)
        ])

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        torch.nn.init.normal_(self.embedding.weight, std=0.1)
        if hasattr(self, 'global_interests'):
            for g in self.global_interests:
                nn.init.xavier_uniform_(g)

    def get_embedding(self, data) -> Tensor:
        edge_index = data.edge_index
        edge_weight = data.edge_weight if self.model_layer == 'CAGCN' else None
        
        x = self.embedding.weight
        embs = [x]

        for i in range(self.num_layers):
            # Update center via virtual message passing
            x = self._update_center_embedding(x, edge_index, self.global_interests[i])

            # Apply conv (LightGCN, NGCF, etc.)
            if self.model_layer == 'CAGCN':
                x = self.convs[i](x, data.edge_index, edge_weight)
            else:
                x = self.convs[i](x, data.edge_index)

            out = x if self.model_layer == 'NGCF' else x * self.alpha[i + 1]
            embs.append(out)

        if self.model_layer == 'NGCF':
            return torch.cat(embs, dim=-1)
        else:
            return torch.mean(torch.stack(embs, dim=0), dim=0)

    def _update_center_embedding(self, center, edge_index, global_interest):
        num_nodes = center.size(0)
        src, dst = edge_index

        # Neighbor center embeddings
        neighbor_center = center[src] 

        # Attention per edge: cosine similarity with each interest vector
        sims = torch.matmul(
            F.normalize(neighbor_center, dim=-1),
            F.normalize(global_interest.T, dim=0)  
        )  

        attn = F.softmax(sims / self.temperature, dim=1)  
        neighbor_virtual = torch.einsum("ek,ed->ekd", attn, neighbor_center)  

        # Select best virtual embedding for dst based on center similarity
        dst_center = center[dst]  
        sim_with_dst = torch.einsum("ekd,ed->ek", neighbor_virtual, dst_center)  
        mid = torch.argmax(sim_with_dst, dim=1)  
        final_virtual = neighbor_virtual[torch.arange(mid.size(0)), mid]  

        # LightGCN-style normalization
        deg = torch.bincount(dst, minlength=num_nodes).float().clamp(min=1)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]

        aggr = torch.zeros_like(center)
        aggr = aggr.index_add(0, dst, final_virtual * norm.unsqueeze(1))

        return aggr

    def forward(self, data, edge_label_index) -> Tensor:
        emb = self.get_embedding(data)
        users, items = edge_label_index
        E_u = emb[users]  
        E_i = emb[items]  

        E_v_u = self._get_virtual_embedding(emb, data.edge_index, users, self.global_interests[-1])
        E_v_i = self._get_virtual_embedding(emb, data.edge_index, items, self.global_interests[-1])

        score1 = (E_v_u * E_i.unsqueeze(1)).sum(dim=-1).max(dim=1).values
        score2 = (E_v_i * E_u.unsqueeze(1)).sum(dim=-1).max(dim=1).values
        return score1 + score2

    def _get_virtual_embedding(self, center: Tensor, edge_index: Tensor, nodes: Tensor, global_interest: Tensor):
        src, dst = edge_index
        mask = torch.isin(dst, nodes)
        edge_src, edge_dst = src[mask], dst[mask]

        neighbor_center = center[edge_src] 
        dst_nodes = edge_dst
        dst_center = center[dst_nodes]

        sim = torch.matmul(
            F.normalize(neighbor_center, dim=-1),
            F.normalize(global_interest.T, dim=0)
        )  

        attn = F.softmax(sim / self.temperature, dim=1)  
        neighbor_virtual = torch.einsum("ek,ed->ekd", attn, neighbor_center)  

        sim_with_center = torch.einsum("ekd,ed->ek", neighbor_virtual, dst_center)  
        mid = torch.argmax(sim_with_center, dim=1)
        final_virtual = neighbor_virtual[torch.arange(mid.size(0)), mid]

        # Aggregate virtual embeddings for each node (mean)
        out = torch.zeros((center.size(0), self.num_interests, self.embedding_dim), device=center.device)
        out.index_add_(0, dst_nodes, neighbor_virtual)
        count = torch.bincount(dst_nodes, minlength=center.size(0)).view(-1, 1, 1).clamp(min=1)
        out = out / count

        return out[nodes]  