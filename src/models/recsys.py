from typing import Optional, Union
import torch
from torch import Tensor
from torch.nn import Embedding, ModuleList
import torch.nn.functional as F
from torch.nn.modules.loss import _Loss

from torch_geometric.nn import LGConv
from models.conv import NGCFConv, UltraGCNConv

class RecSysGNN(torch.nn.Module):
    def __init__(
        self,
        model_layer: str,
        num_nodes: int,
        num_users: int,
        embedding_dim: int,
        num_layers: int,
        alpha: Optional[Union[float, Tensor]] = None,
        **kwargs,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_users = num_users
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.model_layer = model_layer

        # Alpha weights for LightGCN-style aggregation
        if alpha is None:
            alpha = 1. / (num_layers + 1)

        if isinstance(alpha, Tensor):
            assert alpha.size(0) == num_layers + 1
        else:
            alpha = torch.tensor([alpha] * (num_layers + 1))

        self.register_buffer('alpha', alpha)

        self.embedding = Embedding(num_nodes, embedding_dim)

        if self.model_layer == 'NGCF':
            self.convs = ModuleList([
                NGCFConv(in_channels=embedding_dim, **kwargs) 
                for _ in range(num_layers)])
        elif self.model_layer == 'ULTRA':
            self.convs = ModuleList([
                UltraGCNConv(**kwargs) 
                for _ in range(num_layers)])
        else:
            self.convs = ModuleList([LGConv(**kwargs) for _ in range(num_layers)])

        self.reset_parameters()

    def reset_parameters(self):
        # Initialization follows recommendations in respective papers
        if self.model_layer == 'NGCF':
            torch.nn.init.xavier_uniform_(self.embedding.weight)
        else:
            torch.nn.init.normal_(self.embedding.weight, std=0.1)

        for conv in self.convs:
            if hasattr(conv, 'reset_parameters'):
                conv.reset_parameters()

    def get_embedding(self, data) -> Tensor:
        edge_weight = data.edge_weight if self.model_layer == 'CAGCN' else None

        x = self.embedding.weight
        out = x if self.model_layer == 'NGCF' else x * self.alpha[0]
        embs = [out]

        for i in range(self.num_layers):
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

    def forward(self, data, edge_label_index) -> Tensor:
        out = self.get_embedding(data)
        out_src = out[edge_label_index[0]]
        out_dst = out[edge_label_index[1]]
        return (out_src * out_dst).sum(dim=-1)

    def recommendation_loss(
        self,
        pos_edge_rank: Tensor,
        neg_edge_rank: Tensor,
        pos_item_emb: Tensor,
        neg_item_emb: Tensor,
        node_id: Optional[Tensor] = None,
        lambda_reg: float = 0.001,
        lambda_dro: float = 0.0,
        epsilon: float = 0.1,
        lambda_arl: float = 0.0,
        beta: float = 0.1,
        **kwargs,
    ) -> Tensor:
        device = self.embedding.weight.device
        pos_edge_rank = pos_edge_rank.to(device)
        neg_edge_rank = neg_edge_rank.to(device)
        if node_id is not None:
            node_id = node_id.to(device)

        loss_fn = BPRLoss(lambda_reg, lambda_dro, epsilon, lambda_arl, beta, **kwargs)

        emb = self.embedding.weight
        emb = emb if node_id is None else emb[node_id]

        loss = loss_fn(pos_edge_rank, neg_edge_rank, pos_item_emb, neg_item_emb, emb)

        if torch.isnan(loss):
            raise ValueError("NaN detected in loss computation!")

        return loss

    def replace_local_with_global(self, data):
        if hasattr(data, "n_id"):
            global_node_ids = data.n_id
            edge_index = global_node_ids[data.edge_index]
            return edge_index
        return data.edge_index

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.num_nodes}, {self.embedding_dim}, num_layers={self.num_layers})'


class BPRLoss(_Loss):
    __constants__ = ['lambda_reg']

    def __init__(
        self,
        lambda_reg: float = 0.0,
        lambda_dro: float = 0.0,
        epsilon: float = 0.1,
        lambda_arl: float = 0.0,
        beta: float = 0.1,
        **kwargs,
    ):
        super().__init__(None, None, "sum", **kwargs)
        self.lambda_reg = lambda_reg
        self.lambda_dro = lambda_dro
        self.epsilon = epsilon
        self.lambda_arl = lambda_arl
        self.beta = beta

    def forward(
        self,
        positives: Tensor,
        negatives: Tensor,
        pos_item_emb: Tensor,
        neg_item_emb: Tensor,
        parameters: Optional[Tensor] = None
    ) -> Tensor:
        # Base BPR Loss
        log_prob = F.logsigmoid(positives - negatives).mean()

        # L2 Regularization
        regularization = 0
        if self.lambda_reg != 0 and parameters is not None:
            regularization = self.lambda_reg * parameters.norm(p=2).pow(2)
            regularization /= positives.size(0)

        # DRO Loss (Wasserstein-style)
        wasserstein_dist = torch.norm(pos_item_emb - neg_item_emb, dim=1)
        dro_penalty = F.relu(wasserstein_dist - self.epsilon)
        dro_loss = dro_penalty.mean()

        # ARL Loss
        adv_weights = torch.exp(self.beta * log_prob.detach())
        adv_weights = adv_weights / adv_weights.sum()
        ranking_loss = F.relu(negatives - positives)
        weighted_ranking_loss = torch.sum(adv_weights * ranking_loss)

        # Total Loss
        total_loss = -log_prob + regularization \
                     + self.lambda_dro * dro_loss \
                     + self.lambda_arl * weighted_ranking_loss

        return total_loss
