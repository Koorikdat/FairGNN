from typing import Optional, Union

import torch
from torch import Tensor

from torch_geometric.data import Data

from models.recsys import RecSysGNN

class MultiPreferenceRecSysGNN(RecSysGNN):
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
        super().__init__(model_layer, num_nodes, num_users, embedding_dim, num_layers, alpha, **kwargs)

        embedding_final_dim = 2 * ((self.num_layers + 1) * embedding_dim) if self.model_layer == 'NGCF' else 2 * embedding_dim
        self.final_layer = torch.nn.Linear(embedding_final_dim, self.embedding_dim)
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, 'final_layer'):
            torch.nn.init.xavier_uniform_(self.final_layer.weight)
            if self.final_layer.bias is not None:
                self.final_layer.bias.data.zero_()

    def extract_group_subgraph(self, edge_index, edge_weight, rating, group):
        if group is None:
            return {}

        group_subgraphs = {}
        for grp in range(group.size(1)):
            mask = (group[edge_index[0], grp] == 1)
            if mask.sum() == 0:
                continue
            group_subgraphs[grp] = [
                edge_index[:, mask],
                edge_weight[mask],
                rating[mask]
            ]
        return group_subgraphs

    def get_group_embedding(self, data):
        edge_index = self.replace_local_with_global(data)
        group_subgraphs = self.extract_group_subgraph(edge_index, data.edge_weight, data.rating, data.group)

        combined_features = None
        count = 0

        for _, (sub_edge_index, sub_edge_weight, sub_rating) in group_subgraphs.items():
            sub_data = Data(
                edge_index=sub_edge_index,
                edge_weight=sub_edge_weight,
                rating=sub_rating
            ).to(data.edge_index.device)

            if sub_edge_index.size(1) > 0:
                emb_group = super().get_embedding(sub_data)
                combined_features = emb_group if combined_features is None else combined_features + emb_group
                count += 1

        if count > 0:
            return combined_features / count
        else:
            return super().get_embedding(data)

    
    def get_embedding(self, data: Data) -> Tensor:
        """
        Computes embeddings using both group-level and global propagation.
        """
        group_features = self.get_group_embedding(data)
        global_features = super().get_embedding(data)
        combined_features = torch.cat([group_features, global_features], dim=-1)
        return self.final_layer(combined_features)
