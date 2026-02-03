from typing import Optional, Union, Dict
import torch
from torch import Tensor
from torch_geometric.typing import Adj, OptTensor
from torch_geometric.data import Data

from models.multi_favoritism_recsys import *
from models.multi_interest_recsys import *

class FairRecSysGNN(RecSysGNN):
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
        
        embedding_final_dim = 3 * ((self.num_layers + 1) * embedding_dim) if self.model_layer == 'NGCF' else 3 * embedding_dim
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

    def extract_category_subgraph(self, edge_index, edge_weight, rating, category):
        if category is None:
            return {}

        category_subgraphs = {}
        item_indices = edge_index[1]
        if not torch.all(item_indices >= self.num_users):
            raise ValueError("Item indices must start at `num_users` in a bipartite setting.")

        item_offset = item_indices - self.num_users
        for cat in range(category.size(1)):
            mask = (category[item_offset, cat] == 1)
            if mask.sum() == 0:
                continue
            category_subgraphs[cat] = [
                edge_index[:, mask],
                edge_weight[mask],
                rating[mask]
            ]
        return category_subgraphs

    def get_category_embedding(self, data):
        edge_index = self.replace_local_with_global(data)
        cat_subgraphs = self.extract_category_subgraph(edge_index, data.edge_weight, data.rating, data.category)

        combined_features = None
        count = 0

        for _, (sub_edge_index, sub_edge_weight, sub_rating) in cat_subgraphs.items():
            sub_data = Data(
                edge_index=sub_edge_index,
                edge_weight=sub_edge_weight,
                rating=sub_rating
            ).to(data.edge_index.device)

            if sub_edge_index.size(1) > 0:
                emb_cat = super().get_embedding(sub_data)
                combined_features = emb_cat if combined_features is None else combined_features + emb_cat
                count += 1

        if count > 0:
            return combined_features / count
        else:
            return super().get_embedding(data)

    def get_embedding(self, data) -> Tensor:
        category_features = self.get_category_embedding(data)
        group_features = self.get_group_embedding(data)
        global_features = super().get_embedding(data)

        combined_features = torch.cat([category_features, group_features, global_features], dim=-1)
        return self.final_layer(combined_features)
