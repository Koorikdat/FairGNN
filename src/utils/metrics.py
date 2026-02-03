import torch
import numpy as np
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_distances


def interest_diversity(data):
    """
    Compute Simpson's Index of Diversity D_cat(u) for each user.

    Args:
        data: An object containing
            - data.edge_index: Tensor of shape [2, num_edges], where edge_index[0] = user_ids,
                               edge_index[1] = item_ids + num_users (global index)
            - data.category: Tensor of shape [num_items, num_categories], binary encoding
            - data.num_users: Integer

    Returns:
        diversity_scores (Tensor): [num_users] containing diversity score D_cat(u) for each user.
        user_groups (Dict[int, List[int]]): User ID lists grouped by diversity quartile (0–3).
    """
    user_ids = data.edge_index[0]
    item_ids = data.edge_index[1] - data.num_users  # Convert to local item indices

    user_item_dict = defaultdict(list)
    for u, i in zip(user_ids, item_ids):
        if i >= 0 and i < data.category.size(0):  # safety check
            user_item_dict[u.item()].append(i.item())

    diversity_scores = torch.zeros(data.num_users)

    for u, items in user_item_dict.items():
        if len(items) < 2:
            diversity_scores[u] = 0.0
            continue

        Nc = data.category[items].sum(dim=0).float()  # category occurrence vector
        numerator = torch.sum(Nc * (Nc - 1))
        denominator = len(items) * (len(items) - 1)

        score = 1.0 - (numerator / denominator)
        diversity_scores[u] = torch.clamp(score, min=0.0, max=1.0)

    # Compute quartiles
    q25, q50, q75 = torch.quantile(diversity_scores, torch.tensor([0.25, 0.5, 0.75]))

    # Assign users to diversity-based groups
    user_groups = {0: [], 1: [], 2: [], 3: []}
    for user_id, score in enumerate(diversity_scores):
        if score <= q25:
            user_groups[0].append(user_id)
        elif score <= q50:
            user_groups[1].append(user_id)
        elif score <= q75:
            user_groups[2].append(user_id)
        else:
            user_groups[3].append(user_id)

    return diversity_scores, user_groups


def fairness_deviation(user_group, user_performance_scores):
    """
    Compute fairness deviation across user groups based on their performance scores.

    Args:
        user_group (Dict[int, List[int]]): Group-to-user mapping from interest_diversity
        user_performance_scores (Tensor or ndarray): Performance values per user

    Returns:
        float: Fairness deviation (max absolute performance gap across any two groups).
    """
    group_means = []

    for group_id, group in user_group.items():
        if not group:
            continue
        scores = user_performance_scores[group]
        mean_score = scores.mean().item() if isinstance(scores, torch.Tensor) else np.mean(scores)
        group_means.append(mean_score)

    if len(group_means) < 2:
        return 0.0

    max_gap = max(
        abs(m1 - m2) for i, m1 in enumerate(group_means)
        for j, m2 in enumerate(group_means) if i < j
    )

    return max_gap


def compute_ild(recommended_items, item_embeddings):
    """
    Compute Intra-List Diversity (ILD) based on cosine distance among item embeddings.

    Args:
        recommended_items (List[int]): List of item IDs.
        item_embeddings (ndarray): [num_items, dim] array of item embeddings.

    Returns:
        float: ILD score (higher = more diverse).
    """
    n = len(recommended_items)
    if n < 2:
        return 0.0

    vectors = np.array([item_embeddings[i] for i in recommended_items])

    if np.isnan(vectors).any():
        return 0.0

    distances = cosine_distances(vectors)
    total_dist = np.sum(np.triu(distances, k=1))
    num_pairs = n * (n - 1) / 2

    return total_dist / num_pairs