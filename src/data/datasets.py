import torch
import os.path as osp
import numpy as np
import pandas as pd
from scipy.io import loadmat
from collections import defaultdict


import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.datasets import MovieLens100K, MovieLens1M
from torch_geometric.loader import LinkNeighborLoader

torch.set_num_threads(1)

def get_loader(data, batch_size, num_neighbors):
    return LinkNeighborLoader(data=data,
                                num_neighbors=num_neighbors,
                                neg_sampling=dict(mode='binary', amount=1),
                                edge_label_index=data.edge_label_index,
                                batch_size= batch_size,
                                shuffle=True,
                                )

def get_data(dataset_name, num_val, num_test, supervision_ratio, filepath):
    filename = osp.join(filepath, 'data.pkl')
    #print(filename)
    #if osp.isfile(filename):
    #    print(f"Loading pre-processed data from: {filename}")
    #    data =  torch.load(filename, weights_only=False)
    #else: 
    print(f"Loading raw data from: {osp.join(filepath, dataset_name + '.csv')}")
    data = load_data(dataset_name, filepath)
    torch.save(data, osp.join(filepath, 'data.pkl'))

    train_data, val_data, test_data = link_split(data, num_val, num_test, supervision_ratio)
    #train_data, val_data, test_data = custom_link_split(data, num_val = 0.2, num_test=0.2)
    return data, train_data, val_data, test_data
    
def link_split(data, num_val, num_test, supervision_ratio):
    # Custom function to filter only valid edges
    def filter_edges(data):
        """
        Filters edges to ensure edge_index[0] contains only users and edge_index[1] contains only items,
        while maintaining corresponding attributes.
        """
        mask = (data.edge_index[0] < data.num_users) & (data.edge_index[1] >= data.num_users)
        
        data.edge_index = data.edge_index[:, mask]
        data.rating = data.rating[mask] if data.rating is not None else None
        data.time = data.time[mask] if data.time is not None else None
        data.edge_weight = data.edge_weight[mask] if data.edge_weight is not None else None
        
        if hasattr(data, 'edge_label_index') and hasattr(data, 'edge_label'):
            mask = (data.edge_label_index[0] < data.num_users) & (data.edge_label_index[1] >= data.num_users)
            data.edge_label_index = data.edge_label_index[:, mask]
            data.edge_label = data.edge_label[mask]
    
        return data

    # Perform a link-level split into training, validation, and test edges:
    train_data, val_data, test_data = T.RandomLinkSplit(
        num_val=num_val,
        num_test=num_test,
        disjoint_train_ratio= supervision_ratio,
        neg_sampling_ratio = 0.0,
        add_negative_train_samples= False,
        is_undirected=True,
    )(data)

    return filter_edges(train_data), filter_edges(val_data), filter_edges(test_data)

def custom_link_split(data, num_val, num_test, supervision_ratio=0.3):
    """
    Custom function to split the data into train, validation, and test sets while ensuring correct indexing
    and maintaining a specified ratio between supervision and message-passing edges.
    """
    num_edges = data.edge_index.size(1)
    perm = torch.randperm(num_edges)
    num_val_edges = int(num_edges * num_val)
    num_test_edges = int(num_edges * num_test)
    num_train_edges = num_edges - num_val_edges - num_test_edges
    
    train_idx = perm[:num_train_edges]
    val_idx = perm[num_train_edges:num_train_edges + num_val_edges]
    test_idx = perm[num_train_edges + num_val_edges:]
    
    def get_subset(idx, supervision_ratio):
        subset = Data()
        subset.edge_index = data.edge_index[:, idx]
        subset.edge_weight = data.edge_weight[idx] if data.edge_weight is not None else None
        subset.rating = data.rating[idx] if data.rating is not None else None
        subset.time = data.time[idx] if data.time is not None else None
        
        num_supervision = int(len(idx) * supervision_ratio)
        supervision_idx = idx[:num_supervision]
        
        subset.edge_label_index = data.edge_index[:, supervision_idx]  # Supervision edges
        subset.edge_label = torch.ones(supervision_idx.size(0), dtype=torch.float)  # Labels are positive edges
        
        return subset
    
    train_data = get_subset(train_idx, supervision_ratio)
    val_data = get_subset(val_idx, 1)
    test_data = get_subset(test_idx, 1)
    
    return train_data, val_data, test_data

def load_data(dataset_name, filepath):
    if (dataset_name == 'animes'):
        data =  load_animes(filepath)
    elif (dataset_name == 'cosmetics'):
        data = load_cosmetics(filepath)
    elif dataset_name == 'epinion':
        data = load_epinion(filepath)
    elif dataset_name == ('ml-1m'):
        data = load_ml1m(filepath)
    else: #dataset_name == ('ml-100k'):
        data =  load_ml100k(filepath)
    return data


def load_animes(filepath):
    # Load datasets
    df_animes = pd.read_csv(osp.join(filepath, 'animes.csv'))
    df_users = pd.read_csv(osp.join(filepath, 'profiles.csv'))
    df_review = pd.read_csv(osp.join(filepath, 'reviews.csv'))

    # Ensure columns exist
    print(f"Anime file columns: {df_animes.columns.tolist()}")
    print(f"User profiles file columns: {df_users.columns.tolist()}")
    print(f"Reviews file columns: {df_review.columns.tolist()}")

    df_animes_id = df_animes[['uid', 'genre']].drop_duplicates(subset=['uid']).reset_index(drop=True).reset_index()
    cat = pd.get_dummies(df_animes_id['genre'])
    category = torch.tensor(cat.values, dtype=torch.float)

    
    df_users_id = df_users[['profile', 'gender']].drop_duplicates(subset=['profile']).reset_index(drop=True).reset_index()
    df_users_id['gender'] = df_users_id['gender'].fillna("Female")
    grp = pd.get_dummies(df_users_id['gender'])
    group = torch.tensor(grp.values, dtype=torch.float)
  
    num_items = len(df_animes_id)
    num_users = len(df_users_id)

    print(f"Animes: {num_users} users, {num_items} animes")

    df_review = df_review[['uid', 'profile', 'score']]
    df_review = df_review.dropna()  # Remove missing values

    # Merge reviews with items
    df_review = df_review.merge(df_animes_id, on='uid', how='inner').rename(columns={"index": "item_id"}).drop(['uid'], axis=1)

    # Merge reviews with users
    df_review = df_review.merge(df_users_id, on='profile', how='inner').rename(columns={"index": "user_id"}).drop(['profile'], axis=1)

    # Construct edge index
    src = df_review['user_id'].values
    dst = df_review['item_id'].values + num_users  # Shift item indices

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    rating = torch.tensor(df_review['score'].values, dtype=torch.float)

    print("Computing edge weights...")
    edge_weight = co_ratio_deg_user_jaccard(edge_index, num_users, num_items)
    print("Edge weights computed.")


    # **Apply Filtering on Interactions**
    # Remove nodes with fewer than 3 interactions
    #src_counts = np.bincount(edge_index[0].numpy(), minlength=num_users)
    #dst_counts = np.bincount(edge_index[1].numpy(), minlength=num_users + num_items)

    #valid_src_nodes = np.where(src_counts >= 3)[0]
    #valid_dst_nodes = np.where(dst_counts >= 3)[0]

    #interaction_mask = np.isin(edge_index[0], valid_src_nodes) & np.isin(edge_index[1], valid_dst_nodes)
    #edge_index = edge_index[:, interaction_mask]
    #edge_weight = edge_weight[interaction_mask]
    #rating = rating[interaction_mask]

    #rating_mask = rating>2
    # Apply rating_mask to edge_index
    #edge_index = edge_index[:, rating_mask]  
    #rating = rating[rating_mask]
    #edge_weight = edge_weight[rating_mask]

    #print(f"Animes (after preprocessing): {group.size(0)} users, {category.size(0)} animes")


    # --- Build global node-level attribute tensor ---
    # Initialize with zeros
    category_tensor = torch.zeros((num_items + num_users, category.size(1)))
    # Assign genre (item) info to nodes [num_users:]
    category_tensor[num_users:] = category  # item node indices start at num_users

    group_tensor = torch.zeros((num_items + num_users, group.size(1)))
    # Assign gender (user) info to nodes [:num_users]
    group_tensor[:num_users] = group

    data = Data(edge_index=edge_index,
                edge_weight=edge_weight,
                rating=rating,
                category=category,
                group=group,
                num_users=num_users,
                num_items=num_items,
                num_nodes=num_users + num_items)
    
    #node features
    data.item_category = category_tensor  # shape: [num_nodes, num_genres]
    data.user_group = group_tensor 
    return data 


def load_cosmetics(filepath):
    # Read the file and print its columns to help with debugging
    df = pd.read_csv(osp.join(filepath, 'cosmetics.csv'))
    df = df[['user_id','product_id','category_id','event_time']]
    df = df.dropna()

    print(f"Found columns in cosmetics file: {df.columns.tolist()}")
        
    users = df['user_id'].unique()
    items = df['product_id'].unique()
    num_users = len(users)
    num_items = len(items)

    # Create mapping dictionaries
    user_id_map = {old_id: new_id for new_id, old_id in enumerate(users)}
    item_id_map = {old_id: new_id for new_id, old_id in enumerate(items)}

    print(f"Cosmetics: {num_users} users, {num_items} products")

    prod_cat = df[['product_id', 'category_id']].copy()
    prod_cat = prod_cat.drop_duplicates()
    prod_cat = prod_cat.sort_values(by=['product_id']).reset_index(drop=True)
    cat = pd.get_dummies(prod_cat['category_id'])
    category =  torch.tensor(cat.values).to(torch.float)

    # Use the mappings to create consecutive indices
    src = [user_id_map[u] for u in df['user_id']]
    dst = [item_id_map[i] for i in df['product_id']]
    edge_index = torch.tensor([src, dst])
    edge_index[1] = edge_index[1] + num_users

    rating = torch.ones(edge_index[0].size())
    print("Computing edge weights...")
    edge_weight = torch.ones(edge_index[0].size())#co_ratio_deg_user_jaccard(edge_index, num_users, num_items)
    print("Edge weights computed.")
    
    ## MASKS####
    # Delete users and items that interacted less than 3 times.
    # Count the number of interactions for each node (for both src and dst)
    src_counts = np.bincount(edge_index[0])
    dst_counts = np.bincount(edge_index[1])

    # Identify nodes with less than 3 interactions
    idx_src_nodes_to_remove = np.where((src_counts < 5))[0]
    idx_dst_nodes_to_remove = np.where((dst_counts < 5))[0]
    # Find edges that involve the nodes to be removed
    interaction_mask = np.isin(edge_index[0], idx_src_nodes_to_remove) | np.isin(edge_index[1], idx_dst_nodes_to_remove)
    # Remove the edges involving those nodes
    edge_index= edge_index[:, ~interaction_mask]  
    rating = rating[~interaction_mask]
    edge_weight = edge_weight[~interaction_mask]

    users = np.unique(edge_index[0])
    items = np.unique(edge_index[1])
    
    print(f"Cosmetics (after preprocessing): {len(users)} users, {len(items)} products")


    # --- Build global node-level attribute tensor ---
    # Initialize with zeros
    category_tensor = torch.zeros((num_items + num_users, category.size(1)))
    # Assign genre (item) info to nodes [num_users:]
    category_tensor[num_users:] = category  # item node indices start at num_users

    data = Data(edge_index=edge_index,
                edge_weight=edge_weight,
                rating=rating,
                category=category,
                num_users=num_users,
                num_items=num_items,
                num_nodes=num_users + num_items)
    
    #node features
    data.item_category = category_tensor  # shape: [num_nodes, num_genres]
    return data 
    

def load_epinion(filepath):
    #load matlab data
    mat = loadmat(osp.join(filepath, "rating_with_timestamp.mat"))
    mdata = mat['rating_with_timestamp']
    df = pd.DataFrame(data=mdata, columns=["userid", "productid", "categoryid", "rating", "helpfulness" ,"timestamp"])
    df = df.dropna()

    # Print data info for debugging
    print(f"Epinion dataset: {len(df)} ratings")
    print(f"User ID range: {df['userid'].min()} - {df['userid'].max()}")
    print(f"Product ID range: {df['productid'].min()} - {df['productid'].max()}")
    
    # Create mappings from original IDs to consecutive indices (0, 1, 2, ...)
    users = df['userid'].unique()
    items = df['productid'].unique()
    
    # Create mapping dictionaries
    user_id_map = {old_id: new_id for new_id, old_id in enumerate(users)}
    item_id_map = {old_id: new_id for new_id, old_id in enumerate(items)}

    num_users = len(users)
    num_items = len(items)
    print(f"Epinion: {num_users} users, {num_items} items")

    prod_cat = df[['productid', 'categoryid']].copy()
    prod_cat = prod_cat.drop_duplicates()
    prod_cat = prod_cat.sort_values(by=['productid']).reset_index(drop=True)
    cat = pd.get_dummies(prod_cat['categoryid'])
    category = torch.tensor(cat.values).to(torch.float)

    # Use the mappings to create consecutive indices
    src = [user_id_map[u] for u in df['userid']]
    dst = [item_id_map[i] for i in df['productid']]
    
    edge_index = torch.tensor([src, dst])
    edge_index[1] = edge_index[1] + num_users
    
    rating = torch.from_numpy(df['rating'].values).to(torch.float)
    time = torch.from_numpy(df['timestamp'].values)
    
    print("Computing edge weights...")
    edge_weight = co_ratio_deg_user_jaccard_batched(edge_index, num_users, num_items)
    print("Edge weights computed.")

    ## MASKS####
    # Delete users and items that interacted less than 3 times.
    # Count the number of interactions for each node (for both src and dst)
    src_counts = np.bincount(edge_index[0])
    dst_counts = np.bincount(edge_index[1])

    # Identify nodes with less than 3 interactions
    idx_src_nodes_to_remove = np.where((src_counts < 5))[0]
    idx_dst_nodes_to_remove = np.where((dst_counts < 5))[0]
    # Find edges that involve the nodes to be removed
    interaction_mask = np.isin(edge_index[0], idx_src_nodes_to_remove) | np.isin(edge_index[1], idx_dst_nodes_to_remove)
    # Remove the edges involving those nodes
    edge_index= edge_index[:, ~interaction_mask]  
    rating = rating[~interaction_mask]
    time = time[~interaction_mask]
    edge_weight = edge_weight[~interaction_mask]

    #print('node to remove from first', len(idx_src_nodes_to_remove) + len(idx_dst_nodes_to_remove))
    # Delete edges that are rated less than 3
    rating_mask = rating<3
    # Apply rating_mask to edge_index
    edge_index = edge_index[:, ~rating_mask]  
    rating = rating[~rating_mask]
    time = time[~rating_mask]
    edge_weight = edge_weight[~rating_mask]

    users = np.unique(edge_index[0])
    items = np.unique(edge_index[1])
    #category = category[items - num_users, :]
    
    print(f"Epinion (after preprocessing): {len(users)} users, {len(items)} items")

    # --- Build global node-level attribute tensor ---
    # Initialize with zeros
    category_tensor = torch.zeros((num_items + num_users, category.size(1)))
    # Assign genre (item) info to nodes [num_users:]
    category_tensor[num_users:] = category  # item node indices start at num_users

    data = Data(edge_index=edge_index,
                edge_weight=edge_weight,
                rating=rating,
                category=category,
                time=time,
                num_users=num_users,
                num_items=num_items,
                num_nodes=num_users + num_items)
    
    #node features
    data.item_category = category_tensor  # shape: [num_nodes, num_genres]
    return data     
            
def load_ml100k(filepath):
    print("Loading MovieLens 100K dataset...")
    data = MovieLens100K(filepath)[0]
    return load_ml(data)

def load_ml1m(filepath):
    print("Loading MovieLens 1M dataset...")
    data = MovieLens1M(filepath)[0] 
    return load_ml(data)

def load_ml(data):
    num_users, num_items = data['user'].num_nodes, data['movie'].num_nodes
    print(f"ML: {num_users} users, {num_items} movies")

    group = data['user'].x[:, 1:3]  # Male/Female
    category = data['movie'].x
    edge_index = data[('user', 'rates', 'movie')].edge_index.clone()
    edge_index[1] += num_users  # Shift item indices

    rating = data[('user', 'rates', 'movie')].rating.float()
    time = data[('user', 'rates', 'movie')].time

    print("Computing edge weights...")
    edge_weight = co_ratio_deg_user_jaccard(edge_index, num_users, num_items)
    print("Edge weights computed.")


    # Mask users and items with <5 interactions
    src_counts = np.bincount(edge_index[0].cpu().numpy(), minlength=num_users)
    dst_counts = np.bincount(edge_index[1].cpu().numpy(), minlength=num_users + num_items)

    idx_src_remove = np.where(src_counts < 5)[0]
    idx_dst_remove = np.where(dst_counts < 5)[0]

    interaction_mask = torch.isin(edge_index[0], torch.tensor(idx_src_remove)) | \
                       torch.isin(edge_index[1], torch.tensor(idx_dst_remove))
    
    edge_index = edge_index[:, ~interaction_mask]
    rating = rating[~interaction_mask]
    time = time[~interaction_mask]
    edge_weight = edge_weight[~interaction_mask]

    # Mask ratings below 3
    rating_mask = rating < 3
    edge_index = edge_index[:, ~rating_mask]
    rating = rating[~rating_mask]
    time = time[~rating_mask]
    edge_weight = edge_weight[~rating_mask]

    print(f"ML (after preprocessing): {group.size(0)} users, {category.size(0)} movies")

    # --- Build global node-level attribute tensor ---
    # Initialize with zeros
    category_tensor = torch.zeros((num_items + num_users, category.size(1)))
    # Assign genre (item) info to nodes [num_users:]
    category_tensor[num_users:] = category  # item node indices start at num_users

    group_tensor = torch.zeros((num_items + num_users, group.size(1)))
    # Assign gender (user) info to nodes [:num_users]
    group_tensor[:num_users] = group

    data = Data(edge_index=edge_index,
                edge_weight=edge_weight,
                rating=rating,
                category=category,
                group=group,
                time=time,
                num_users=num_users,
                num_items=num_items,
                num_nodes=num_users + num_items)
    
    #node features
    data.item_category = category_tensor  # shape: [num_nodes, num_genres]
    data.user_group = group_tensor 
    return data 

def co_ratio_deg_user_jaccard(edge_index, n_users, n_items):
    n_nodes = n_users + n_items
    edge_weight = torch.zeros((n_nodes, n_nodes))
    
    for i in range(n_items):
        #users that have bought that item
        users = edge_index[0, edge_index[1] == i]
        # init user_item graph
        user_items_graph = torch.zeros([users.shape[0], n_items])

        for j, user in enumerate(users):
            # get all items that the user has also connected to
            user_items_mask = (edge_index[0] == user.item())
            items = edge_index[1][user_items_mask]
            items = items - n_users
            #set 1 when there is a connection between user and item
            user_items_graph[j, items] = 1.0

        user_user_cap = torch.matmul(user_items_graph, user_items_graph.t())
        user_user_cup = user_items_graph.sum(dim=1) + user_items_graph.sum(dim=1).unsqueeze(-1)

        jacard_simi = (user_user_cap / (user_user_cup -
                                        user_user_cap)).mean(dim=1)

        edge_weight[users, i + n_users] = jacard_simi

    
    for i in range(n_users):
        items = edge_index[1, edge_index[0] == i]
        items_user_graph = torch.zeros([items.shape[0], n_users])

        for j, item in enumerate(items):
            # get all user that the item has also connected to
            items_user_mask = (edge_index[1] == item.item())
            users = edge_index[0][items_user_mask]
            #set 1 when there is a connection between user and item
            items_user_graph[j, users] = 1.0


        item_item_cap = torch.matmul(items_user_graph, items_user_graph.t())
        item_item_cup = items_user_graph.sum(dim=1) + items_user_graph.sum(dim=1).unsqueeze(-1)

        jacard_simi = (item_item_cap / (item_item_cup -
                                        item_item_cap)).mean(dim=1)

        edge_weight[items, i] = jacard_simi

    # print(edge_weight.nonzero().shape)
    edge_weight = edge_weight[edge_index[0], edge_index[1]]
    return edge_weight


from torch_sparse import coalesce
from tqdm import tqdm

def co_ratio_deg_user_jaccard_batched(edge_index, n_users, n_items, batch_size=500):
    n_nodes = n_users + n_items
    row, col = edge_index
    values = torch.ones_like(row, dtype=torch.float32)

    # Create a sparse user-item matrix [n_users, n_items]
    user_item_edge_mask = (row < n_users) & (col >= n_users)
    ui_rows = row[user_item_edge_mask]
    ui_cols = col[user_item_edge_mask] - n_users  # shift to 0-based indexing for items

    ui_index = torch.stack([ui_rows, ui_cols])
    ui_index, values = coalesce(ui_index, values[user_item_edge_mask], m=n_users, n=n_items)

    user_item_adj = torch.sparse_coo_tensor(ui_index, values, size=(n_users, n_items)).coalesce()

    # Compute user-user Jaccard in batches
    user_weights = {}
    for i in tqdm(range(0, n_users, batch_size), desc="User batching"):
        end = min(i + batch_size, n_users)
        batch = torch.arange(i, end)

        # Get batch-user submatrix
        batch_rows = user_item_adj.index_select(0, batch)
        batch_dense = batch_rows.to_dense()

        inter = torch.mm(batch_dense, user_item_adj.to_dense().T)
        deg_batch = batch_dense.sum(dim=1).unsqueeze(1)
        deg_all = user_item_adj.to_dense().sum(dim=1).unsqueeze(0)

        union = deg_batch + deg_all - inter
        jaccard = inter / (union + 1e-10)  # avoid division by zero

        for bi, user_id in enumerate(batch):
            sim = jaccard[bi, user_id].item()  # self-jaccard similarity
            user_weights[user_id.item()] = sim

    # Repeat the same batching for items
    item_weights = {}
    item_user_adj = user_item_adj.T.coalesce()  # shape: [n_items, n_users]
    for i in tqdm(range(0, n_items, batch_size), desc="Item batching"):
        end = min(i + batch_size, n_items)
        batch = torch.arange(i, end)

        batch_rows = item_user_adj.index_select(0, batch)
        batch_dense = batch_rows.to_dense()

        inter = torch.mm(batch_dense, item_user_adj.to_dense().T)
        deg_batch = batch_dense.sum(dim=1).unsqueeze(1)
        deg_all = item_user_adj.to_dense().sum(dim=1).unsqueeze(0)

        union = deg_batch + deg_all - inter
        jaccard = inter / (union + 1e-10)

        for bi, item_id in enumerate(batch):
            sim = jaccard[bi, item_id].item()
            item_weights[item_id.item()] = sim

    # Generate final edge weights
    edge_weight = []
    for u, v in edge_index.T:
        if u < n_users:  # user → item
            edge_weight.append(user_weights.get(u.item(), 0.0))
        else:  # item → user
            edge_weight.append(item_weights.get(v.item() - n_users, 0.0))

    return torch.tensor(edge_weight)



#data, train_data, val_data, test_data =  get_data("epinion", "dataset/epinion/")
#data, train_data, val_data, test_data = get_data("cosmetics","dataset/cosmetics/")
#data, train_data, val_data, test_data =  get_data("animes", "dataset/animes/")
#data, train_data, val_data, test_data = get_data("ml-100k", "dataset/ml-100k/")

#data, train_data, val_data, test_data = get_data("ml-1m", "dataset/ml-1m/")
#print(data)
#print(data.edge_index)
#print(train_data)
#print(train_data.edge_index.shape)
#print(train_data.edge_label_index.shape)
#print(train_data.edge_label)
#print('---------')
#print(val_data)
#print(val_data.edge_index.shape)
#print(val_data.edge_label_index.shape)
#print(val_data.edge_label)

#print(val_data.edge_index == val_data.edge_label_index)
#print(test_data)
#print(test_data.edge_index)
#print(test_data.edge_label_index)
#print(test_data.edge_label)

#mask = test_data.edge_label == 1
#edge_label_index = test_data.edge_label_index[:, mask]
#print(min(edge_label_index[0]))
#print(max(edge_label_index[0]))

##print(min(edge_label_index[1]))
#print(max(edge_label_index[1]))

#mask = (data.edge_label == 1)
#edge_label_index = data.edge_label_index[:, mask]
    