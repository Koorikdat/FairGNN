import os
import torch
import math
import os.path as osp
import pandas as pd
from tqdm import tqdm
import torch.nn.functional as F
import logging
from typing import Dict, Tuple, Any
import json
from datetime import datetime

from models.recsys import RecSysGNN
from models.fair_recsys import FairRecSysGNN
from models.multi_favoritism_recsys import MultiPreferenceRecSysGNN
from models.multi_interest_recsys import MultiInterestRecSysGNN
from models.multi_embedding_recsys import MultiEmbeddingInterest

from data.datasets import *
from utils.metrics import *

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DATASET_PATHS = {
    "ml-1m": "dataset/ml-1m/",
    "ml-100k": "dataset/ml-100k/",
    "epinion": "dataset/epinion/",
    "cosmetics": "dataset/cosmetics/",
    "animes": "dataset/animes/",
}

# Save checkpoints in a fixed directory
checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# Results directory
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

HYPERPARAMETERS = {
    'baseline': {
        'embedding_dim': 64,
        'num_layers': 2,
        'lr': 0.001,
        'epochs': 100,
        'batch_size': 2048,
        'num_neighbors': [3, 3, 3],
        'patience': 25,
        'lambda_reg': 0.001,
        'lambda_dro': 0.0,
        'epsilon': 0.1,
        'lambda_arl': 0.0, 
        'beta': 0.1,
        'k': 20,
        'weight_decay': 0,
    },
    'DRO': {
        'embedding_dim': 64,
        'num_layers': 2,
        'lr': 0.001,
        'epochs': 100,
        'batch_size': 2048,
        'num_neighbors': [3, 3, 3],
        'patience': 25,
        'lambda_reg': 0.001,
        'lambda_dro': 0.5,
        'epsilon': 0.5,
        'lambda_arl': 0.0, 
        'beta': 0.5,
        'k': 20,
        'weight_decay': 0,
    },
    'ARL': {
        'embedding_dim': 64,
        'num_layers': 2,
        'lr': 0.001,
        'epochs': 100,
        'batch_size': 2048,
        'num_neighbors': [3, 3, 3],
        'patience': 25,
        'lambda_reg': 0.001,
        'lambda_dro': 0.0,
        'epsilon': 0.5,
        'lambda_arl': 0.5, 
        'beta': 0.5,
        'k': 20,
        'weight_decay': 0,
    },
}

def setup_device() -> torch.device:
    """Set up and return the appropriate device (GPU/CPU)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    return device

def train(model, setup: str, optimizer, train_loader, device: torch.device) -> float:
    """Training function with improved error handling and memory management."""
    model.train()
    total_loss = 0.0
    total_examples = 0
    
    #try:
    for batch_idx, data in enumerate(tqdm(train_loader, desc="Training")):
        optimizer.zero_grad()
        
        # Ensure all data is on the correct device
        data = data.to(device)

        # Get positive and negative edges
        pos_mask = (data.edge_label == 1)
        neg_mask = (data.edge_label == 0)
        
        # Validate masks
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            logger.warning(f"Batch {batch_idx}: Skipping due to empty pos/neg samples")
            continue
        
        pos_edge_label_index = data.edge_label_index[:, pos_mask]
        neg_edge_label_index = data.edge_label_index[:, neg_mask]
        
        # Forward pass for positive and negative samples
        pos_out = model(data, pos_edge_label_index)
        neg_out = model(data, neg_edge_label_index)
        
        # Get user and item embeddings from the model
        user_emb = model.embedding.weight[data.edge_label_index[0]]
        item_emb = model.embedding.weight[data.edge_label_index[1]]

        # Get positive and negative item embeddings
        pos_item_emb = item_emb[pos_mask]
        neg_item_emb = item_emb[neg_mask]

        # Compute loss
        loss = model.recommendation_loss(
            pos_out,  
            neg_out,
            pos_item_emb,
            neg_item_emb,
            node_id=torch.cat([
                pos_edge_label_index[0],
                pos_edge_label_index[1],
                neg_edge_label_index[0],
                neg_edge_label_index[1]
            ]).unique(),
            lambda_reg=HYPERPARAMETERS[setup]['lambda_reg'],
            lambda_dro=HYPERPARAMETERS[setup]['lambda_dro'],
            epsilon=HYPERPARAMETERS[setup]['epsilon'],
            lambda_arl=HYPERPARAMETERS[setup]['lambda_arl'],
            beta=HYPERPARAMETERS[setup]['beta'],
        )
        
        # Check for NaN loss
        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning(f"Invalid loss detected: {loss.item()}")
            continue
        
        # Backpropagation
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Track metrics
        num_examples = pos_edge_label_index.size(1)
        total_loss += float(loss.item()) * num_examples
        total_examples += num_examples
        
        # Clear cache periodically
        if batch_idx % 10 == 0:
            torch.cuda.empty_cache()
    
    #except Exception as e:
    #    logger.error(f"Training error: {e}")
    #    raise
    
    return total_loss / max(1, total_examples)

@torch.no_grad()
def test(model, test_data, k: int = 10) -> Tuple[float, float, float, Dict, Dict, Dict]:
    """Enhanced test function with better error handling and validation."""
    model.eval()
    device = next(model.parameters()).device  
    test_data = test_data.to(device)

    #try:
    # Get embeddings
    emb = model.get_embedding(test_data)
    user_emb = emb[:test_data.num_users]
    item_emb = emb[test_data.num_users:]

    # Normalize embeddings
    user_emb = F.normalize(user_emb, p=2, dim=1)
    item_emb = F.normalize(item_emb, p=2, dim=1)

    # Compute similarity matrix
    logits = user_emb @ item_emb.t()
    
    # Create ground truth matrix
    ground_truth = torch.zeros_like(logits, dtype=torch.bool, device=device)
    users = test_data.edge_label_index[0]
    items = test_data.edge_label_index[1] - test_data.num_users
    
    # Validate indices
    valid_mask = (users >= 0) & (users < ground_truth.size(0)) & \
                (items >= 0) & (items < ground_truth.size(1))
    
    if valid_mask.sum() == 0:
        logger.warning("No valid user-item pairs found in test data")
        return 0.0, 0.0, 0.0, {}, {}, {}
    
    users = users[valid_mask]
    items = items[valid_mask]
    ground_truth[users, items] = True

    # Get top-k recommendations
    topk_values, topk_index = logits.topk(k, dim=1)

    # Count test items per user
    user_counts = torch.bincount(users, minlength=logits.size(0)).to(device)

    # Calculate hits for each user
    hits = torch.zeros(logits.size(0), k, dtype=torch.bool, device=device)
    for user_idx in range(logits.size(0)):
        if user_counts[user_idx] > 0:
            hits[user_idx] = ground_truth[user_idx, topk_index[user_idx]]

    # Calculate metrics
    precision = hits.sum(dim=1).float() / k
    recall = hits.sum(dim=1).float() / user_counts.clamp(min=1).float()
    
    # NDCG calculation
    log_weights = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float, device=device))
    dcg = (hits.float() * log_weights).sum(dim=1)

    # Calculate IDCG
    idcg = torch.zeros_like(dcg)
    for i, count in enumerate(user_counts):
        count = min(k, int(count))
        if count > 0:
            idcg[i] = log_weights[:count].sum()

    ndcg = dcg / idcg.clamp(min=1e-8)

    # Filter valid users
    valid_users = user_counts > 0
    if valid_users.sum() == 0:
        logger.warning("No valid users found for evaluation")
        return 0.0, 0.0, 0.0, {}, {}, {}

    mean_precision = precision[valid_users].mean().item()
    mean_recall = recall[valid_users].mean().item()
    mean_ndcg = ndcg[valid_users].mean().item()

    # Compute diversity and fairness metrics
    diversity_score, user_group = interest_diversity(test_data)

    # Compute fairness deviations
    fair_prec = fairness_deviation(user_group, precision)
    fair_rec = fairness_deviation(user_group, recall)
    fair_ndcg = fairness_deviation(user_group, ndcg)

    # Group-wise performance
    group_metrics = {}
    for gid, group in user_group.items():
        if len(group) > 0:
            group_tensor = torch.tensor(group, device=device)
            group_valid = group_tensor[user_counts[group_tensor] > 0]

            if len(group_valid) == 0:
                group_metrics[gid] = {'precision': 0.0, 'recall': 0.0, 'ndcg': 0.0}
                continue

            group_metrics[gid] = {
                'precision': precision[group_valid].mean().item(),
                'recall': recall[group_valid].mean().item(),
                'ndcg': ndcg[group_valid].mean().item()
            }
        else:
            group_metrics[gid] = {'precision': 0.0, 'recall': 0.0, 'ndcg': 0.0}

    # ILD calculation
    item_emb_np = item_emb.cpu().numpy()
    user_ild_scores = []
    
    for u in range(topk_index.size(0)):
        recommended_items = topk_index[u].cpu().tolist()
        ild = compute_ild(recommended_items, item_emb_np)
        user_ild_scores.append(ild)
    
    user_ild_scores = torch.tensor(user_ild_scores, device=device)
    diversity_gap = fairness_deviation(user_group, user_ild_scores)

    # Group-wise ILD
    group_ild = {}
    for gid, group in user_group.items():
        if len(group) == 0:
            group_ild[gid] = 0.0
            continue
        group_tensor = torch.tensor(group, device=device)
        group_ild[gid] = user_ild_scores[group_tensor].mean().item()

    fairness_metrics = {
        'fairness_precision': fair_prec,
        'fairness_recall': fair_rec,
        'fairness_ndcg': fair_ndcg,
        'diversity_gap': diversity_gap,
    }

    return mean_precision, mean_recall, mean_ndcg, group_metrics, group_ild, fairness_metrics

    #except Exception as e:
    #   logger.error(f"Test error: {e}")
    #    return 0.0, 0.0, 0.0, {}, {}, {}

def create_model(model_name: str, model_arch: str, setup: str, data) -> torch.nn.Module:
    """Factory function to create models with proper error handling."""
    model_params = {
        'model_layer': model_arch,
        'num_nodes': data.num_nodes,
        'num_users': data.num_users,
        #'num_categories':len(data.category),
        'embedding_dim': HYPERPARAMETERS[setup]['embedding_dim'],
        'num_layers': HYPERPARAMETERS[setup]['num_layers'],
    }
    
    model_map = {
        "RecSysGNN": RecSysGNN,
        "MultiInterest": MultiEmbeddingInterest, #emb fits all
        "MultiInterestRecSysGNN": MultiInterestRecSysGNN,
        "MultiPreferenceRecSysGNN": MultiPreferenceRecSysGNN,
        "FairRecSysGNN": FairRecSysGNN,
    }
    
    if model_name not in model_map:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model_map[model_name](**model_params)

def save_experiment_config(config: Dict, filepath: str):
    """Save experiment configuration to JSON file."""
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)

def run_experiment(dataset_name: str, setup: str, model_name: str, model_arch: str, 
                  data, train_data, val_data, test_data, run_id: int = 0) -> Dict[str, Any]:
    """Enhanced experiment runner with better logging and error handling."""
    device = setup_device()
    
    # Create data loader
    #try:
    loader = get_loader(train_data, HYPERPARAMETERS[setup]['batch_size'], 
                        HYPERPARAMETERS[setup]['num_neighbors'])
    #except Exception as e:
    #    logger.error(f"Failed to create data loader: {e}")
    #    raise
    
    logger.info(f'Running experiment: {model_name} with {model_arch} on {dataset_name}')
    
    # Create model
    model = create_model(model_name, model_arch, setup, data).to(device)
    
    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=HYPERPARAMETERS[setup]['lr'], 
        weight_decay=HYPERPARAMETERS[setup]['weight_decay']
    )
    
    # Setup model checkpoint path
    model_path = osp.join(checkpoint_dir, f"{dataset_name}_{model_name}_{setup}_{model_arch}_run{run_id}.pth")
    
    # Initialize best metrics
    best_metrics = {
        'recall': -math.inf,
        'precision': 0.0,
        'ndcg': 0.0,
        'group_metrics': {},
        'group_ild': {},
        'fairness_metrics': {
            'fairness_precision': 0.0,
            'fairness_recall': 0.0,
            'fairness_ndcg': 0.0,
            'diversity_gap': 0.0,
        }
    }
    
    patience_counter = 0
    training_history = []
    
    for epoch in range(1, HYPERPARAMETERS[setup]['epochs'] + 1):
        torch.cuda.empty_cache()
        
        # Training phase
        #try:
        loss = train(model, setup, optimizer, loader, device)
        #except Exception as e:
        #    logger.error(f"Training failed at epoch {epoch}: {e}")
        #    break
        
        # Validation phase
        #try:
        precision, recall, ndcg, group_metrics, group_ild, fairness_metrics = test(
                model, val_data, HYPERPARAMETERS[setup]['k']
            )
        #except Exception as e:
        #    logger.error(f"Validation failed at epoch {epoch}: {e}")
        #   break
        
        # Record training history
        training_history.append({
            'epoch': epoch,
            'loss': loss,
            'precision': precision,
            'recall': recall,
            'ndcg': ndcg,
            'fairness_precision': fairness_metrics['fairness_precision'],
            'fairness_recall': fairness_metrics['fairness_recall'],
            'fairness_ndcg': fairness_metrics['fairness_ndcg'],
            'diversity_gap': fairness_metrics['diversity_gap'],
        })
        
        patience_counter += 1
        
        # Check for improvement
        if recall > best_metrics['recall']:
            best_metrics.update({
                'recall': recall,
                'precision': precision,
                'ndcg': ndcg,
                'group_metrics': group_metrics,
                'group_ild': group_ild,
                'fairness_metrics': fairness_metrics
            })
            
            # Save checkpoint
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'best_recall': recall,
                'hyperparameters': HYPERPARAMETERS[setup],
                'training_history': training_history,
            }, model_path)
            
            logger.info(f"New best model saved at epoch {epoch} with recall: {recall:.4f}")
            patience_counter = 0

        # Logging every 30 epochs
        if epoch % 30 == 0:
            logger.info(f'Epoch {epoch}: Loss={loss:.4f}, Precision@20={precision:.4f}, '
                       f'Recall@20={recall:.4f}, NDCG@20={ndcg:.4f}')
            
            # Log fairness metrics
            logger.info(f'Fairness - Precision: {fairness_metrics["fairness_precision"]:.4f}, '
                       f'Recall: {fairness_metrics["fairness_recall"]:.4f}, '
                       f'NDCG: {fairness_metrics["fairness_ndcg"]:.4f}, '
                       f'Diversity Gap: {fairness_metrics["diversity_gap"]:.4f}')

        # Early stopping
        if patience_counter > HYPERPARAMETERS[setup]['patience']:
            logger.info(f"Early stopping at epoch {epoch}")
            break
    
    # Load best model for final evaluation
    #try:
    checkpoint = torch.load(model_path, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    #except Exception as e:
    #    logger.warning(f"Failed to load best model: {e}")
    
    # Final evaluation on test data
    torch.cuda.empty_cache()
    precision, recall, ndcg, group_metrics, group_ild, fairness_metrics = test(
        model, test_data, HYPERPARAMETERS[setup]['k']
    )
    
    logger.info(f'Final Test Results - Precision@20: {precision:.4f}, '
               f'Recall@20: {recall:.4f}, NDCG@20: {ndcg:.4f}')
    
    # Prepare results dictionary
    results = {
        "dataset": dataset_name,
        "setup": setup,
        "model": model_name,
        "arch": model_arch,
        "run_id": run_id,
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "fprecision": fairness_metrics['fairness_precision'],
        "frecall": fairness_metrics['fairness_recall'],
        "fndcg": fairness_metrics['fairness_ndcg'],
        "diversity": fairness_metrics['diversity_gap'],
    }
    
    # Add group metrics (ensure we have 4 groups)
    for i in range(4):
        if i in group_metrics:
            results.update({
                f"g{i}precision": group_metrics[i]['precision'],
                f"g{i}recall": group_metrics[i]['recall'],
                f"g{i}ndcg": group_metrics[i]['ndcg'],
            })
        else:
            results.update({
                f"g{i}precision": 0.0,
                f"g{i}recall": 0.0,
                f"g{i}ndcg": 0.0,
            })
    
    return results

def main():
    """Main function with improved organization and error handling."""
    # Experiment configuration
    datasets = ['epinion']#'ml-100k', 'ml-1m', 'animes''cosmetics','RecSysGNN', 
    model_types = ['MultiInterest','MultiInterestRecSysGNN']#,, 'MultiPreferenceRecSysGNN', 'FairRecSysGNN'
    architectures = ['LGCN']#, 'CAGCN', 'ULTRA']
    setups = ['baseline', 'DRO','ARL']
    num_runs = 5
    
    # Create results directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = osp.join(results_dir, f"experiment_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Save experiment configuration
    config = {
        'datasets': datasets,
        'model_types': model_types,
        'architectures': architectures,
        'setups': setups,
        'num_runs': num_runs,
        'hyperparameters': HYPERPARAMETERS,
        'timestamp': timestamp,
    }
    save_experiment_config(config, osp.join(experiment_dir, 'config.json'))
    
    all_results = []
    
    for dataset in datasets:
        logger.info(f"Processing dataset: {dataset}")
        
        #try:
        # Load data
        data, train_data, val_data, test_data = get_data(
            dataset, 
            num_val=0.1, 
            num_test=0.1, 
            supervision_ratio=0.3,
            filepath=DATASET_PATHS[dataset]
        )
        logger.info(f"Data loaded successfully for {dataset}")
            
        #except Exception as e:
        #    logger.error(f"Failed to load data for {dataset}: {e}")
        #   continue
        
                     
        for model_type in model_types:
            for arch in architectures:
                for setup in setups:
                    logger.info(f"Running setup: {setup}")
                    run_results = []
                    for run in range(num_runs):
                        logger.info(f"Run {run + 1}/{num_runs}")
                        #try:
                        logger.info(f"Training {model_type} with {arch} architecture")
                        
                        result = run_experiment(
                            dataset, setup, model_type, arch, 
                            data, train_data, val_data, test_data, run
                        )
                        run_results.append(result) 
                        #except Exception as e:
                        #    logger.error(f"✗ {model_type} with {arch}: FAILED - {e}")
                        #    continue
                    
                    
                    # Save results for all runs for model_type, arch and setup
                    if run_results:
                        df = pd.DataFrame(run_results)

                        # Compute average values
                        precision = df['precision'].mean()
                        recall = df['recall'].mean()
                        ndcg = df['ndcg'].mean()

                        # Fairness metrics (assuming they exist in every run_result dict)
                        fprecision = df['fprecision'].mean()
                        frecall = df['frecall'].mean()
                        fndcg = df['fndcg'].mean()
                        diversity = df['diversity'].mean()

                        # Create average result object
                        result_avg = {
                            "dataset": dataset,
                            "setup": setup,
                            "model": model_type,
                            "arch": arch,
                            "run_id": -1,  # Indicates averaged result
                            "precision": precision,
                            "recall": recall,
                            "ndcg": ndcg,
                            "fprecision": fprecision,
                            "frecall": frecall,
                            "fndcg": fndcg,
                            "diversity": diversity,
                        }

                        # Append to final result list
                        all_results.append(result_avg)

                        # Add to DataFrame as a new row
                        df = pd.concat([df, pd.DataFrame([result_avg])], ignore_index=True)
                                            
                        filename = f'{dataset}_{model_type}_{arch}_{setup}_run{run}_results.csv'
                        filepath = osp.join(experiment_dir, filename)
                        df.to_csv(filepath, index=False)
                        logger.info(f"Results saved to {filepath}")

        
        logger.info(f"✓ {model_type} with {arch}: SUCCESS")
    
    # Save all results
    if all_results:
        df_all = pd.DataFrame(all_results)
        all_results_path = osp.join(experiment_dir, 'all_results.csv')
        df_all.to_csv(all_results_path, index=False)
        logger.info(f"All results saved to {all_results_path}")
        
        # Generate summary statistics
        summary = df_all.groupby(['dataset', 'setup', 'model', 'arch']).agg({
            'precision': ['mean', 'std'],
            'recall': ['mean', 'std'],
            'ndcg': ['mean', 'std'],
            'fprecision': ['mean', 'std'],
            'frecall': ['mean', 'std'],
            'fndcg': ['mean', 'std'],
        }).round(4)
        
        summary_path = osp.join(experiment_dir, 'summary_results.csv')
        summary.to_csv(summary_path)
        logger.info(f"Summary statistics saved to {summary_path}")
    
    logger.info("Experiment completed successfully!")

if __name__ == "__main__":
    main()