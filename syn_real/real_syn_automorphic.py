import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import os
import sys
import random
import argparse
import numpy as np
import torch
import networkx as nx
import matplotlib.pyplot as plt
import scipy.sparse as sp
from torch_sparse import SparseTensor
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import (
    to_networkx
)
from torch.utils.data import DataLoader
import re
from automorphism import run_wl_test_and_group_nodes, compute_automorphism_metrics
from baselines.gnn_utils import (GCN, 
                                 GAT, 
                                 SAGE, 
                                 GIN, 
                                 MF, 
                                 DGCNN, 
                                 GCN_seal, 
                                 SAGE_seal, 
                                 DecoupleSEAL, 
                                 mlp_score, 
                                 dot_product, 
                                 ChebGCN, 
                                 MixHopGCN,
                                 )
from syn_real.gnn_utils  import evaluate_hits, evaluate_auc, evaluate_mrr
from syn_real.gnn_utils import (
    get_root_dir, 
    get_logger, 
    get_config_dir, 
    Logger, 
    init_seed
)
import networkx as nx

from torch_geometric.utils import to_scipy_sparse_matrix

from numpy.linalg import eig,eigh

from torch_geometric.utils import train_test_split_edges, to_undirected
import copy
import torch
import argparse
from baselines.gnn_utils import get_root_dir, get_logger, get_config_dir, Logger, init_seed, save_emb
from torch_sparse import SparseTensor

from torch_geometric.datasets import Planetoid 
from ogb.linkproppred import Evaluator, PygLinkPropPredDataset
from graphgps.utility.utils import mvari_str2csv
from syn_real_generator import extract_induced_subgraph, use_lcc, perturb_disjoint, generate_perturbed_graph
import wandb


# python syn_command1.py --data_name Cora --gnn_model GCN --dropout 0.3 --l2 1e-4 --num_layers 1 --num_layers_predictor 3 --hidden_channels 128 --epochs 9999 --kill_cnt 10 --eval_steps 5 --runs 5

#
# python real_syn_automorphic.py --data_name Cora --gnn_model GCN --lr 0.01 --dropout 0.3 --l2 1e-4 --num_layers 1 --num_layers_predictor 3 --hidden_channels 128 --epochs 9999 --kill_cnt 10 --eval_steps 5 --batch_size 1024 --runs 5
# python real_syn_automorphic.py --data_name ogbl-ddi --gnn_model GCN --lr 0.01 --dropout 0.3 --l2 1e-4 --num_layers 1 --num_layers_predictor 3 --hidden_channels 128 --epochs 9999 --kill_cnt 10 --eval_steps 5 --batch_size 1024 
# Cora
# intra ratio has no effect on Cora
# inter ratio has a big effect on Cora
# inter_ratios = [0.1] # Try also: 0.1–0.9
# intra_ratios = [0.5]    # Fixed intra ratio
# total_edges_list = [0.2, 1, 4, 7, 12, 18, 28]*250 # Will be scaled × 10^3


# python real_syn_automorphic.py --data_name Cora --gnn_model GCN --lr 0.01 --dropout 0.3 --l2 1e-4 --num_layers 1 --num_layers_predictor 3 --hidden_channels 128 --epochs 9999 --kill_cnt 10 --eval_steps 5 --batch_size 1024 --runs 5

# Citeseer
# inter_ratios = [0.1] # Try also: 0.1–0.9
# intra_ratios = [0.5]    # Fixed intra ratio
# total_edges_list = [0.2, 1, 2, 3, 4, 5, 7, 8, 10, 14] * 1000


# DDI
# inter_ratios = [0.5]  # Try also: 0.1–0.9
# intra_ratios = [0.5]    
# total_edges_list =  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 1


dir_path = get_root_dir()
log_print = get_logger('testrun', 'log', get_config_dir())
DATASET_PATH = '/hkfs/work/workspace/scratch/cc7738-rebuttal/Universal-MP/baselines/dataset'

PT_LIST = [f"plots/Citeseer/processed_graph_inter0.5_intra0.5_edges1000_auto0.7200_norm1_0.7676.pt"]
    
    
def load_deepwalk_embedding(dataset_name, dim=64, num_nodes=None):
    """
    加载DeepWalk embedding
    
    Args:
        dataset_name: 数据集名称 (Cora, Citeseer)
        dim: embedding维度 (64, 128, 256)
        num_nodes: 如果提供，则使用这个作为预期的节点数量，否则使用已知数据集的默认值
    
    Returns:
        torch.Tensor: DeepWalk embedding张量
    """
    import pickle
    import os
    import torch
    
    path = f"/home/robot/Downloads/graph-neural-pde-main/data/pos_encodings/{dataset_name}_DW{dim}.pkl"
    print(f"加载DeepWalk embedding: {path}")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"无法找到DeepWalk embedding文件: {path}")
    
    try:
        with open(path, "rb") as f:
            embedding_data = pickle.load(f)
        
        # DeepWalk embedding可能以字典格式存储，需要获取数据部分
        if isinstance(embedding_data, dict) and "data" in embedding_data:
            embedding_data = embedding_data["data"]
        
        # 获取预期节点数
        expected_sizes = {
            'Cora': 2708,
            'Citeseer': 3327,
            'PubMed': 19717
        }
        
        # 如果提供了节点数，优先使用它
        if num_nodes is not None:
            expected_size = num_nodes
        elif dataset_name in expected_sizes:
            expected_size = expected_sizes[dataset_name]
        else:
            # 对于未知数据集，先尝试使用嵌入向量的尺寸
            print(f"未知数据集 {dataset_name}，使用嵌入向量的原始尺寸")
            return embedding_data
        
        actual_size = embedding_data.shape[0]
        if actual_size == expected_size:
            print(f"DeepWalk embedding尺寸 ({actual_size}) 与数据集节点数 ({expected_size}) 匹配")

        
        else:
            print(f"DeepWalk embedding尺寸 ({actual_size}) 与数据集节点数 ({expected_size}) 不匹配")
            print("error,not match")


        return embedding_data
        
    except Exception as e:
        print(f"加载DeepWalk embedding出错: {e}")
        print("返回None以便回退到使用原始特征")
        return None
    

# --- 1️⃣ Load Real-World Graph (Cora) ---
def load_real_world_graph(dataset_name="Cora", use_deepwalk=False, deepwalk_dim=64, use_laplacian=False, use_random_feature=False, random_feature_dim=64):
    """
    Load a real-world graph dataset (e.g., Cora) from PyTorch Geometric.
    Args:
        dataset_name (str): The dataset name (default: "Cora").
        use_deepwalk (bool): 是否使用DeepWalk embedding
        deepwalk_dim (int): DeepWalk embedding维度
        use_laplacian (bool): 是否使用拉普拉斯特征
        use_random_feature (bool): 是否使用随机特征
        random_feature_dim (int): 随机特征的维度
    Returns:
        Data: PyTorch Geometric Data object.
    """
    if dataset_name in ['Cora', 'Citeseer', 'PubMed']:
        dataset = Planetoid(root='/tmp/' + dataset_name, name=dataset_name)
        data = dataset[0]  
        
        # 使用DeepWalk embedding
        if use_deepwalk:
            try:
                # 传递数据集的节点数给加载函数
                dw_emb = load_deepwalk_embedding(dataset_name, deepwalk_dim, data.num_nodes)
                
                # 如果成功加载了embedding
                if dw_emb is not None:
                    # 连接原始特征和DeepWalk特征
                    if hasattr(data, 'x') and data.x is not None:
                        data.x = torch.cat([data.x, dw_emb], dim=1)
                        print(f"结合原始特征和DeepWalk特征，最终特征维度: {data.x.shape}")
                    else:
                        data.x = dw_emb
                else:
                    print("使用原始特征继续...")
            except Exception as e:
                print(f"使用DeepWalk embedding时出错: {e}")
                print("使用原始特征继续...")
                
        if use_laplacian:
            print("使用use_laplacian")
            eigenvalues, eigenvectors = data_to_eig(data, dataset_name)
            # 将numpy数组转换为PyTorch张量
            if isinstance(eigenvectors, np.ndarray):
                eigenvectors = torch.from_numpy(eigenvectors).float()
            eigenvectors = torch.abs(eigenvectors)
            data.x = torch.cat([data.x, eigenvectors], dim=1)
            print(f"添加拉普拉斯特征后，特征维度: {data.x.shape}")
            
        if use_random_feature:
            print("使用随机特征")
            # 生成随机特征
            random_features = torch.randn(data.num_nodes, random_feature_dim)
            # 标准化随机特征
            random_features = (random_features - random_features.mean(dim=0)) / (random_features.std(dim=0) + 1e-5)
            random_features = random_features * 0.1  # 减小随机特征的影响
            data.x = torch.cat([data.x, random_features], dim=1)
            print(f"添加随机特征后，特征维度: {data.x.shape}")

    elif dataset_name.startswith('ogbl'):
        data = extract_induced_subgraph()
        data.x = torch.diag(torch.arange(data.num_nodes).float())
        print(f"before data {data}")
        print(f"after lcc {data}")
        print(data.x)
    return data


# --- 2️⃣ Create Disjoint Graph Copies & Merge ---
def create_disjoint_graph(data):
    """
    Creates two disjoint copies of a real-world graph (e.g., Cora).
    Args:
        data (Data): PyG Data object representing the original graph.
    Returns:
        Data: PyG Data object representing the new merged graph.
    """
    num_nodes = data.num_nodes
    G = to_networkx(data, to_undirected=True)
    G2 = nx.relabel_nodes(G, lambda x: x + num_nodes)
    merged_graph = nx.compose(G, G2)
    merged_edge_index = torch.tensor(list(merged_graph.edges)).mT

    if hasattr(data, "x") and data.x is not None:
        # 检查并处理特征中的NaN值
        if torch.isnan(data.x).any():
            print("警告: 在原始特征中发现NaN值，将它们替换为0")
            data.x = torch.nan_to_num(data.x, nan=0.0)
        merged_x = torch.cat([data.x, data.x], dim=0)
    merged_data = Data(edge_index=merged_edge_index, num_nodes=2 * num_nodes)
    if hasattr(data, "x") and data.x is not None:
        merged_data.x = merged_x  
    return merged_data


# --- 3️⃣ Add Controllable Random Edges ---
def add_random_edges(graph_data, inter_ratio=0.5, intra_ratio=0.5, total_edges=1000):
    """
    Adds random edges between and within two graph copies in a controlled way.

    Args:
        graph_data (Data): The graph structure (PyG format).
        inter_ratio (float): Fraction of edges to add **between** the two graph copies.
        intra_ratio (float): Fraction of edges to add **within** each graph copy.
        total_edges (int): Total number of random edges to add.

    Returns:
        Data: Graph with additional edges.
    """
    num_nodes = graph_data.num_nodes // 2 
    inter_edges = int(total_edges * inter_ratio)
    intra_edges = total_edges - inter_edges  
    inter_edges_list = [
        (random.randint(0, num_nodes - 1), random.randint(num_nodes, 2 * num_nodes - 1))
        for _ in range(inter_edges)
    ]
    intra_edges_list = []
    for _ in range(intra_edges):
        copy = random.choice([0, 1]) 
        base_offset = num_nodes * copy 
        u, v = random.sample(range(base_offset, base_offset + num_nodes), 2)
        intra_edges_list.append((u, v))
        
    new_edges = torch.tensor(inter_edges_list + intra_edges_list, dtype=torch.long).T
    updated_edge_index = torch.cat([graph_data.edge_index, new_edges], dim=1)
    return Data(edge_index=updated_edge_index, num_nodes=graph_data.num_nodes, x=graph_data.x)


def plot_group_size_distribution(group_sizes, args, file_name):
    """ 
    Plots the group size distribution with log-log scaling.
    
    Parameters:
        group_sizes (list): Sizes of automorphism groups.
        args (argparse.Namespace): Arguments containing dataset name.
    """
    # Not readable
    # plt.figure()
    # plt.plot(group_sizes)
    # plt.xscale('log')
    # plt.yscale('log')
    # plt.xlabel("Group Index (log scale)")
    # plt.ylabel("Group Size (log scale)")
    # plt.title("Group Size Distribution (Log-Log Scale)")
    # plt.savefig(f'plots/{args.data_name}/group_size_{args.data_name}.png')
    # plt.close()

    plt.figure()
    plt.plot(np.log1p(group_sizes))
    plt.xlabel("Group Index (log scale)")
    plt.ylabel("Group Size (log scale)")
    plt.title("Group Size Distribution (Log-Log Scale)")
    plt.savefig(file_name)
    plt.close()
    

def plot_histogram_group_size(group_sizes, metrics_before, args):
    """ 
    Plots a histogram of group sizes.
    
    Parameters:
        group_sizes (list): Sizes of automorphism groups.
        metrics_before (dict): Dictionary containing WL test metrics.
        args (argparse.Namespace): Arguments containing dataset name.
    """
    plot_dir = f'plots/{args.data_name}'
    os.makedirs(plot_dir, exist_ok=True)
    plt.figure(figsize=(6, 4))
    counts, bins, _ = plt.hist(group_sizes, bins=20, edgecolor='black', alpha=0.75, density=True)
    counts = counts * 100 * np.diff(bins)
    plt.bar(bins[:-1], counts, width=np.diff(bins), edgecolor='black', alpha=0.75)
    plt.xlabel("Group Size")
    plt.ylabel("Frequency")
    plt.title(f"Histogram of Group Sizes {metrics_before['A_r_norm_1']}")
    save_path = f'{plot_dir}/hist_group_size_{args.data_name}.png'
    plt.savefig(save_path)
    plt.close()
    # print(f"Saved to {save_path}")
    # print(f"Automorphism fraction before adding random edges: {metrics_before}")



def plot_graph_visualization(graph_data, node_labels, args, save_path):
    """ 
    Plots a general visualization of the graph using WL-based node coloring.
    
    Parameters:
        graph_data (torch_geometric.data.Data): The input graph data.
        node_labels (list or array): Node labels for coloring.
        args (argparse.Namespace): Arguments containing dataset name.
    """
    plt.figure(figsize=(6, 6))
    G = to_networkx(graph_data, to_undirected=True)
    nx.draw(G, node_size=10, font_size=8, cmap='Set1', node_color=node_labels, edge_color="gray")
    plt.title("Graph Visualization with WL-based Node Coloring")
    plt.savefig(save_path)
    plt.close()


def plot_histogram_group_size_log_scale(group_sizes, metrics_before, args, save_path):
    """ 
    Plots a histogram of group sizes with log scale on both axes.
    
    Parameters:
        group_sizes (list): Sizes of automorphism groups.
        metrics_before (dict): Dictionary containing WL test metrics.
        args (argparse.Namespace): Arguments containing dataset name.
    """

    plt.figure(figsize=(6, 4))
    counts, bins, _ = plt.hist(group_sizes, bins=20, edgecolor='black', alpha=0.75, density=True)
    counts = counts * 100 * np.diff(bins)
    plt.bar(bins[:-1], counts, width=np.diff(bins), edgecolor='black', alpha=0.75)
    plt.yscale('log') 
    plt.xlabel("Group Size (log scale)")
    plt.ylabel("Frequency (log scale)")
    plt.title(f"Histogram of Group Sizes {metrics_before['A_r_norm_1']}")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved to {save_path}")
    print(f"Automorphism fraction before adding random edges: {metrics_before}")
    
    
def parse_args():
    parser = argparse.ArgumentParser(description='homo')
    parser.add_argument('--data_name', type=str, default="Cora")
    parser.add_argument('--neg_mode', type=str, default='equal')
    parser.add_argument('--gnn_model', type=str, default='MixHopGCN')
    parser.add_argument('--score_model', type=str, default='mlp_score')
    parser.add_argument('--pt_path', default=f"plots/Citeseer/processed_graph_inter0.5_intra0.5_edges1000_auto0.7200_norm1_0.7676.pt",
                        type=str)
    ##gnn setting
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--num_layers_predictor', type=int, default=3)
    parser.add_argument('--hidden_channels', type=int, default=128)
    parser.add_argument('--gnnout_hidden_channels', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--eval_metric', type=str, default='AUC')
    
    ### train setting
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--eval_steps', type=int, default=1)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--kill_cnt',           dest='kill_cnt',      default=20,    type=int,       help='early stopping')
    parser.add_argument('--output_dir', type=str, default='output_test')
    parser.add_argument('--l2',		type=float,             default=0.0,			help='L2 Regularization for Optimizer')
    parser.add_argument('--seed', type=int, default=999)

    parser.add_argument('--save', action='store_true', default=False)
    parser.add_argument('--use_saved_model', action='store_true', default=False)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--log_steps', type=int, default=1)
    parser.add_argument('--use_valedges_as_input', action='store_true', default=False)
    parser.add_argument('--remove_edge_aggre', action='store_true', default=False)
    parser.add_argument('--name_tag', type=str, default='')
    parser.add_argument('--gin_mlp_layer', type=int, default=2)
    parser.add_argument('--gat_head', type=int, default=1)
    parser.add_argument('--cat_node_feat_mf', default=False, action='store_true')
    parser.add_argument('--cat_n2v_feat', default=False, action='store_true')
    parser.add_argument('--test_batch_size', type=int, default=1024 * 64 ) 
    parser.add_argument('--use_hard_negative', default=False, action='store_true')
    parser.add_argument('--wandb_log', default=False, action='store_true')
    parser.add_argument('--metric', type=str, default='AUC')
    parser.add_argument('--inter_ratio', type=float, required=False, help='Inter ratio', default=0.5)
    parser.add_argument('--intra_ratio', type=float, required=False, help='Intra ratio', default=0.5)
    parser.add_argument('--total_edges', type=int, required=False, help='Total edges', default=1000)

    ###buddy
    parser.add_argument('--use_RA', action='store_true', help='是否使用资源分配特征')
    parser.add_argument('--add_normed_features', action='store_true', help='是否添加归一化特征')
    parser.add_argument('--max_hash_hops', type=int, default=2, help='最大哈希跳数')
    parser.add_argument('--hll_p', type=int, default=8, help='hyperloglog精度参数')
    parser.add_argument('--minhash_num_perm', type=int, default=128, help='minhash置换数量')
    parser.add_argument('--feature_prop', type=str, default='gcn', help='特征传播方式')
    parser.add_argument('--floor_sf', action='store_true', help='是否对子图特征取下界为0')
    parser.add_argument('--use_zero_one', action='store_true', help='是否使用(0,1)和(1,0)邻居计数')
    
    
    ##deepwalk
    parser.add_argument('--use_deepwalk', action='store_false', default=False,
                        help='是否使用DeepWalk embedding')
    parser.add_argument('--deepwalk_dim', type=int, default=64, 
                        choices=[64, 128, 256],
                        help='DeepWalk embedding维度')
    parser.add_argument('--combine_features', action='store_true', default=True,
                        help='是否将原始特征与DeepWalk特征结合')

    parser.add_argument('--use_laplacian', action='store_false', default=False,
                        help='是否使用拉普拉斯特征')
    
    parser.add_argument('--use_random_feature', action='store_false', default=False,
                        help='是否使用随机特征')
    parser.add_argument('--random_feature_dim', type=int, default=64,
                        help='随机特征的维度')
    
    ## DropEdge, DropNode, DropPath
    parser.add_argument('--dropedge', type=float, default=0,
                        help='DropEdge probability: drop rate for edges (default: 0.1, drop 10%%)')
    parser.add_argument('--dropnode', type=float, default=0,
                        help='DropNode probability: drop rate for nodes (default: 0.1, drop 10%%)')
    parser.add_argument('--droppath', type=float, default=0,
                        help='DropPath probability: drop rate for paths (default: 0.1, drop 10%%)')
    
    args = parser.parse_args()
    
    
    
    # print('cat_node_feat_mf: ', args.cat_node_feat_mf)
    # print('use_val_edge:', args.use_valedges_as_input)
    # print('use_hard_negative: ',args.use_hard_negative)
    # print(args)
    return args
 
def data_to_eig(data, dataset_name):
    """计算图数据的拉普拉斯特征向量
    
    Args:
        data: PyG数据对象
        dataset_name: 数据集名称，用于保存和加载特定数据集的特征向量
        
    Returns:
        eigenvalues, eigenvectors: 特征值和特征向量
    """
    # 使用数据集名称来命名文件，避免不同数据集间的冲突
    eigenvalues_file = f'{dataset_name}_eigenvalues.npy'
    eigenvectors_file = f'{dataset_name}_eigenvectors.npy'
    
    if os.path.exists(eigenvalues_file) and os.path.exists(eigenvectors_file):
        print(f"加载已保存的{dataset_name}拉普拉斯特征...")
        eigenvalues = np.load(eigenvalues_file)
        eigenvectors = np.load(eigenvectors_file)
    else:
        print(f"计算{dataset_name}的拉普拉斯特征...")
        adj = to_scipy_sparse_matrix(data.edge_index).todense()
        nnodes = adj.shape[0]
        
        # 计算节点度数
        D_vec = np.sum(adj, axis=1).A1
        
        # 处理孤立节点（度数为0）
        zero_deg_mask = D_vec == 0
        if np.any(zero_deg_mask):
            print(f"警告: 发现{np.sum(zero_deg_mask)}个孤立节点，将为它们分配小的度数值")
            D_vec[zero_deg_mask] = 1e-6  # 为孤立节点分配一个小的度数
            
        # 计算归一化拉普拉斯矩阵
        D_vec_invsqrt_corr = 1 / np.sqrt(D_vec)
        D_invsqrt_corr = np.diag(D_vec_invsqrt_corr)
        L = np.eye(nnodes) - D_invsqrt_corr @ adj @ D_invsqrt_corr
        
        # 计算特征值和特征向量
        eigenvalues, eigenvectors = eigh(L)
        
        # 处理可能出现的NaN值
        if np.isnan(eigenvectors).any():
            print("警告: 特征向量中有NaN值，将它们替换为0")
            eigenvectors = np.nan_to_num(eigenvectors, nan=0.0)

        np.save(eigenvalues_file, eigenvalues)
        np.save(eigenvectors_file, eigenvectors)
        print(f"保存{dataset_name}拉普拉斯特征完成")

    return eigenvalues, eigenvectors

def randomsplit(data, val_ratio: float = 0.05, test_ratio: float = 0.15):
    def removerepeated(ei):
        ei = to_undirected(ei)
        ei = ei[:, ei[0]<ei[1]]
        return ei
    data.num_nodes = data.x.shape[0]
    
    data = train_test_split_edges(data, test_ratio, test_ratio)
    split_edge = {'train': {}, 'valid': {}, 'test': {}}
    
    num_val = int(data.val_pos_edge_index.shape[1] * val_ratio/test_ratio)
    data.val_pos_edge_index = data.val_pos_edge_index[:, torch.randperm(data.val_pos_edge_index.shape[1])]
    split_edge['train']['edge'] = removerepeated(
        torch.cat((data.train_pos_edge_index, data.val_pos_edge_index[:, :-num_val]), dim=-1)).t()
    split_edge['valid']['edge'] = removerepeated(data.val_pos_edge_index[:, -num_val:]).t()
    split_edge['valid']['edge_neg'] = removerepeated(data.val_neg_edge_index).t()
    split_edge['test']['edge'] = removerepeated(data.test_pos_edge_index).t()
    split_edge['test']['edge_neg'] = removerepeated(data.test_neg_edge_index).t()
    return split_edge

    
    
def data2dict(data, splits, data_name) -> dict:
    #TODO test with all ogbl-datasets, start with collab
    if data_name in ['Cora', 'Citeseer', 'Pubmed', 'Computers', 'Photo', 'ogbl-ddi']:
        datadict = {}
        datadict.update({'adj': data.adj_t})
        datadict.update({'train_pos': splits['train']['edge']})
        # datadict.update({'train_neg': splits['train']['edge_neg']})
        datadict.update({'valid_pos': splits['valid']['edge']})
        datadict.update({'valid_neg': splits['valid']['edge_neg']})
        datadict.update({'test_pos': splits['test']['edge']})
        datadict.update({'test_neg': splits['test']['edge_neg']})   
        datadict.update({'train_val': torch.cat([splits['valid']['edge'], splits['train']['edge']])})
        datadict.update({'x': data.x}) 
    else:
        raise ValueError('data_name not supported')
    return datadict


def dropedge_sampler(adj: SparseTensor, drop_rate: float, training: bool = True):
    """
    Randomly drop edges based on drop rate.
    Based on DropEdgePlus randomedge_sampler.
    
    Args:
        adj: SparseTensor adjacency matrix
        drop_rate: Fraction of edges to drop (0.0 to 1.0), like dropout
        training: Whether in training mode
    
    Returns:
        SparseTensor: Sampled adjacency matrix
    """
    if drop_rate <= 0.0 or not training:
        return adj
    
    # Get edge indices from SparseTensor
    row, col, edge_weight = adj.coo()
    num_edges = row.size(0)
    
    if num_edges == 0:
        return adj
    
    # Calculate how many edges to keep (1 - drop_rate)
    keep_rate = 1.0 - drop_rate
    preserve_nnz = int(num_edges * keep_rate)
    if preserve_nnz >= num_edges or preserve_nnz == 0:
        return adj
    
    perm = torch.randperm(num_edges, device=row.device)
    perm = perm[:preserve_nnz]
    
    # Create new edge indices and weights
    new_row = row[perm]
    new_col = col[perm]
    if edge_weight is not None:
        new_edge_weight = edge_weight[perm]
    else:
        new_edge_weight = None
    
    # Create new SparseTensor (will be on same device as row/col)
    new_adj = SparseTensor(
        row=new_row,
        col=new_col,
        value=new_edge_weight,
        sparse_sizes=adj.sizes()
    ).coalesce()
    
    return new_adj


def drop_path(x: torch.Tensor, drop_rate: float = 0.0, training: bool = True) -> torch.Tensor:
    """
    DropPath: randomly zeroes out entire paths based on drop rate.
    
    Args:
        x: Input tensor [batch_size, ...]
        drop_rate: Probability of dropping the path (0.0 to 1.0), like dropout
        training: Whether in training mode
    
    Returns:
        torch.Tensor: Output tensor with dropped paths
    """
    if drop_rate <= 0.0 or not training:
        return x
    
    # Calculate keep probability (1 - drop_rate)
    keep_prob = 1.0 - drop_rate
    
    # Create mask with same shape as x for broadcasting
    # For node features: [num_nodes, feature_dim]
    if x.dim() == 2:
        mask = x.new_empty(x.shape[0], 1).bernoulli_(keep_prob)
    else:
        # For other shapes, create appropriate mask
        mask_shape = [x.shape[0]] + [1] * (x.dim() - 1)
        mask = x.new_empty(mask_shape).bernoulli_(keep_prob)
    
    x_scaled = x / keep_prob
    return x_scaled * mask


def train(model, score_func, train_pos, x, optimizer, batch_size, args=None):
    model.train()
    score_func.train()

    # train_pos = train_pos.transpose(1, 0)
    total_loss = total_examples = 0
    
    # Get drop parameters from args (drop rates, like dropout)
    dropedge_rate = args.dropedge
    # dropnode_rate is now handled inside the model's forward method
    droppath_rate = args.droppath

    for perm in DataLoader(range(train_pos.size(0)), batch_size,
                           shuffle=True):
        optimizer.zero_grad()
        num_nodes = x.size(0)
        ######################### remove loss edges from the aggregation
        mask = torch.ones(train_pos.size(0), dtype=torch.bool).to(train_pos.device)
        mask[perm] = 0
        train_edge_mask = train_pos[mask].transpose(1,0)

        train_edge_mask = torch.cat((train_edge_mask, train_edge_mask[[1,0]]),dim=1)

        edge_weight_mask = torch.ones(train_edge_mask.size(1)).to(torch.float).to(train_pos.device)
        x_batch = x.to(train_pos.device)
        
        # Note: DropNode is now applied inside the model's forward method
        # No need to apply it here anymore
        
        adj = SparseTensor.from_edge_index(train_edge_mask, edge_weight_mask, [num_nodes, num_nodes]).to(train_pos.device)
        
        # Apply DropEdge: randomly drop edges from adjacency matrix
        adj = dropedge_sampler(adj, dropedge_rate, training=model.training)
        
        h = model(x_batch, adj)
        
        # Apply DropPath: randomly zero out paths
        h = drop_path(h, droppath_rate, training=model.training)
        
        edge = train_pos[perm].t()
        pos_out = score_func(h[edge[0]], h[edge[1]])
        pos_loss = -torch.log(pos_out + 1e-15).mean()
        # Just do some trivial random sampling.
        edge = torch.randint(0, num_nodes, edge.size(), dtype=torch.long,
                             device=h.device)
        neg_out = score_func(h[edge[0]], h[edge[1]])
        neg_loss = -torch.log(1 - neg_out + 1e-15).mean()
        loss = pos_loss + neg_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(score_func.parameters(), 1.0)
        optimizer.step()
        num_examples = pos_out.size(0)
        total_loss += loss.item() * num_examples
        total_examples += num_examples
    return total_loss / total_examples



@torch.no_grad()
def test_edge(score_func, input_data, h, batch_size):
    # input_data  = input_data.transpose(1, 0)
    # with torch.no_grad():
    preds = []
    for perm  in DataLoader(range(input_data.size(0)), batch_size):
        edge = input_data[perm].t()
        preds += [score_func(h[edge[0]], h[edge[1]]).cpu()]
    pred_all = torch.cat(preds, dim=0)
    return pred_all



@torch.no_grad()
def test(model, score_func, data, x, evaluator_hit, evaluator_mrr, batch_size):
    model.eval()
    score_func.eval()
    # adj_t = adj_t.transpose(1,0)
    h = model(x, data['adj'].to(x.device))
    # print(h[0][:10])
    x = h
    pos_train_pred = test_edge(score_func, data['train_val'], h, batch_size)
    neg_valid_pred = test_edge(score_func, data['valid_neg'], h, batch_size)
    pos_valid_pred = test_edge(score_func, data['valid_pos'], h, batch_size)
    pos_test_pred = test_edge(score_func, data['test_pos'], h, batch_size)
    neg_test_pred = test_edge(score_func, data['test_neg'], h, batch_size)
    pos_train_pred = torch.flatten(pos_train_pred)
    neg_valid_pred, pos_valid_pred = torch.flatten(neg_valid_pred),  torch.flatten(pos_valid_pred)
    pos_test_pred, neg_test_pred = torch.flatten(pos_test_pred), torch.flatten(neg_test_pred)
    # print('train valid_pos valid_neg test_pos test_neg', pos_train_pred.size(), pos_valid_pred.size(), neg_valid_pred.size(), pos_test_pred.size(), neg_test_pred.size())
    result = get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_valid_pred, neg_valid_pred, pos_test_pred, neg_test_pred)
    score_emb = [pos_valid_pred.cpu(),neg_valid_pred.cpu(), pos_test_pred.cpu(), neg_test_pred.cpu(), x.cpu()]
    return result, score_emb



def get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_val_pred, neg_val_pred, pos_test_pred, neg_test_pred, args=None):
    result = {}
    k_list = [1, 10, 20, 50, 100]
    
    # 优先使用传入的args参数而非全局变量
    if args is not None and hasattr(args, 'K'):
        custom_k = args.K
        if custom_k not in k_list:
            k_list.append(custom_k)
            k_list.sort()
    result_hit_train = evaluate_hits(evaluator_hit, pos_train_pred, neg_val_pred, k_list)
    result_hit_val = evaluate_hits(evaluator_hit, pos_val_pred, neg_val_pred, k_list)
    result_hit_test = evaluate_hits(evaluator_hit, pos_test_pred, neg_test_pred, k_list)
    for K in k_list:
        result[f'Hits@{K}'] = (result_hit_train[f'Hits@{K}'], result_hit_val[f'Hits@{K}'], result_hit_test[f'Hits@{K}'])
    train_pred = torch.cat([pos_train_pred, neg_val_pred])
    train_true = torch.cat([torch.ones(pos_train_pred.size(0), dtype=int), 
                            torch.zeros(neg_val_pred.size(0), dtype=int)])
    val_pred = torch.cat([pos_val_pred, neg_val_pred])
    val_true = torch.cat([torch.ones(pos_val_pred.size(0), dtype=int), 
                            torch.zeros(neg_val_pred.size(0), dtype=int)])
    test_pred = torch.cat([pos_test_pred, neg_test_pred])
    test_true = torch.cat([torch.ones(pos_test_pred.size(0), dtype=int), 
                            torch.zeros(neg_test_pred.size(0), dtype=int)])
    result_auc_train = evaluate_auc(train_pred, train_true)
    result_auc_val = evaluate_auc(val_pred, val_true)
    result_auc_test = evaluate_auc(test_pred, test_true)
    
    result_mrr_val = evaluate_mrr( evaluator_mrr, pos_val_pred, neg_val_pred.repeat(pos_val_pred.size(0), 1))
    result_mrr_test = evaluate_mrr( evaluator_mrr, pos_test_pred, neg_test_pred.repeat(pos_test_pred.size(0), 1))
    for k in result_mrr_val.keys():
        result[k] = (0, result_mrr_val[k], result_mrr_test[k])

    result['AUC'] = (result_auc_train['AUC'], result_auc_val['AUC'], result_auc_test['AUC'])
    result['AP'] = (result_auc_train['AP'], result_auc_val['AP'], result_auc_test['AP'])
    return result



def get_graph_statistics(G, graph_name="Graph"):
    """Calculate and return statistics of a NetworkX graph."""
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    density = nx.density(G)
    
    # Compute degree statistics
    degrees = [deg for node, deg in G.degree()]
    avg_degree = sum(degrees) / num_nodes if num_nodes > 0 else 0
    min_degree = min(degrees) if degrees else None
    max_degree = max(degrees) if degrees else None
    
    stats = {
        "Graph Name": graph_name,
        "Number of Nodes": num_nodes,
        "Number of Edges": num_edges,
        "Density": density,
        "Average Degree": avg_degree,
        "Min Degree": min_degree,
        "Max Degree": max_degree,
    }
    return stats


def run_training_pipeline(data, metrics, inter, intra, total_edges, args):
    
    data = copy.deepcopy(data)
    G = to_networkx(data)
    stats = get_graph_statistics(G, graph_name=args.data_name)
    print(stats)
    # Set seed for reproducible data splitting based on configuration
    # Use a hash of the configuration to ensure same config gets same split
    import hashlib
    config_str = f"{args.data_name}_{inter}_{intra}_{total_edges}"
    config_hash = int(hashlib.md5(config_str.encode()).hexdigest()[:8], 16) % (2**31)
    torch.manual_seed(config_hash)
    np.random.seed(config_hash)
    random.seed(config_hash)
    # First split the data
    split_edge = randomsplit(data)
    print("Dataset split:")
    for key1 in split_edge:
        for key2 in split_edge[key1]:
            print(key1, key2, split_edge[key1][key2].shape[0])
    # Only use training edges for adjacency matrix to avoid data leakage
    data.edge_index = to_undirected(split_edge["train"]["edge"].t())
    # Create adj_t from training edges only (not from all edges)
    data.adj_t = SparseTensor.from_edge_index(
        data.edge_index, sparse_sizes=(data.num_nodes, data.num_nodes)
    ).to_symmetric().coalesce()
    data = data2dict(data, split_edge, args.data_name)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    x = data['x'].to(device)
    if args.cat_n2v_feat:
        print('cat n2v embedding!!')
        n2v_emb = torch.load(os.path.join(get_root_dir(), 'dataset', args.data_name + '-n2v-embedding.pt'))
        x = torch.cat((x, n2v_emb), dim=-1)
    train_pos = data['train_pos'].to(x.device)
    node_num = x.size(0)
    input_channel = x.size(1)
    
    if args.gnn_model == 'MixHopGCN':
        args.num_layers = 1
        
    # Get dropnode rate from args
    dropnode_rate = getattr(args, 'dropnode', 0.0)
    model = eval(args.gnn_model)(input_channel, args.hidden_channels,
                    args.hidden_channels, args.num_layers, args.dropout, 
                    mlp_layer=args.gin_mlp_layer, head=args.gat_head, 
                    node_num=node_num, cat_node_feat_mf=args.cat_node_feat_mf,  
                    data_name=args.data_name, dropnode_rate=dropnode_rate).to(device)
    
    if args.gnn_model == 'MixHopGCN':
        args.hidden_channels = 3 * args.hidden_channels
    score_func = eval(args.score_model)(args.hidden_channels, args.hidden_channels,
                    1, args.num_layers_predictor, args.dropout).to(device)
    
    eval_metric = args.metric
    evaluator_hit = Evaluator(name='ogbl-collab')
    evaluator_mrr = Evaluator(name='ogbl-citation2')
    loggers = {
        key: Logger(args.runs) for key in [
            'Hits@1', 'Hits@10', 'Hits@20', 'Hits@50', 'Hits@100', 
            'MRR', 'AUC', 'AP', 'mrr_hit1', 'mrr_hit3', 'mrr_hit10', 
            'mrr_hit20', 'mrr_hit50', 'mrr_hit100'
        ]
    }


    args.name_tag = (
        f'{args.data_name}_'
        f'{args.gnn_model}_'
        f'inter{inter:.2f}_'
        f'intra{intra:.2f}_'
        f'total{total_edges:.0f}_'
        f'Orbits_{metrics["Number of Unique Groups (C_auto)"]:.2f}_'
        f'Norm_{metrics["A_r_norm_1"]:.2f}_'
        f'ArScore_{metrics["automorphism_score"]:.2f}'
    )

    # for batch_size, lr in itertools.product(hyperparams['batch_size'], hyperparams['lr']):
    #     args.batch_size = batch_size
    #     args.lr = lr
    
    for run in range(args.runs):
        if args.wandb_log:
            wandb.init(
                project=f"{args.data_name}_",
                name=f"{args.data_name}_{args.gnn_model}_{args.score_model}_{args.name_tag}_{args.runs}"
            )
            wandb.config.update(args)
        print(f'#################################          Run {run}          #################################')
        seed = args.seed if args.runs == 1 else run
        print('seed:', seed)
        init_seed(seed)
        save_path = os.path.join(
            args.output_dir,
            f'lr{args.lr}_drop{args.dropout}_l2{args.l2}_numlayer{args.num_layers}_'
            f'numPredlay{args.num_layers_predictor}_numGinMlplayer{args.gin_mlp_layer}_'
            f'dim{args.hidden_channels}_best_run_{seed}'
        )
        model.reset_parameters()
        score_func.reset_parameters()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(score_func.parameters()),
            lr=args.lr,
            weight_decay=args.l2
        )
        best_valid, best_test, kill_cnt, step = 0, 0, 0, 0
        for epoch in range(1, args.epochs + 1):
            loss = train(model, score_func, train_pos, x, optimizer, args.batch_size, args)
            if epoch % args.eval_steps == 0:
                results_rank, score_emb = test(
                    model, score_func, data, x,
                    evaluator_hit, evaluator_mrr, args.test_batch_size
                )

                for key, result in results_rank.items():
                    loggers[key].add_result(run, result)
                    if loss > 20: 
                        continue
                    wandb.log({'train_loss': loss}, step=epoch) if args.wandb_log else None
                    wandb.log({f"Metrics/{key}": result[-1]}, step=epoch) if args.wandb_log else None
                    step += 1
                best_valid_current = torch.tensor(loggers[eval_metric].results[run])[:, 1].max()
                if best_valid_current > best_valid:
                    best_valid = best_valid_current
                    kill_cnt = 0
                    if args.save:
                        save_emb(score_emb, save_path)
                else:
                    kill_cnt += 1
                    if kill_cnt >= args.kill_cnt:
                        print("Early Stopping!!")
                        break
        wandb.finish() if args.wandb_log else None
                
    result_all_run = {} 
    save_dict = {}
    for key in loggers.keys():
        if key in ['Hits@1', 'AUC', 'AP', 'MRR']:
            best_metric, best_valid_mean, mean_list, var_list, test_res = loggers[key].print_statistics()
            if key == eval_metric:
                best_metric_valid_str = best_metric
            if key == 'AUC':
                best_auc_valid_str = best_metric
            result_all_run[key] = [mean_list, var_list]
            save_dict[key] = test_res
            print(save_dict)
    print(best_metric_valid_str + ' ' + best_auc_valid_str)
    print(args.name_tag)
    mvari_str2csv(args.name_tag, save_dict, f'results/syn_{args.data_name}_{args.gnn_model}tuned_original.csv')


def main():
    args = parse_args()
    init_seed(args.seed)

    if os.path.exists(f'plots/{args.data_name}') == False:
        os.makedirs(f'plots/{args.data_name}')

    csv_path = f'plots/{args.data_name}/_Node_Merging_original.csv'
    file_exists = os.path.isfile(csv_path)
    #original_data = load_real_world_graph(args.data_name)
    original_data = load_real_world_graph(args.data_name, 
                                          use_deepwalk=args.use_deepwalk,
                                          deepwalk_dim=args.deepwalk_dim,
                                          use_laplacian=args.use_laplacian,
                                          use_random_feature=args.use_random_feature,
                                          random_feature_dim=args.random_feature_dim)


    
    perturb_disjoint(original_data, args, 0, 0, 0)
    
    disjoint_graph = create_disjoint_graph(original_data)
    disjoint_graph, metrics = perturb_disjoint(disjoint_graph, args, 0, 0, 0)
    run_training_pipeline(disjoint_graph, metrics, 0, 0, 0, args)
    
    if args.data_name == 'Cora':
        # Cora
        inter_ratios = [0.1]   
        intra_ratios =  [0.5]
        total_edges_list =  [0.2, 1, 4, 7, 12, 18, 20, 28] #  
        multi_factor = 250 

    elif args.data_name == 'Citeseer':
        # Citeseer
        inter_ratios = [0.1] 
        intra_ratios = [0.5] 
        total_edges_list = [0.2, 1, 2, 3, 4, 5, 7, 8, 10, 14] #[0.2, 1, 2, 3, 4, 5, 7, 8, 10, 14]
        multi_factor = 1000 
        
    elif args.data_name == 'ogbl-ddi':
        # DDI
        inter_ratios = [0.5] 
        intra_ratios = [0.5]    
        total_edges_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] # np.round(np.arange(0, 40, 2), 2).tolist()# [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] 
        multi_factor = 1
        
    for inter in inter_ratios:
        for intra in intra_ratios:
            for edge_factor in total_edges_list:
                total_edges = int(edge_factor * multi_factor)
                data, metrics = perturb_disjoint(disjoint_graph, args, inter, intra, total_edges)
                run_training_pipeline(data, metrics, inter, intra, total_edges, args)


if __name__ == "__main__":
    main()
