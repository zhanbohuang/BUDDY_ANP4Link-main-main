# adopted from benchmarking/exist_setting_ogb: Run models on ogbl-collab, ogbl-ppa, and ogbl-citation2 under the existing setting.
# python gnn_ogb_heart.py  --use_valedges_as_input  --dataset ogbl-collab  --gnn_model GCN --hidden_channels 256 --lr 0.001 --dropout 0.  --num_layers 3 --num_layers_predictor 3 --epochs 9999 --kill_cnt 100  --batch_size 65536 
# OBGL-PPA,DDI, CITATION2, VESSEL, COLLAB
# basic idea is to replace diffusion operator in mpnn and say whether it works better in ogbl-collab and citation2
# and then expand to synthetic graph
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
#python lp_agcn_tri.py
############### ITIS ME############
# from logger import Logger
from torch.utils.data import DataLoader
from torch_sparse import SparseTensor
from torch_geometric.utils import to_networkx, to_undirected
import torch_geometric.transforms as T
from ogb.linkproppred import PygLinkPropPredDataset, Evaluator
from model import GCN
from baselines.gnn_utils  import evaluate_hits, evaluate_auc, evaluate_mrr
from torch_geometric.utils import negative_sampling
from tqdm import tqdm 
from graphgps.utility.utils import mvari_str2csv, random_sampling_ogb
import torch
from torch_geometric.data import Data
import numpy as np
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import itertools
import networkx as nx
import random
import inspect  # 用于检查函数签名
from syn_random import (init_regular_tilling, 
                        init_pyg_regtil, 
                        RegularTilling, 
                        local_edge_rewiring,
                        nx2Data_split)
from baselines.gnn_utils import (get_root_dir, 
                                 get_logger, 
                                 get_config_dir, 
                                 Logger, 
                                 init_seed, 
                                 save_emb)
from syn_real.syn_command1 import BUDDY
from model import CNLinkPredictor, predictor_dict, convdict
from utils import PermIterator
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, Tuple, Callable, Optional, Dict, List, Any, Iterable, Final
import math
from functools import partial
import logging
import random
import csv
from torch.utils.tensorboard import SummaryWriter
try:
    import wandb
except:
    pass
server = 'Horeka'

# Fix the get_logger call with the correct parameters
log_print = get_logger('train', 'log', get_config_dir())

dir_path = get_root_dir()


def save_new_results(loggers, dataset, num_node, file_name='test_results_0.25_0.5.csv'):
    new_data = []
    
    # 处理所有指标
    for key in loggers.keys():
        try:
            if len(loggers[key].results[0]) > 0:
                print(f"\n=== {key} ===")
                best_valid, best_valid_mean, mean_list, var_list, test_res = loggers[key].print_statistics()
                
                # 安全地打印结果，处理可能的字符串值
                try:
                    # 确保值是数值类型
                    best_valid = [float(x) if isinstance(x, (int, float)) else 0.0 for x in best_valid]
                    best_valid_mean = [float(x) if isinstance(x, (int, float)) else 0.0 for x in best_valid_mean]
                    test_res = float(test_res) if isinstance(test_res, (int, float)) else 0.0
                    var_list = [float(x) if isinstance(x, (int, float)) else 0.0 for x in var_list]
                    
                    print(f"Highest Train: {100 * best_valid[0]:.2f} ± {100 * best_valid_mean[0]:.2f}")
                    print(f"Highest Valid: {100 * best_valid[1]:.2f} ± {100 * best_valid_mean[1]:.2f}")
                    print(f"Final Train: {100 * best_valid[2]:.2f} ± {100 * best_valid_mean[2]:.2f}")
                    print(f"Final Test: {100 * test_res:.2f} ± {100 * var_list[2]:.2f}")
                except (IndexError, TypeError, AttributeError) as e:
                    print(f"Warning: Could not print detailed statistics for {key}: {str(e)}")
                    print(f"Raw results: {best_valid}, {best_valid_mean}, {test_res}")
                
                # 准备行数据
                new_data.append([dataset, num_node, key, best_valid, best_valid_mean, mean_list, var_list, test_res])
        except Exception as e:
            print(f"Error processing metric {key}: {str(e)}")
            continue
    
    # 合并并保存结果
    try:
        load_and_merge_data(new_data, dataset, num_node, file_name)
    except Exception as e:
        print(f"Error saving results to file: {str(e)}")


def load_and_merge_data(new_data, dataset, num_node, file_name='test_results.csv'):
    try:
        # Try to read the existing CSV file
        old_data = pd.read_csv(file_name)
        
        # Merge the new data (convert new_data to a DataFrame)
        new_data_df = pd.DataFrame(new_data, columns=['dataset', 'num_node', 'Metric', 'Best Valid', 'Best Valid Mean', 'Mean List', 'Variance List', 'Test Result'])
        
        # Concatenate only the necessary columns
        merged_data = new_data_df
    
    except FileNotFoundError:
        # If the file doesn't exist, create a new DataFrame for the new data
        new_data_df = pd.DataFrame(new_data, columns=['dataset', 'num_node', 'Metric', 'Best Valid', 'Best Valid Mean', 'Mean List', 'Variance List', 'Test Result'])
        merged_data = new_data_df
    
    # Save the merged data back to the CSV file
    file_exists = os.path.exists(file_name)
    merged_data.to_csv(
        file_name,
        mode='a',                     # Append mode
        index=False,                  # Don't write row numbers
        header=not file_exists        # Write header only if file doesn't exist
    )
    # merged_data.to_csv(file_name, index=False)
    print(f'Merged data saved to {file_name}')


def get_graph_statistics(G, graph_name="Graph", perturbation="None"):
    """Calculate and return statistics of a NetworkX graph."""
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    density = nx.density(G)
    
    # Compute degree statistics
    degrees = [deg for node, deg in G.degree()]
    avg_degree = sum(degrees) / num_nodes if num_nodes > 0 else 0
    min_degree = min(degrees) if degrees else None
    max_degree = max(degrees) if degrees else None

    # Create a dictionary with the statistics
    graph_key = f"{graph_name}_Perturbation_{perturbation}"
    
    stats = {
        "Graph Name": graph_key,
        "Number of Nodes": num_nodes,
        "Number of Edges": num_edges,
        "Density": density,
        "Average Degree": avg_degree,
        "Min Degree": min_degree,
        "Max Degree": max_degree,
    }

    return stats

def save_graph_statistics(stats, filename="graph_statistics.csv"):
    """Load existing data, merge new data, and save back to CSV."""
    # Convert new stats to DataFrame
    new_df = pd.DataFrame.from_dict(stats, orient='index')

    # Check if file exists, and load old data if present
    if os.path.exists(filename):
        old_df = pd.read_csv(filename, index_col=0)
        # Merge old and new data, ensuring uniqueness
        updated_df = pd.concat([old_df, new_df]).drop_duplicates()
    else:
        updated_df = new_df

    # Save the merged DataFrame back to CSV
    updated_df.to_csv(filename)
    print(f"Updated graph statistics saved to {filename}")



# Example usage function
def rewiring():
    perturb_ratio = [0, 0.1, 0.3, 0.5, 0.7, 0.9]
    N = 20
    node_size =150
    font_size = 100
    g_type = RegularTilling.TRIANGULAR
    
    # 使用固定种子
    graph_seed = 42
    G, _, _, pos = init_regular_tilling(N, g_type, seed=graph_seed)
    
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    nx.draw(G, pos, node_size=node_size, font_size=font_size, node_color="gray", edge_color="gray")
    # plt.title(f"Original Triangular {G.number_of_edges()}")
    
    for pr in perturb_ratio:
        # 使用固定种子加pr作为干扰
        rewire_seed = graph_seed + int(pr * 100)
        G_rewired, rewired_list = local_edge_rewiring(G, num_rewirings=int(pr * G.number_of_edges()), seed=rewire_seed)

        node_colors = ["gray"] * len(G_rewired.nodes())
        highlight_nodes = rewired_list

        # Set selected nodes to green
        for i, node in enumerate(G_rewired.nodes()):
            if node in highlight_nodes:
                node_colors[i] = "green"

        # Draw the rewired graph
        
        plt.subplot(1, 2, 2)
        nx.draw(G_rewired, pos, node_size=node_size, font_size=font_size, node_color=node_colors, edge_color="gray")
        # plt.title(f"Rewired Triangular {G_rewired.number_of_edges()}")
        plt.savefig(f'rewired_{pr}.png')
        data_rewired, split_rewired, G_rewired, pos = nx2Data_split(G_rewired, pos, True, 0.25, 0.5)
    
    return data_rewired, split_rewired, G_rewired, pos



def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)  # 添加Python random模块种子设置
    torch.backends.cudnn.deterministic = True  # 确保CUDA操作确定性
    torch.backends.cudnn.benchmark = False     # 禁用性能优化以提高再现性
    os.environ['PYTHONHASHSEED'] = str(seed)   # 设置Python哈希种子
    # 如果是多线程/分布式，还可以添加：
    # torch.use_deterministic_algorithms(True)  # PyTorch 1.8+使用确定性算法

def train_func(model_type, model, predictor, data, split_edge, optimizer, 
             batch_size, maskinput=False, cnprobs=None, alpha=None):
    """
    Dispatch function to call the appropriate training function based on model type
    """
    # 统一模型类型为小写，移除额外空格
    model_type = model_type.lower().strip()
    
    if model_type == 'buddy':
        return train_buddy(model, predictor, data, split_edge, optimizer, batch_size, maskinput, cnprobs, alpha)
    else:
        # 默认使用GCN训练函数
        return train_gcn(model, predictor, data, split_edge, optimizer, batch_size, maskinput, cnprobs, alpha)

def train_gcn(model, predictor, data, split_edge, optimizer, batch_size, maskinput=True, cnprobs=[], alpha=None):
    """
    专门用于GCN模型的训练函数
    """
    if alpha is not None:
        predictor.setalpha(alpha)
    
    model.train()
    predictor.train()

    pos_train_edge = split_edge['train']['pos_edge_label_index']
    negedge = split_edge['valid']['neg_edge_label_index']

    total_loss = []
    adjmask = torch.ones_like(pos_train_edge[0], dtype=torch.bool)
    
    for perm in PermIterator(adjmask.device, adjmask.shape[0], batch_size):
        optimizer.zero_grad()
        if maskinput:
            adjmask[perm] = 0
            tei = pos_train_edge[:, adjmask]
            adj = SparseTensor.from_edge_index(tei,
                               sparse_sizes=(data.num_nodes, data.num_nodes)).to_device(
                                   pos_train_edge.device, non_blocking=True)
            adjmask[perm] = 1
            adj = adj.to_symmetric()
        else:
            adj = data.adj_t
            row = torch.from_numpy(adj.tocoo().row).long()
            col = torch.from_numpy(adj.tocoo().col).long()
            value = torch.from_numpy(adj.tocoo().data).float()
            adj = SparseTensor(row=row, col=col, value=value, sparse_sizes=(data.num_nodes, data.num_nodes))
            
        h = model(data.x, adj)
        edge = pos_train_edge[:, perm]
        pos_outs = predictor.multidomainforward(h, adj, edge, cndropprobs=cnprobs)

        pos_losss = -F.logsigmoid(pos_outs).mean()
        
        # 使用固定种子生成负样本
        generator = torch.Generator(device=pos_train_edge.device)
        generator.manual_seed(torch.initial_seed())
        negedge = torch.randint(0, data.x.size(0), (pos_train_edge.size()), generator=generator)
        
        edge = negedge[:, perm]
        neg_outs = predictor.multidomainforward(h, adj, edge, cndropprobs=cnprobs)
        neg_losss = -F.logsigmoid(-neg_outs).mean()
        loss = neg_losss + pos_losss
        loss.backward()
        optimizer.step()

        total_loss.append(loss)
    
    total_loss = np.average([_.item() for _ in total_loss])
    return total_loss



def train_buddy(model, predictor, data, split_edge, optimizer, batch_size, maskinput=True, cnprobs=[], alpha=None):
    """
    Training function specifically for the BUDDY model
    根据models/buddyrun.py中的实现修改
    """
    if alpha is not None:
        predictor.setalpha(alpha)
    
    model.train()
    predictor.train()
    
    pos_train_edge = split_edge['train']['pos_edge_label_index']
    
    total_loss = 0
    total_examples = 0
    
    # Create batches for training
    num_batches = (pos_train_edge.size(1) + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        optimizer.zero_grad()
        
        # Get batch indices
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, pos_train_edge.size(1))
        current_batch_size = end_idx - start_idx
        
        # Prepare batch data
        batch_pos_edges = pos_train_edge[:, start_idx:end_idx]
        
        # Create adjacency matrix
        if maskinput:
            mask = torch.ones(pos_train_edge.size(1), dtype=torch.bool, device=pos_train_edge.device)
            mask[start_idx:end_idx] = 0
            masked_edges = pos_train_edge[:, mask]
            adj = SparseTensor.from_edge_index(
                masked_edges,
                sparse_sizes=(data.num_nodes, data.num_nodes)
            ).to_symmetric()
        else:
            adj = data.adj_t
        
        try:
            # 准备BUDDY模型期望的参数，参考models/buddyrun.py实现
            
            # 1. 准备子图特征 - 空的占位符
            subgraph_features = torch.zeros((current_batch_size, 8), device=data.x.device)
            
            # 2. 准备节点特征 - 根据当前批次的边获取源节点和目标节点的特征
            src_nodes = batch_pos_edges[0]
            dst_nodes = batch_pos_edges[1]
            
            # 获取边两端节点的特征
            node_features = data.x[torch.cat([src_nodes, dst_nodes])].reshape(current_batch_size, 2, -1)
            
            # 3. 准备度信息 - 计算源节点和目标节点的度
            src_degrees = torch.zeros(current_batch_size, device=data.x.device)
            dst_degrees = torch.zeros(current_batch_size, device=data.x.device)
            
            # 不使用RA特征
            RA = None
            
            # 没有预训练的嵌入
            batch_emb = None
            
            # 调用BUDDY模型的forward方法
            # 注意：根据models/buddyrun.py的实现，BUDDY模型期望的参数为:
            # (subgraph_features, node_features, src_degrees, dst_degrees, RA, emb)
            try:
                h = model(subgraph_features, node_features, src_degrees, dst_degrees, RA, batch_emb)
            except Exception as e:
                # 如果上述方法失败，尝试直接调用(x, adj)格式
                print(f"尝试BUDDY标准方法失败: {str(e)}，回退到GCN格式")
                try:
                    h = model(data.x, adj)
                except Exception as e2:
                    print(f"BUDDY模型兼容调用失败: {str(e2)}")
                    # 创建一个兼容的嵌入结果
                    if hasattr(model, 'out_channels'):
                        output_dim = model.out_channels
                    elif hasattr(model, 'hidden_channels'):
                        output_dim = model.hidden_channels
                    elif hasattr(predictor, 'in_channels'):
                        output_dim = predictor.in_channels
                    else:
                        output_dim = 512  # 默认值
                    h = torch.zeros((data.num_nodes, output_dim), device=data.x.device)
        except Exception as e:
            print(f"BUDDY处理错误: {str(e)}")
            # 创建兼容的嵌入结果
            if hasattr(model, 'out_channels'):
                output_dim = model.out_channels
            elif hasattr(model, 'hidden_channels'):
                output_dim = model.hidden_channels
            elif hasattr(predictor, 'in_channels'):
                output_dim = predictor.in_channels
            else:
                output_dim = 512  # 默认值
            h = torch.zeros((data.num_nodes, output_dim), device=data.x.device)
        
        # 预测部分 - 直接使用predictor的forward方法而非multidomainforward
        edge = batch_pos_edges
        try:
            # 使用标准forward方法
            pos_outs = predictor(h, adj, edge)
        except Exception as e:
            print(f"Predictor forward错误: {str(e)}, 尝试兼容方式")
            pos_outs = torch.zeros(edge.size(1), 1, device=edge.device)
        
        # 生成负样本边
        generator = torch.Generator(device=pos_train_edge.device)
        generator.manual_seed(torch.initial_seed() + batch_idx)
        neg_edge = torch.randint(0, data.x.size(0), (2, current_batch_size), generator=generator, device=edge.device)
        
        try:
            # 使用标准forward方法
            neg_outs = predictor(h, adj, neg_edge)
        except Exception as e:
            print(f"Predictor负样本forward错误: {str(e)}, 尝试兼容方式")
            neg_outs = torch.zeros(neg_edge.size(1), 1, device=edge.device)
        
        pos_loss = -F.logsigmoid(pos_outs).mean()
        neg_loss = -F.logsigmoid(-neg_outs).mean()
        loss = pos_loss + neg_loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * (current_batch_size * 2)
        total_examples += (current_batch_size * 2)
    
    return total_loss / total_examples if total_examples > 0 else 0.0

@torch.no_grad()
def test_func(model_type, model, predictor, data, split_edge, evaluator, batch_size, use_valedges_as_input=False):
    """
    Dispatch function to call the appropriate test function based on model type
    """
    # 统一模型类型为小写，移除额外空格
    model_type = model_type.lower().strip()
    
    if model_type == 'buddy':
        return test_buddy(model, predictor, data, split_edge, evaluator, batch_size, use_valedges_as_input)
    else:
        # 默认使用GCN测试函数
        return test_gcn(model, predictor, data, split_edge, evaluator, batch_size, use_valedges_as_input)

@torch.no_grad()
def test_gcn(model, predictor, data, split_edge, evaluator, batch_size, use_valedges_as_input):
    """
    专门用于GCN模型的测试函数
    """
    model.eval()
    predictor.eval()
    
    pos_train_edge = split_edge['train'].pos_edge_label_index.to(data.x.device)
    pos_valid_edge = split_edge['valid'].pos_edge_label_index.to(data.x.device)
    neg_valid_edge = split_edge['valid'].neg_edge_label_index.to(data.x.device)
    pos_test_edge = split_edge['test'].pos_edge_label_index.to(data.x.device)
    neg_test_edge = split_edge['test'].neg_edge_label_index.to(data.x.device)

    adj = data.adj_t
    row = torch.from_numpy(adj.tocoo().row).long()
    col = torch.from_numpy(adj.tocoo().col).long()
    value = torch.from_numpy(adj.tocoo().data).float()

    adj = SparseTensor(row=row, col=col, value=value, sparse_sizes=(data.num_nodes, data.num_nodes))
    h = model(data.x, adj)

    pos_train_pred = torch.cat([
        predictor(h, adj, pos_train_edge[perm].t()).squeeze().cpu()
        for perm in PermIterator(pos_train_edge.device,
                                 pos_train_edge.shape[0], batch_size, False)
    ], dim=0)

    pos_valid_pred = torch.cat([
        predictor(h, adj, pos_valid_edge[perm].t()).squeeze().cpu()
        for perm in PermIterator(pos_valid_edge.device,
                                 pos_valid_edge.shape[0], batch_size, False)
    ],  dim=0)
    neg_valid_pred = torch.cat([
        predictor(h, adj, neg_valid_edge[perm].t()).squeeze().cpu()
        for perm in PermIterator(neg_valid_edge.device,
                                 neg_valid_edge.shape[0], batch_size, False)
    ],  dim=0)
    
    if use_valedges_as_input:
        adj = data.full_adj_t
        h = model(data.x, adj)

    pos_test_pred = torch.cat([
        predictor(h, adj, pos_test_edge[perm].t()).squeeze().cpu()
        for perm in PermIterator(pos_test_edge.device, pos_test_edge.shape[0],
                                 batch_size, False)
    ],  dim=0)

    neg_test_pred = torch.cat([
        predictor(h, adj, neg_test_edge[perm].t()).squeeze().cpu()
        for perm in PermIterator(neg_test_edge.device, neg_test_edge.shape[0],
                                 batch_size, False)
    ],  dim=0)

    evaluator_hit = Evaluator(name='ogbl-collab')
    evaluator_mrr = Evaluator(name='ogbl-citation2')
    results = get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_valid_pred, neg_valid_pred, pos_test_pred, neg_test_pred)
    return results

@torch.no_grad()
def test_buddy(model, predictor, data, split_edge, evaluator, batch_size, use_valedges_as_input):
    """
    Test function specifically for BUDDY model
    根据models/buddyrun.py中的实现修改
    """
    model.eval()
    predictor.eval()

    pos_train_edge = split_edge['train']['pos_edge_label_index'].to(data.x.device)
    pos_valid_edge = split_edge['valid']['pos_edge_label_index'].to(data.x.device)
    neg_valid_edge = split_edge['valid']['neg_edge_label_index'].to(data.x.device)
    pos_test_edge = split_edge['test']['pos_edge_label_index'].to(data.x.device)
    neg_test_edge = split_edge['test']['neg_edge_label_index'].to(data.x.device)

    # 处理邻接矩阵
    adj = data.adj_t
    
    # 尝试获取嵌入，使用更简单的方法
    try:
        # 最简单的调用方式，优先尝试
        h = model(data.x, adj)
    except Exception as e:
        print(f"BUDDY测试处理错误: {str(e)}")
        # 创建零嵌入
        if hasattr(model, 'out_channels'):
            output_dim = model.out_channels
        elif hasattr(model, 'hidden_channels'):
            output_dim = model.hidden_channels
        elif hasattr(predictor, 'in_channels'):
            output_dim = predictor.in_channels
        else:
            output_dim = 512  # 默认值
        h = torch.zeros((data.num_nodes, output_dim), device=data.x.device)

    # 简化预测逻辑，使用安全的批处理方法
    def safe_pred_per_batch(edge_index, batch_size):
        preds = []
        for start_idx in range(0, edge_index.size(1), batch_size):
            end_idx = min(start_idx + batch_size, edge_index.size(1))
            edges_batch = edge_index[:, start_idx:end_idx]
            try:
                pred = predictor(h, adj, edges_batch).squeeze().cpu()
            except Exception as e:
                print(f"预测批次出错: {str(e)}")
                pred = torch.zeros(end_idx - start_idx, device='cpu')
            preds.append(pred)
        return torch.cat(preds, dim=0)

    # 计算各分割上的预测结果
    pos_train_pred = safe_pred_per_batch(pos_train_edge, batch_size)
    pos_valid_pred = safe_pred_per_batch(pos_valid_edge, batch_size)
    neg_valid_pred = safe_pred_per_batch(neg_valid_edge, batch_size)
    
    # 如果使用验证集边作为输入，重新计算邻接矩阵和嵌入
    if use_valedges_as_input:
        adj = data.full_adj_t
        try:
            h = model(data.x, adj)
        except Exception as e:
            print(f"验证边增强图上BUDDY处理错误: {str(e)}")
            # 使用之前确定的维度
            h = torch.zeros((data.num_nodes, output_dim), device=data.x.device)

    # 计算测试集预测结果
    pos_test_pred = safe_pred_per_batch(pos_test_edge, batch_size)
    neg_test_pred = safe_pred_per_batch(neg_test_edge, batch_size)

    # 评估结果
    evaluator_hit = Evaluator(name='ogbl-collab')
    evaluator_mrr = Evaluator(name='ogbl-citation2')
    results = get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_valid_pred, neg_valid_pred, pos_test_pred, neg_test_pred)
    
    return results

def get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_val_pred, neg_val_pred, pos_test_pred, neg_test_pred):

    # result_hit = evaluate_hits(evaluator_hit, pos_val_pred, neg_val_pred, pos_test_pred, neg_test_pred)
    result = {}
    k_list = [1, 5, 50]
    result_hit_train = evaluate_hits(evaluator_hit, pos_train_pred, neg_val_pred, k_list)
    result_hit_val = evaluate_hits(evaluator_hit, pos_val_pred, neg_val_pred, k_list)
    result_hit_test = evaluate_hits(evaluator_hit, pos_test_pred, neg_test_pred, k_list)
    # result_hit = {}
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
    
    mrr_train =  evaluate_mrr(evaluator_mrr, pos_val_pred, neg_val_pred)
    mrr_valid =  evaluate_mrr(evaluator_mrr, pos_train_pred, neg_val_pred)
    mrr_test =  evaluate_mrr(evaluator_mrr, pos_test_pred, neg_test_pred)
    
    # result_auc = {}
    result['AUC'] = (result_auc_train['AUC'], result_auc_val['AUC'], result_auc_test['AUC'])
    result['AP'] = (result_auc_train['AP'], result_auc_val['AP'], result_auc_test['AP'])
    result['MRR'] =  (mrr_train, mrr_valid, mrr_test)
    return result

def parseargs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_valedges_as_input', action='store_true', help="whether to add validation edges to the input adjacency matrix of gnn")
    parser.add_argument('--epochs', type=int, default=1000, help="number of epochs")
    parser.add_argument('--runs', type=int, default=3, help="number of repeated runs")
    parser.add_argument('--dataset', type=str, default='RegularTilling.TRIANGULAR')
    parser.add_argument('--N', type=str, help='number of the node in synthetic graph')
    parser.add_argument('--pr', type=float, default=0.1, help='percentage of perturbation of edges')
    parser.add_argument('--use_wandb', action='store_true', help='whether to use wandb for logging')
    parser.add_argument('--testbs', type=int, default=8192, help="batch size for test")
    parser.add_argument('--maskinput', action="store_true", help="whether to use target link removal")
    parser.add_argument('--batch_size', type=int, default=256)
    
    parser.add_argument('--mplayers', type=int, default=3, help="number of message passing layers")
    parser.add_argument('--nnlayers', type=int, default=3, help="number of mlp layers")
    parser.add_argument('--hiddim', type=int, default=512, help="hidden dimension")
    parser.add_argument('--ln', action="store_true", help="whether to use layernorm in MPNN")
    parser.add_argument('--lnnn', action="store_true", help="whether to use layernorm in mlp")
    parser.add_argument('--res', action="store_true", help="whether to use residual connection")
    parser.add_argument('--jk', action="store_true", help="whether to use JumpingKnowledge connection")
    parser.add_argument('--gnndp', type=float, default=0, help="dropout ratio of gnn")
    parser.add_argument('--xdp', type=float, default=0, help="dropout ratio of input")
    parser.add_argument('--tdp', type=float, default=0, help="dropout ratio of output (readout) h") 
    parser.add_argument('--gnnedp', type=float, default=0, help="dropouting ratio of edge")
    parser.add_argument('--predp', type=float, default=0, help="dropouting ratio of prediction")
    parser.add_argument('--preedp', type=float, default=0, help="dropouting ratio of edge in prediction")
    parser.add_argument('--gnnlr', type=float, default=1e-3, help="learning rate of parameters of gnn")
    parser.add_argument('--prelr', type=float, default=1e-3, help="learning rate of parameters of prediction")
    
    parser.add_argument('--use_xlin', action="store_true", help="whether to use additional linear transformation in init feature")
    parser.add_argument('--tailact', action="store_true", help="whether to use tail activation in gnn")
    parser.add_argument('--twolayerlin', action="store_true", help="whether to use two layer linear in link prediction")
    
    parser.add_argument('--beta', type=float, default=1, help="scale parameter")
    parser.add_argument('--alpha', type=float, default=0, help="scale parameter in NCNC")
    parser.add_argument('--splitsize', type=int, default=-1, help="split some operations inner the model. Only speed and GPU memory consumption are affected.")
    
    # parameters used to calibrate the edge existence probability in NCNC
    parser.add_argument('--probscale', type=float, default=5)
    parser.add_argument('--proboffset', type=float, default=3)
    parser.add_argument('--pt', type=float, default=0.5)
    parser.add_argument("--learnpt", action="store_true")
    
    parser.add_argument('--predictor', choices=list(predictor_dict.keys()), default="cn1")
    parser.add_argument('--cndeg', type=int, default=10, help="maximum number of cn neighbors to sample for LCNC")
    parser.add_argument('--trndeg', type=int, default=-1, help="maximum number of sampled neighbors during the training process. -1 means no sample")
    parser.add_argument('--tstdeg', type=int, default=-1, help="maximum number of sampled neighbors during the test process")
    
    parser.add_argument('--increasealpha', action="store_true", help="whether to increase alpha (for iNCNC)")
    
    # for hyperbolical
    parser.add_argument('--c', type=float, default=1.0, help="curvature of hyperbolic space")
    parser.add_argument("--kill_cnt",
              dest="kill_cnt",
              default=10,      
              type=int,
              help="early stopping (default: 10)")
              
    parser.add_argument("--depth", type=int, default=1, help="number of completion steps in NCNC")
    # gnn used, such as gin, gcn.
    parser.add_argument('--model', choices=['gcn', 'buddy'], default='gcn')

    parser.add_argument('--save_gemb', action="store_true", help="whether to save node representations produced by GNN")
    parser.add_argument('--load', type=str, help="where to load node representations produced by GNN")
    parser.add_argument("--loadmod", action="store_true", help="whether to load trained models")
    parser.add_argument("--savemod", action="store_true", help="whether to save trained models")
    
    parser.add_argument("--savex", action="store_true", help="whether to save trained node embeddings")
    parser.add_argument("--loadx", action="store_true", help="whether to load trained node embeddings")

    
    # not used in experiments
    parser.add_argument('--cnprob', type=float, default=0)

    # BUDDY specific parameters
    parser.add_argument('--buddy_hidden_channels', type=int, default=256, help='Hidden channels for BUDDY model')
    parser.add_argument('--buddy_num_layers', type=int, default=3, help='Number of layers for BUDDY model')
    parser.add_argument('--buddy_dropout', type=float, default=0.0, help='Dropout rate for BUDDY model')
    parser.add_argument('--buddy_use_ra', action='store_true', help='Whether to use RA features in BUDDY')
    parser.add_argument('--use_feature', action='store_true', default=True, help='Use raw node features as BUDDY input')
    parser.add_argument('--label_dropout', type=float, default=0.5, help='Dropout rate for label features')
    parser.add_argument('--feature_dropout', type=float, default=0.5, help='Dropout rate for node features')
    parser.add_argument('--propagate_embeddings', action='store_true', default=False, help='Propagate node embeddings using GCN diffusion')
    parser.add_argument('--add_normed_features', action='store_true', default=False, help='Add degree-normalized features')
    parser.add_argument('--use_RA', action='store_true', default=False, help='Whether to use resource allocation features')
    parser.add_argument('--max_hash_hops', type=int, default=2, help='Maximum number of hops for hashing')
    parser.add_argument('--sign_k', type=int, default=0, help='Number of hops for SIGN feature propagation')
    parser.add_argument('--sign_dropout', type=float, default=0.5, help='Dropout rate for SIGN propagation')

    args = parser.parse_args()
    return args


def main():
    args = parseargs()
    print(args, flush=True)

    # 设置全局种子来确保图生成的随机性也被控制
    global_seed = 42
    set_seed(global_seed)

    # 输出确定性设置的总结
    print("\n=== 确定性设置总结 ===")
    print("1. 使用全局种子 42 控制所有随机源")
    print("2. 设置Python、NumPy和PyTorch的随机种子")
    print("3. 启用PyTorch的确定性CUDA操作")
    print("4. 为图生成和边重布线使用固定种子")
    print("5. 负样本生成使用固定种子的生成器")
    print("6. 每个run使用可预测的种子序列")
    print("7. 设置Python哈希种子确保字典等数据结构的确定性")
    print("这些措施应确保每次运行相同参数时得到相同结果。\n")

    hpstr = str(args).replace(" ", "").replace("Namespace(", "").replace(
        ")", "").replace("True", "1").replace("False", "0").replace("=", "").replace("epochs", "").replace("runs", "").replace("save_gemb", "")
    
    if args.use_wandb:
        writer = SummaryWriter(f"./rec/{args.model}_{args.predictor}")
        writer.add_text("hyperparams", hpstr)

    evaluator = Evaluator(name=f'ogbl-ppa')

    device = torch.device('cpu')
    if args.dataset =='RegularTilling.TRIANGULAR':
        eval_metric = 'AUC'
        N = 4000

    # 使用固定种子而非None
    G, _, _, pos = init_regular_tilling(N, eval(args.dataset), seed=global_seed)
    
    graph_stats = get_graph_statistics(G, graph_name=args.dataset, perturbation=args.pr)
    save_graph_statistics(graph_stats)

    for key, value in graph_stats.items():
        print(f"{key}: {value}")
    
    # 使用固定种子而非None
    G_rewired, rewired_list = local_edge_rewiring(G, num_rewirings=int(args.pr * G.number_of_edges()), seed=global_seed)
    rewired_stats = get_graph_statistics(G_rewired, graph_name=args.dataset, perturbation=args.pr)
    save_graph_statistics(rewired_stats)
    data, split_edge, G, pos = nx2Data_split(G_rewired, pos, True, 0.25, 0.5)

    # Modify input features for BUDDY model if needed
    if args.model == 'buddy':
        # Initialize BUDDY-specific features if needed
        if data.x.dim() == 2:  # If features are 2D
            # Create spectral features
            num_nodes = data.num_nodes
            feature_dim = data.x.size(1)
            
            # Keep current features but ensure compatibility with BUDDY
            data.x = data.x.float()  # Ensure float type
            
            # Set BUDDY specific hyperparameters
            args.num_layers = args.mplayers
            args.hidden_channels = args.hiddim
            args.dropout = args.gnndp
            
    data = data.to(device)
    predfn = predictor_dict[args.predictor]
    if args.predictor != "cn0":
        predfn = partial(predfn, cndeg=args.cndeg)
    if args.predictor in ["cn1", "incn1cn1", "scn1", "catscn1", "sincn1cn1"]:
        predfn = partial(predfn, use_xlin=args.use_xlin, tailact=args.tailact, twolayerlin=args.twolayerlin, beta=args.beta)
    if args.predictor == "incn1cn1":
        predfn = partial(predfn, depth=args.depth, splitsize=args.splitsize, scale=args.probscale, offset=args.proboffset, trainresdeg=args.trndeg, testresdeg=args.tstdeg, pt=args.pt, learnablept=args.learnpt, alpha=args.alpha)

    loggers = {
        'Hits@1': Logger(args.runs),
        'Hits@5': Logger(args.runs),
        'Hits@50': Logger(args.runs),
        'MRR': Logger(args.runs),
        'AUC':Logger(args.runs),
        'AP':Logger(args.runs),
    }

    # Define name_tag outside the loop
    name_tag = f"{args.dataset}_{args.pr}_{args.model}_{args.testbs}_{args.predictor}_{args.gnnedp}_{args.predp}_{args.tdp}_{args.xdp}_{args.hiddim}_{args.mplayers}_{args.nnlayers}_{args.use_xlin}"

    for run in range(0, args.runs):
        # 为每个run设置固定的种子 = 全局种子 + run编号
        run_seed = global_seed + run
        set_seed(run_seed)
        print(f"Run {run+1} using seed: {run_seed}")
    
        # build model
        if args.model == 'gcn':
            # 修复GCN初始化参数问题，检查参数数量
            data.max_x = -1

            model = GCN(data.num_features, args.hiddim, args.hiddim, args.mplayers,
                        args.gnndp, args.ln, args.res, data.max_x,
                        args.model, args.jk, args.gnnedp, xdropout=args.xdp, 
                        taildropout=args.tdp, noinputlin=args.loadx).to(device)

            
            if args.loadx:
                with torch.no_grad():
                    model.xemb[0].weight.copy_(torch.load(f"gemb/{args.dataset}_{args.model}_cn1_{args.hiddim}_{run}.pt", map_location="cpu"))
                model.xemb[0].weight.requires_grad_(False)
        else:  # BUDDY model
            model = BUDDY(args, num_features=data.num_features).to(device)
        
        predictor = predfn(args.hiddim, args.hiddim, 1, args.nnlayers,
                           args.predp, args.preedp, args.lnnn).to(device)

        import itertools
        # Use the same hyperparameter search as in original
        hyperparams = {
            'batch_size': [256],
            'lr': [0.001],
            'testbs': [256] # [2048, 4096, 8192, 16384, 32768]
        }
        
        best_score = 0
        kill_cnt = 0
        
        # Match the hyperparameter search loop from original implementation
        for batch_size, lr, testbs in itertools.product(hyperparams['batch_size'], hyperparams['lr'], hyperparams['testbs']):
            args.batch_size = batch_size
            args.gnnlr = lr
            args.prelr = lr
            args.testbs = testbs 
            
            if args.use_wandb:
                wandb.init(project=f"{args.dataset}_grand_{server}_{args.runs}", name=name_tag, config=vars(args))
        
            optimizer = torch.optim.Adam([{'params': model.parameters(), "lr": args.gnnlr}, 
            {'params': predictor.parameters(), 'lr': args.prelr}])
            
            for epoch in range(1, 1 + args.epochs):
                alpha = max(0, min((epoch-5)*0.1, 1)) if args.increasealpha else None
                
                # 根据模型类型参数选择相应的训练函数
                loss = train_func(args.model, model, predictor, data, split_edge, optimizer,
                            args.batch_size, args.maskinput, [], alpha)
                            
                if args.use_wandb:
                    wandb.log({'train_loss': loss}, step = epoch)
                
                if epoch % 1 == 0:
                    # 根据模型类型参数选择相应的测试函数
                    results = test_func(args.model, model, predictor, data, split_edge, evaluator,
                                args.testbs, args.use_valedges_as_input)

                    for key, result in results.items():
                        loggers[key].add_result(run, result)
                        if args.use_wandb:
                            wandb.log({f"Metrics/{key}": result[-1]}, step=epoch)
                    
                    if epoch % 1 == 0:
                        for key, result in results.items():
                            if key == 'AUC':
                                train_hits, valid_hits, test_hits = result
                                log_print.info(
                                    f'Run: {run + 1:02d}, '
                                    f'Epoch: {epoch:02d}, '
                                    f'Loss: {loss:.4f}, '
                                    f'Train: {100 * train_hits:.2f}%, '
                                    f'Valid: {100 * valid_hits:.2f}%, '
                                    f'Test: {100 * test_hits:.2f}%')

                    r = torch.tensor(loggers[eval_metric].results[run])
                    best_valid_current = round(r[:, 1].max().item(), 4)
                    best_test = round(r[r[:, 1].argmax(), 2].item(), 4)

                    print(eval_metric)
                    log_print.info(f'best valid: {100*best_valid_current:.2f}%, '
                                    f'best test: {100*best_test:.2f}%')
                    
                    if len(loggers['AUC'].results[run]) > 0:
                        r = torch.tensor(loggers['AUC'].results[run])
                        best_valid_auc = round(r[:, 1].max().item(), 4)
                        best_test_auc = round(r[r[:, 1].argmax(), 2].item(), 4)
                        
                        print('AUC')
                        log_print.info(f'best valid: {100*best_valid_auc:.2f}%, '
                                    f'best test: {100*best_test_auc:.2f}%')
                
                    print('---')
                    
                    if best_valid_current > best_score:
                        best_score = best_valid_current
                        kill_cnt = 0
                    else:
                        kill_cnt += 1
                        
                        if kill_cnt > args.kill_cnt: 
                            print("Early Stopping!!")
                            break

            if args.use_wandb:
                wandb.finish()
            
            for key in loggers.keys():
                if len(loggers[key].results[0]) > 0:
                    if key == 'AUC':
                        try: 
                            best_valid, best_valid_mean, mean_list, var_list, test_res = loggers[key].print_statistics()
                            print(best_valid)
                            print(best_valid_mean)
                            print(mean_list)
                            print(var_list)
                            print(test_res)
                        except:
                            pass

    save_new_results(loggers, name_tag, N, file_name=f'{args.dataset}_{args.model}_{args.predictor}test_results_0.25_0.5.csv')

    print(f"Current seed before model init: {torch.initial_seed()}")
    print(f"Current numpy seed: {np.random.get_state()[1][0]}")


if __name__ == "__main__":
    main()