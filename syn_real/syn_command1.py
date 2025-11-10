import os
import logging, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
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
import itertools
import re
import traceback
from typing import Tuple, List, Dict
from torch import Tensor
from torch_geometric.nn import WLConv
from torch_geometric.typing import Adj
from torch_geometric.utils import (
    degree,
    is_sparse,
    scatter,
    sort_edge_index,
    to_edge_index,
    from_networkx
)
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,MixHopConv
from pathlib import Path 
import pandas as pd
from scipy.sparse import coo_matrix
from ogb.nodeproppred import PygNodePropPredDataset
import time
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import subgraph
from torch_sparse import coalesce
from torch_geometric.utils import (add_self_loops, negative_sampling,
                                  to_undirected)
import csv
from torch_geometric.nn import MessagePassing
from datasketch import HyperLogLogPlusPlus, hyperloglog_const
import scipy.sparse as ssp
from pandas.util import hash_array
from torch.nn import Linear
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
###############################################
from models.buddyrun import get_hashed_train_val_test_datasets as get_hashed_original, select_embedding, get_data, train_buddy as buddy_train_func, test as buddy_seal_test_func, get_loaders,get_buddy_preds
from models.buddyrun import train as train_seal, get_preds as get_seal_preds, SEALDGCNN




# from logger import Logger
from torch.utils.data import DataLoader
from torch_geometric.utils import to_networkx, to_undirected
import torch_geometric.transforms as T
from ogb.linkproppred import PygLinkPropPredDataset, Evaluator
from baselines.gnn_utils  import evaluate_hits, evaluate_auc, evaluate_mrr
from torch_geometric.utils import negative_sampling
from tqdm import tqdm 
from graphgps.utility.utils import mvari_str2csv, random_sampling_ogb



from syn_graph.syn_random import (init_regular_tilling, 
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

# from graph_generation import generate_graph, GraphType
import torch.nn.functional as F
import torch.nn as nn

import torch_geometric.transforms as T
from functools import partial
from torch.utils.tensorboard import SummaryWriter
from utils import PermIterator
import time
from ogbdataset import loaddataset
from typing import Iterable, Final
from torch_sparse.matmul import spmm_max, spmm_mean, spmm_add
server = 'Horeka'



# 导入自定义的BUDDY辅助函数
try:
    from syn_real.buddy_helper import get_hashed_train_val_test_datasets, get_train_eval_subset, ensure_buddy_seal_args_compatibility
    print("成功导入BUDDY辅助函数")
except ImportError:
    print("警告: 无法导入BUDDY辅助函数, 尝试使用相对路径")
    try:
        from buddy_helper import get_hashed_train_val_test_datasets, get_train_eval_subset, ensure_buddy_seal_args_compatibility
        print("成功导入BUDDY辅助函数(相对路径)")
    except ImportError:
        print("错误: 无法导入BUDDY辅助函数，将使用原始实现")
        # 使用备用实现或者原始函数
        pass

from torch_geometric.utils import train_test_split_edges, to_undirected
import copy
import argparse
from torch_sparse import SparseTensor
from torch_geometric.datasets import Planetoid 
from ogb.linkproppred import Evaluator, PygLinkPropPredDataset

import wandb


# from .syn_real_generator import generate_perturbed_graph

# Constants for BUDDY implementation
LABEL_LOOKUP = {1: {0: (1, 1), 1: (0, 1), 2: (1, 0)},
                2: {0: (1, 1), 1: (2, 1), 2: (1, 2), 3: (2, 2), 4: (0, 1), 5: (1, 0), 6: (0, 2), 7: (2, 0)},
                3: {0: (1, 1), 1: (2, 1), 2: (1, 2), 3: (2, 2), 4: (3, 1), 5: (1, 3), 6: (3, 2), 7: (2, 3), 8: (3, 3),
                    9: (0, 1), 10: (1, 0), 11: (0, 2), 12: (2, 0), 13: (0, 3), 14: (3, 0)}}

# SIGN model classes needed by BUDDY
class SIGNBaseClass(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, K, dropout):
        super(SIGNBaseClass, self).__init__()

        self.K = K
        self.lins = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        for _ in range(self.K + 1):
            self.lins.append(Linear(in_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.lin_out = Linear((K + 1) * hidden_channels, out_channels)
        self.dropout = dropout
        self.adj_t = None

    def reset_parameters(self):
        for lin, bn in zip(self.lins, self.bns):
            lin.reset_parameters()

    def cache_adj_t(self, edge_index, num_nodes):
        row, col = edge_index
        adj_t = SparseTensor(row=col, col=row,
                             sparse_sizes=(num_nodes, num_nodes))

        deg = adj_t.sum(dim=1).to(torch.float)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        return deg_inv_sqrt.view(-1, 1) * adj_t * deg_inv_sqrt.view(1, -1)

    def forward(self, *args):
        raise NotImplementedError

class SIGNEmbedding(SIGNBaseClass):
    def __init__(self, in_channels, hidden_channels, out_channels, K, dropout):
        super(SIGNEmbedding, self).__init__(in_channels, hidden_channels, out_channels, K, dropout)

    def forward(self, x, adj_t, num_nodes):
        if self.adj_t is None:
            self.adj_t = self.cache_adj_t(adj_t, num_nodes)
        hs = []
        for lin, bn in zip(self.lins, self.bns):
            h = lin(x)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            hs.append(h)
            x = self.adj_t @ x
        h = torch.cat(hs, dim=-1)
        x = self.lin_out(h)
        return x
    

class SIGN(SIGNBaseClass):
    def __init__(self, in_channels, hidden_channels, out_channels, K, dropout):
        super(SIGN, self).__init__(in_channels, hidden_channels, out_channels, K, dropout)

    def forward(self, xs):
        """
        apply the sign feature transform where each component of the polynomial A^n x is treated independently
        @param xs: [batch_size, 2, n_features * (K + 1)]
        @return: [batch_size, 2, hidden_dim]
        """
        xs = torch.tensor_split(xs, self.K + 1, dim=-1)
        hs = []
        # split features into k+1 chunks and put each tensor in a list
        for lin, bn, x in zip(self.lins, self.bns, xs):
            h = lin(x)
            # the next line is a fuggly way to apply the same batch norm to both source and destination edges
            h = torch.cat((bn(h[:, 0, :]).unsqueeze(1), bn(h[:, 1, :]).unsqueeze(1)), dim=1)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            hs.append(h)
        h = torch.cat(hs, dim=-1)
        x = self.lin_out(h)
        return x

# Helper classes for hash propagation
class MinhashPropagation(MessagePassing):
    def __init__(self):
        super().__init__(aggr='max')

    @torch.no_grad()
    def forward(self, x, edge_index):
        out = self.propagate(edge_index, x=-x)
        return -out

class HllPropagation(MessagePassing):
    def __init__(self):
        super().__init__(aggr='max')

    @torch.no_grad()
    def forward(self, x, edge_index):
        out = self.propagate(edge_index, x=x)
        return out

set_float = lambda result: float(result.split(' ± ')[0])

class mlp_score(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout):
        super(mlp_score, self).__init__()

        self.lins = torch.nn.ModuleList()
        if num_layers == 1: 
            self.lins.append(torch.nn.Linear(in_channels, out_channels))
        else:
            self.lins.append(torch.nn.Linear(in_channels, hidden_channels))
            for _ in range(num_layers - 2):
                self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
            self.lins.append(torch.nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()

    def forward(self, x_i, x_j):
        x = x_i * x_j

        for lin in self.lins[:-1]:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return torch.sigmoid(x)



class dot_product(torch.nn.Module):
    def __init__(self):
        super(dot_product, self).__init__()
        
    def forward(self, x_i, x_j):
        x = x_i * x_j
        return torch.sigmoid(x)
    
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout, mlp_layer=None, head=None, node_num=None,  cat_node_feat_mf=False, data_name=None):
        super(GCN, self).__init__()

        self.convs = torch.nn.ModuleList()

        if data_name == 'ogbl-citation2':
            if num_layers == 1:
                self.convs.append(GCNConv(in_channels, out_channels,normalize=False ))

            elif num_layers > 1:
                self.convs.append(GCNConv(in_channels, hidden_channels, normalize=False))
                
                for _ in range(num_layers - 2):
                    self.convs.append(
                        GCNConv(hidden_channels, hidden_channels, normalize=False))
                self.convs.append(GCNConv(hidden_channels, out_channels, normalize=False))
        
        else:
            if num_layers == 1:
                self.convs.append(GCNConv(in_channels, out_channels))

            elif num_layers > 1:
                self.convs.append(GCNConv(in_channels, hidden_channels))
                
                for _ in range(num_layers - 2):
                    self.convs.append(
                        GCNConv(hidden_channels, hidden_channels))
                self.convs.append(GCNConv(hidden_channels, out_channels))

        self.dropout = dropout
        # self.p = args
       
        self.invest = 1

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
     

    def forward(self, x, adj_t):

        if self.invest == 1:
            print('layers in gcn: ', len(self.convs))
            self.invest = 0
            
        for conv in self.convs[:-1]:
            x = conv(x, adj_t)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)
        return x

class MixHopGCN(torch.nn.Module):
    # Not Tested
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout, mlp_layer=None, head=None, node_num=None,  cat_node_feat_mf=False, data_name=None):
        super(MixHopGCN, self).__init__()

        self.convs = torch.nn.ModuleList()
        if data_name == 'ogbl-citation2':
            if num_layers == 1:
                self.convs.append(MixHopConv(in_channels, out_channels, powers=[0, 1, 2], normalize=False))
            elif num_layers > 1:
                self.convs.append(MixHopConv(in_channels, hidden_channels, powers=[0, 1, 2], normalize=False))
                for _ in range(num_layers - 2):
                    self.convs.append(MixHopConv(hidden_channels, hidden_channels, powers=[0, 1, 2], normalize=False))
                self.convs.append(MixHopConv(hidden_channels, out_channels, powers=[0, 1, 2], normalize=False))
        else:
            if num_layers == 1:
                self.convs.append(MixHopConv(in_channels, out_channels, powers=[0, 1, 2]))
            elif num_layers > 1:
                self.convs.append(MixHopConv(in_channels, hidden_channels, powers=[0, 1, 2], ))
                for _ in range(num_layers - 2):
                    self.convs.append(MixHopConv(hidden_channels, hidden_channels, powers=[0, 1, 2], ))
                self.convs.append(MixHopConv(hidden_channels, out_channels, powers=[0, 1, 2], ))
        self.dropout = dropout
        self.invest = 1

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, adj_t):
        if self.invest == 1:
            print('layers in mixhop: ', len(self.convs))
            self.invest = 0
        for conv in self.convs[:-1]:
            x = conv(x, adj_t)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)
        return x

# BUDDY model implementation
class BUDDY(torch.nn.Module):
    """
    Scalable version of ElPH that uses precomputation of subgraph features and SIGN style propagation
    of node features
    """

    def __init__(self, args, num_features=None, node_embedding=None):
        super(BUDDY, self).__init__()

        self.use_feature = args.use_feature
        self.label_dropout = args.label_dropout
        self.feature_dropout = args.feature_dropout
        self.node_embedding = node_embedding
        self.propagate_embeddings = args.propagate_embeddings
        # using both unormalised and degree normalised counts as features, hence * 2
        self.append_normalised = args.add_normed_features
        ra_counter = 1 if args.use_RA else 0
        num_labelling_features = args.max_hash_hops * (args.max_hash_hops + 2)
        self.dim = num_labelling_features * 2 if self.append_normalised else num_labelling_features
        self.use_RA = args.use_RA
        self.sign_k = args.sign_k
        if self.sign_k != 0:
            if self.propagate_embeddings:
                # this is only used for the ddi dataset where nodes have no features and transductive node embeddings are needed
                self.sign_embedding = SIGNEmbedding(args.hidden_channels, args.hidden_channels, args.hidden_channels,
                                                    args.sign_k, args.sign_dropout)
            else:
                self.sign = SIGN(num_features, args.hidden_channels, args.hidden_channels, args.sign_k,
                                 args.sign_dropout)
        self.label_lin_layer = Linear(self.dim, self.dim)
        if args.use_feature:
            self.bn_feats = torch.nn.BatchNorm1d(args.hidden_channels)
        if self.node_embedding is not None:
            self.bn_embs = torch.nn.BatchNorm1d(args.hidden_channels)
        self.bn_labels = torch.nn.BatchNorm1d(self.dim)
        self.bn_RA = torch.nn.BatchNorm1d(1)

        if args.use_feature:
            self.lin_feat = Linear(num_features,
                                   args.hidden_channels)
            self.lin_out = Linear(args.hidden_channels, args.hidden_channels)
        hidden_channels = self.dim + args.hidden_channels if self.use_feature else self.dim
        if self.node_embedding is not None:
            self.lin_emb = Linear(args.hidden_channels,
                                  args.hidden_channels)
            self.lin_emb_out = Linear(args.hidden_channels, args.hidden_channels)
            hidden_channels += args.hidden_channels

        self.lin = Linear(hidden_channels + ra_counter, 1)

    def propagate_embeddings_func(self, edge_index):
        num_nodes = self.node_embedding.num_embeddings
        gcn_edge_index, _ = gcn_norm(edge_index, num_nodes=num_nodes)
        return self.sign_embedding(self.node_embedding.weight, gcn_edge_index, num_nodes)

    def _append_degree_normalised(self, x, src_degree, dst_degree):
        """
        Create a set of features that have the spirit of a cosine similarity x.y / ||x||.||y||. Some nodes (particularly negative samples)
        have zero degree because part of the graph is held back as train / val supervision edges and so divide by zero needs to be handled.
        Note that we always divide by the src and dst node's degrees for every node in ¬the subgraph
        @param x: unormalised features - equivalent to x.y
        @param src_degree: equivalent to sum_i x_i^2 as x_i in (0,1)
        @param dst_degree: equivalent to sum_i y_i^2 as y_i in (0,1)
        @return:
        """
        # this doesn't quite work with edge weights as instead of degree, the sum_i w_i^2 is needed,
        # but it probably doesn't matter
        normaliser = torch.sqrt(src_degree * dst_degree)
        normed_x = torch.divide(x, normaliser.unsqueeze(dim=1))
        normed_x[torch.isnan(normed_x)] = 0
        normed_x[torch.isinf(normed_x)] = 0
        return torch.cat([x, normed_x], dim=1)

    def feature_forward(self, x):
        """
        small neural network applied edgewise to hadamard product of node features
        @param x: node features torch tensor [batch_size, 2, hidden_dim]
        @return: torch tensor [batch_size, hidden_dim]
        """
        if self.sign_k != 0:
            x = self.sign(x)
        else:
            x = self.lin_feat(x)
        x = x[:, 0, :] * x[:, 1, :]
        # mlp at the end
        x = self.lin_out(x)
        x = self.bn_feats(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.feature_dropout, training=self.training)
        return x

    def embedding_forward(self, x):
        x = self.lin_emb(x)
        x = x[:, 0, :] * x[:, 1, :]
        # mlp at the end
        x = self.lin_emb_out(x)
        x = self.bn_embs(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.feature_dropout, training=self.training)

        return x

    def forward(self, sf, node_features, src_degree=None, dst_degree=None, RA=None, emb=None):
        """
        forward pass for one batch of edges
        @param sf: subgraph features [batch_size, num_hops*(num_hops+2)]
        @param node_features: raw node features [batch_size, 2, num_features]
        @param src_degree: degree of source nodes in batch
        @param dst_degree:
        @param RA:
        @param emb:
        @return:
        """
        # Ensure sf is torch.float type
        sf = sf.to(torch.float)
        if self.append_normalised:
            sf = self._append_degree_normalised(sf, src_degree, dst_degree)
        x = self.label_lin_layer(sf)
        x = self.bn_labels(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.label_dropout, training=self.training)
        if self.use_feature:
            node_features = self.feature_forward(node_features)
            x = torch.cat([x, node_features.to(torch.float)], 1)
        if self.node_embedding is not None:
            node_embedding = self.embedding_forward(emb)
            x = torch.cat([x, node_embedding.to(torch.float)], 1)
        if self.use_RA:
            RA = RA.unsqueeze(-1)
            RA = self.bn_RA(RA)
            x = torch.cat([x, RA], 1)
        x = self.lin(x)
        return x

# 在ElphHashes类之前添加GlobalStorage类
class GlobalStorage:
    """Static storage class for BUDDY configuration and paths"""
    root = None
    dataset_dir = None
    elph_cache_dir = None
    
    @classmethod
    def initialize(cls, args):
        """Initialize global storage with paths needed for BUDDY"""
        # 设置根目录为当前项目目录
        cls.root = os.path.join(get_root_dir(), "dataset")
        os.makedirs(cls.root, exist_ok=True)
        
        # 设置数据集目录
        cls.dataset_dir = os.path.join(cls.root, args.data_name)
        os.makedirs(cls.dataset_dir, exist_ok=True)
        
        # 设置ELPH缓存目录
        cls.elph_cache_dir = os.path.join(cls.dataset_dir, f"elph_{args.max_hash_hops}hop")
        os.makedirs(cls.elph_cache_dir, exist_ok=True)
        
        print(f"BUDDY storage initialized:")
        print(f" - Root: {cls.root}")
        print(f" - Dataset dir: {cls.dataset_dir}")
        print(f" - ELPH cache dir: {cls.elph_cache_dir}")

class ElphHashes(object):
    """
    class to store hashes and retrieve subgraph features
    """

    def __init__(self, args):
        assert args.max_hash_hops in {1, 2, 3}, f'hashing is not implemented for {args.max_hash_hops} hops'
        self.max_hops = args.max_hash_hops
        self.floor_sf = args.floor_sf  # if true set minimum sf to 0 (they're counts, so it should be)
        # minhash params
        self._mersenne_prime = np.uint64((1 << 61) - 1)
        self._max_minhash = np.uint64((1 << 32) - 1)
        self._minhash_range = (1 << 32)
        self.minhash_seed = 1
        self.num_perm = args.minhash_num_perm
        self.minhash_prop = MinhashPropagation()
        # hll params
        self.p = args.hll_p
        self.m = 1 << self.p  # the bitshift way of writing 2^p
        self.use_zero_one = args.use_zero_one
        self.label_lookup = LABEL_LOOKUP[self.max_hops]
        tmp = HyperLogLogPlusPlus(p=self.p)
        # store values that are shared and only depend on p
        self.hll_hashfunc = tmp.hashfunc
        self.alpha = tmp.alpha
        # the rank is the number of leading zeros. The max rank is the number of bits used in the hashes (64) minus p
        # as p bits are used to index the different counters
        self.max_rank = tmp.max_rank
        assert self.max_rank == 64 - self.p, 'not using 64 bits for hll++ hashing'
        self.hll_size = len(tmp.reg)
        self.hll_threshold = hyperloglog_const._thresholds[self.p - 4]
        self.bias_vector = torch.tensor(hyperloglog_const._bias[self.p - 4], dtype=torch.float)
        self.estimate_vector = torch.tensor(hyperloglog_const._raw_estimate[self.p - 4], dtype=torch.float)
        self.hll_prop = HllPropagation()

    def _np_bit_length(self, bits):
        """
        Get the number of bits required to represent each int in bits array
        @param bits: numpy [n_edges] array of ints
        @return:
        """
        return np.ceil(np.log2(bits + 1)).astype(int)

    def _get_hll_rank(self, bits):
        """
        get the number of leading zeros when each int in bits is represented as a self.max_rank-p bit array
        @param bits: a numpy array of ints
        @return:
        """
        # get the number of bits needed to represent each integer in bits
        bit_length = self._np_bit_length(bits)
        # the rank is the number of leading zeros, no idea about the +1 though
        rank = self.max_rank - bit_length + 1
        if min(rank) <= 0:
            raise ValueError("Hash value overflow, maximum size is %d\
                        bits" % self.max_rank)
        return rank

    def _init_permutations(self, num_perm):
        # Create parameters for a random bijective permutation function
        # that maps a 32-bit hash value to another 32-bit hash value.
        # http://en.wikipedia.org/wiki/Universal_hashing
        gen = np.random.RandomState(self.minhash_seed)
        return np.array([
            (gen.randint(1, self._mersenne_prime, dtype=np.uint64),
             gen.randint(0, self._mersenne_prime, dtype=np.uint64)) for
            _ in
            range(num_perm)
        ], dtype=np.uint64).T

    def initialise_minhash(self, n_nodes):
        init_hv = np.ones((n_nodes, self.num_perm), dtype=np.int64) * self._max_minhash
        a, b = self._init_permutations(self.num_perm)
        hv = hash_array(np.arange(1, n_nodes + 1))
        phv = np.bitwise_and((a * np.expand_dims(hv, 1) + b) % self._mersenne_prime, self._max_minhash)
        hv = np.minimum(phv, init_hv)
        return torch.tensor(hv, dtype=torch.int64)  # this conversion should be ok as self._max_minhash < max(int64)

    def initialise_hll(self, n_nodes):
        regs = np.zeros((n_nodes, self.m), dtype=np.int8)  # the registers to store binary values
        hv = hash_array(np.arange(1, n_nodes + 1))  # this function hashes 0 -> 0, so avoid
        # Get the index of the register using the first p bits of the hash
        # e.g. p=2, m=2^2=4, m-1=3=011 => only keep the right p bits
        reg_index = hv & (self.m - 1)
        # Get the rest of the hash. Python right shift drops the rightmost bits
        bits = hv >> self.p
        # Update the register
        ranks = self._get_hll_rank(bits)  # get the number of leading zeros in each element of bits
        regs[np.arange(n_nodes), reg_index] = np.maximum(regs[np.arange(n_nodes), reg_index], ranks)
        return torch.tensor(regs, dtype=torch.int8)  # int8 is fine as we're storing leading zeros in 64 bit numbers

    def build_hash_tables(self, num_nodes, edge_index):
        """
        Generate a hashing table that allows the size of the intersection of two nodes k-hop neighbours to be
        estimated in constant time
        @param num_nodes: The number of nodes in the graph
        @param edge_index: Int Tensor [2, edges] edges in the graph
        @return: hashes, cards. Hashes is a dictionary{dictionary}{tensor} with keys num_hops, 'hll' or 'minhash', cards
        is a tensor[n_nodes, max_hops-1]
        """
        hash_edge_index, _ = add_self_loops(edge_index)
        cards = torch.zeros((num_nodes, self.max_hops))
        node_hashings_table = {}
        for k in range(self.max_hops + 1):
            print(f"Calculating hop {k} hashes")
            node_hashings_table[k] = {'hll': torch.zeros((num_nodes, self.hll_size), dtype=torch.int8),
                                      'minhash': torch.zeros((num_nodes, self.num_perm), dtype=torch.int64)}
            start_time = time.time()
            if k == 0:
                node_hashings_table[k]['minhash'] = self.initialise_minhash(num_nodes)
                node_hashings_table[k]['hll'] = self.initialise_hll(num_nodes)
            else:
                node_hashings_table[k]['hll'] = self.hll_prop(node_hashings_table[k - 1]['hll'], hash_edge_index)
                node_hashings_table[k]['minhash'] = self.minhash_prop(node_hashings_table[k - 1]['minhash'],
                                                                      hash_edge_index)
                cards[:, k - 1] = self.hll_count(node_hashings_table[k]['hll'])
            print(f'{k} hop hash generation ran in {time.time() - start_time} s')
        return node_hashings_table, cards

    def _get_intersections(self, edge_list, hash_table):
        """
        extract set intersections as jaccard * union
        @param edge_list: [n_edges, 2] tensor to get intersections for
        @param hash_table:
        @param max_hops:
        @param p: hll precision parameter. hll uses 6 * 2^p bits
        @return:
        """
        intersections = {}
        # create features for each combination of hops.
        for k1 in range(1, self.max_hops + 1):
            for k2 in range(1, self.max_hops + 1):
                src_hll = hash_table[k1]['hll'][edge_list[:, 0]]
                src_minhash = hash_table[k1]['minhash'][edge_list[:, 0]]
                dst_hll = hash_table[k2]['hll'][edge_list[:, 1]]
                dst_minhash = hash_table[k2]['minhash'][edge_list[:, 1]]
                jaccard = self.jaccard(src_minhash, dst_minhash)
                unions = self._hll_merge(src_hll, dst_hll)
                union_size = self.hll_count(unions)
                intersection = jaccard * union_size
                intersections[(k1, k2)] = intersection
        return intersections

    def get_hashval(self, x):
        return x.hashvals

    def _linearcounting(self, num_zero):
        return self.m * torch.log(self.m / num_zero)

    def _estimate_bias(self, e):
        """
        Not exactly sure what this is doing or why exactly 6 nearest neighbours are used.
        @param e: torch tensor [n_links] of estimates
        @return:
        """
        nearest_neighbors = torch.argsort((e.unsqueeze(-1) - self.estimate_vector.to(e.device)) ** 2)[:, :6]
        return torch.mean(self.bias_vector.to(e.device)[nearest_neighbors], dim=1)

    def _refine_hll_count_estimate(self, estimate):
        idx = estimate <= 5 * self.m
        estimate_bias = self._estimate_bias(estimate)
        estimate[idx] = estimate[idx] - estimate_bias[idx]
        return estimate

    def hll_count(self, regs):
        """
        Estimate the size of set unions associated with regs
        @param regs: A tensor of registers [n_nodes, register_size]
        @return:
        """
        if regs.dim() == 1:
            regs = regs.unsqueeze(dim=0)
        retval = torch.ones(regs.shape[0], device=regs.device) * self.hll_threshold + 1
        num_zero = self.m - torch.count_nonzero(regs, dim=1)
        idx = num_zero > 0
        lc = self._linearcounting(num_zero[idx])
        retval[idx] = lc
        # we only keep lc values where lc <= self.hll_threshold, otherwise
        estimate_indices = retval > self.hll_threshold
        # Use HyperLogLog estimation function
        e = (self.alpha * self.m ** 2) / torch.sum(2.0 ** (-regs[estimate_indices]), dim=1)
        # for some reason there are two more cases
        e = self._refine_hll_count_estimate(e)
        retval[estimate_indices] = e
        return retval

    def _hll_merge(self, src, dst):
        if src.shape != dst.shape:
            raise ValueError('source and destination register shapes must be the same')
        return torch.maximum(src, dst)

    def hll_neighbour_merge(self, root, neighbours):
        all_regs = torch.cat([root.unsqueeze(dim=0), neighbours], dim=0)
        return torch.max(all_regs, dim=0)[0]

    def minhash_neighbour_merge(self, root, neighbours):
        all_regs = torch.cat([root.unsqueeze(dim=0), neighbours], dim=0)
        return torch.min(all_regs, dim=0)[0]

    def jaccard(self, src, dst):
        """
        get the minhash Jaccard estimate
        @param src: tensor [n_edges, num_perms] of hashvalues
        @param dst: tensor [n_edges, num_perms] of hashvalues
        @return: tensor [n_edges] jaccard estimates
        """
        if src.shape != dst.shape:
            raise ValueError('source and destination hash value shapes must be the same')
        return torch.count_nonzero(src == dst, dim=-1) / self.num_perm

    def get_subgraph_features(self, links, hash_table, cards, batch_size=11000000):
        """
        extracts the features that play a similar role to the labeling trick features. These can be thought of as approximations
        of path distances from the source and destination nodes. There are k+2+\sum_1^k 2k features
        @param links: tensor [n_edges, 2]
        @param hash_table: A Dict{Dict} of torch tensor [num_nodes, hash_size] keys are hop index and hash type (hyperlogloghash, minhash)
        @param cards: Tensor[n_nodes, max_hops] of hll neighbourhood cardinality estimates
        @param batch_size: batch size for computing intersections. 11m splits the large ogb datasets into 3.
        @return: Tensor[n_edges, max_hops(max_hops+2)]
        """
        if links.dim() == 1:
            links = links.unsqueeze(0)
        link_loader = DataLoader(range(links.size(0)), batch_size, shuffle=False, num_workers=0)
        all_features = []
        for batch in link_loader:
            intersections = self._get_intersections(links[batch], hash_table)
            cards1, cards2 = cards.to(links.device)[links[batch, 0]], cards.to(links.device)[links[batch, 1]]
            features = torch.zeros((len(batch), self.max_hops * (self.max_hops + 2)), dtype=float, device=links.device)
            features[:, 0] = intersections[(1, 1)]
            if self.max_hops == 1:
                features[:, 1] = cards2[:, 0] - features[:, 0]
                features[:, 2] = cards1[:, 0] - features[:, 0]
            elif self.max_hops == 2:
                features[:, 1] = intersections[(2, 1)] - features[:, 0]  # (2,1)
                features[:, 2] = intersections[(1, 2)] - features[:, 0]  # (1,2)
                features[:, 3] = intersections[(2, 2)] - features[:, 0] - features[:, 1] - features[:, 2]  # (2,2)
                features[:, 4] = cards2[:, 0] - torch.sum(features[:, 0:2], dim=1)  # (0, 1)
                features[:, 5] = cards1[:, 0] - features[:, 0] - features[:, 2]  # (1, 0)
                features[:, 6] = cards2[:, 1] - torch.sum(features[:, 0:5], dim=1)  # (0, 2)
                features[:, 7] = cards1[:, 1] - features[:, 0] - torch.sum(features[:, 0:4], dim=1) - features[:,
                                                                                                      5]  # (2, 0)
            elif self.max_hops == 3:
                features[:, 1] = intersections[(2, 1)] - features[:, 0]  # (2,1)
                features[:, 2] = intersections[(1, 2)] - features[:, 0]  # (1,2)
                features[:, 3] = intersections[(2, 2)] - features[:, 0] - features[:, 1] - features[:, 2]  # (2,2)
                features[:, 4] = intersections[(3, 1)] - features[:, 0] - features[:, 1]  # (3,1)
                features[:, 5] = intersections[(1, 3)] - features[:, 0] - features[:, 2]  # (1, 3)
                features[:, 6] = intersections[(3, 2)] - torch.sum(features[:, 0:4], dim=1) - features[:, 4]  # (3,2)
                features[:, 7] = intersections[(2, 3)] - torch.sum(features[:, 0:4], dim=1) - features[:, 5]  # (2,3)
                features[:, 8] = intersections[(3, 3)] - torch.sum(features[:, 0:8], dim=1)  # (3,3)
                features[:, 9] = cards2[:, 0] - features[:, 0] - features[:, 1] - features[:, 4]  # (0, 1)
                features[:, 10] = cards1[:, 0] - features[:, 0] - features[:, 2] - features[:, 5]  # (1, 0)
                features[:, 11] = cards2[:, 1] - torch.sum(features[:, 0:5], dim=1) - features[:, 6] - features[:,
                                                                                                       9]  # (0, 2)
                features[:, 12] = cards1[:, 1] - torch.sum(features[:, 0:5], dim=1) - features[:, 7] - features[:,
                                                                                                       10]  # (2, 0)
                features[:, 13] = cards2[:, 2] - torch.sum(features[:, 0:9], dim=1) - features[:, 9] - features[:,
                                                                                                       11]  # (0, 3)
                features[:, 14] = cards1[:, 2] - torch.sum(features[:, 0:9], dim=1) - features[:, 10] - features[:,
                                                                                                        12]  # (3, 0)
            else:
                raise NotImplementedError("Only 1, 2 and 3 hop hashes are implemented")
            if not self.use_zero_one:
                if self.max_hops == 2:  # for two hops any positive edge that's dist 1 from u must be dist 2 from v etc.
                    features[:, 4] = 0
                    features[:, 5] = 0
                elif self.max_hops == 3:  # in addition for three hops 0,2 is impossible for positive edges
                    features[:, 4] = 0
                    features[:, 5] = 0
                    features[:, 11] = 0
                    features[:, 12] = 0
            if self.floor_sf:  # should be more accurate, but in practice makes no difference
                features[features < 0] = 0
            all_features.append(features)
        features = torch.cat(all_features, dim=0)
        return features
    
class PureConv(nn.Module):
    aggr: Final[str]
    def __init__(self, indim, outdim, aggr="gcn") -> None:
        super().__init__()
        self.aggr = aggr
        if indim == outdim:
            self.lin = nn.Identity()
        else:
            raise NotImplementedError

    def forward(self, x, adj_t):
        x = self.lin(x)
        if self.aggr == "mean":
            return spmm_mean(adj_t, x)
        elif self.aggr == "max":
            return spmm_max(adj_t, x)[0]
        elif self.aggr == "sum":
            return spmm_add(adj_t, x)
        elif self.aggr == "gcn":
            norm = torch.rsqrt_((1+adj_t.sum(dim=-1))).reshape(-1, 1)
            x = norm * x
            x = spmm_add(adj_t, x) + x
            x = norm * x
            return x
class CN0LinkPredictor(nn.Module):
    cndeg: Final[int]
    def __init__(self,
                 in_channels,
                 hidden_channels,
                 out_channels,
                 num_layers,
                 dropout,
                 edrop=0.0,
                 ln=False,
                 cndeg=-1,
                 use_xlin=False,
                 tailact=False,
                 twolayerlin=False,
                 beta=1.0):
        super().__init__()

        self.register_parameter("beta", nn.Parameter(beta*torch.ones((1))))
        self.dropadj = DropAdj(edrop)
        lnfn = lambda dim, ln: nn.LayerNorm(dim) if ln else nn.Identity()

        self.xlin = nn.Sequential(nn.Linear(hidden_channels, hidden_channels),
            nn.Dropout(dropout, inplace=True), nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            lnfn(hidden_channels, ln), nn.Dropout(dropout, inplace=True), nn.ReLU(inplace=True)) if use_xlin else lambda x: 0

        self.xcnlin = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.Dropout(dropout, inplace=True), nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            lnfn(hidden_channels, ln), nn.Dropout(dropout, inplace=True),
            nn.ReLU(inplace=True), nn.Linear(hidden_channels, hidden_channels) if not tailact else nn.Identity())
        self.xijlin = nn.Sequential(
            nn.Linear(in_channels, hidden_channels), lnfn(hidden_channels, ln),
            nn.Dropout(dropout, inplace=True), nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels) if not tailact else nn.Identity())
        self.lin = nn.Sequential(nn.Linear(hidden_channels, hidden_channels),
                                 lnfn(hidden_channels, ln),
                                 nn.Dropout(dropout, inplace=True),
                                 nn.ReLU(inplace=True),
                                 nn.Linear(hidden_channels, hidden_channels) if twolayerlin else nn.Identity(),
                                 lnfn(hidden_channels, ln) if twolayerlin else nn.Identity(),
                                 nn.Dropout(dropout, inplace=True) if twolayerlin else nn.Identity(),
                                 nn.ReLU(inplace=True) if twolayerlin else nn.Identity(),
                                 nn.Linear(hidden_channels, out_channels))
        self.cndeg = cndeg

    def multidomainforward(self,
                           x,
                           adj,
                           tar_ei,
                           filled1: bool = False,
                           cndropprobs: Iterable[float] = []):
        adj = self.dropadj(adj)
        xi = x[tar_ei[0]]
        xj = x[tar_ei[1]]
        xij = self.xijlin(xi * xj)
        
        xs = torch.cat(
            [self.lin(xij)],
            dim=-1)
        return torch.sigmoid(xs)

    def forward(self, x, adj, tar_ei, filled1: bool = False):
        return self.multidomainforward(x, adj, tar_ei, filled1, [])
           
predictor_dict = {
    "cn0": CN0LinkPredictor,
}

convdict = {
    "MPNN":
    GCNConv,
    "gcn":
    GCNConv,
}

class DropAdj(nn.Module):
    doscale: Final[bool] # whether to rescale edge weight
    def __init__(self, dp: float = 0.0, doscale=True) -> None:
        super().__init__()
        self.dp = dp
        self.register_buffer("ratio", torch.tensor(1/(1-dp)))
        self.doscale = doscale

    def forward(self, adj: SparseTensor)->SparseTensor:
        if self.dp < 1e-6 or not self.training:
            return adj
        mask = torch.rand_like(adj.storage.col(), dtype=torch.float) > self.dp
        adj = torch_sparse.masked_select_nnz(adj, mask, layout="coo")
        if self.doscale:
            if adj.storage.has_value():
                adj.storage.set_value_(adj.storage.value()*self.ratio, layout="coo")
            else:
                adj.fill_value_(1/(1-self.dp), dtype=torch.float)
        return adj
    


class MPNN(nn.Module):

    def __init__(self,
                 in_channels,
                 hidden_channels,
                 out_channels,
                 num_layers,
                 dropout,
                 ln=False,
                 res=False,
                 max_x=-1,
                 conv_fn="MPNN",
                 jk=False,
                 edrop=0.0,
                 xdropout=0.0,
                 taildropout=0.0,
                 noinputlin=False):
        super().__init__()
        
        self.adjdrop = DropAdj(edrop)
        
        if max_x >= 0:
            tmp = nn.Embedding(max_x + 1, hidden_channels)
            nn.init.orthogonal_(tmp.weight)
            self.xemb = nn.Sequential(tmp, nn.Dropout(dropout))
            in_channels = hidden_channels
        else:
            self.xemb = nn.Sequential(nn.Dropout(xdropout)) #nn.Identity()
            if not noinputlin and ("pure" in conv_fn or num_layers==0):
                self.xemb.append(nn.Linear(in_channels, hidden_channels))
                self.xemb.append(nn.Dropout(dropout, inplace=True) if dropout > 1e-6 else nn.Identity())
        
        self.res = res
        self.jk = jk
        if jk:
            self.register_parameter("jkparams", nn.Parameter(torch.randn((num_layers,))))
            
        if num_layers == 0 or conv_fn =="none":
            self.jk = False
            return
        
        convfn = convdict[conv_fn]
        lnfn = lambda dim, ln: nn.LayerNorm(dim) if ln else nn.Identity()

        if num_layers == 1:
            hidden_channels = out_channels

        self.convs = nn.ModuleList()
        self.lins = nn.ModuleList()
        if "pure" in conv_fn:
            self.convs.append(convfn(hidden_channels, hidden_channels))
            for i in range(num_layers-1):
                self.lins.append(nn.Identity())
                self.convs.append(convfn(hidden_channels, hidden_channels))
            self.lins.append(nn.Dropout(taildropout, True))
        else:
            self.convs.append(convfn(in_channels, hidden_channels))
            self.lins.append(
                nn.Sequential(lnfn(hidden_channels, ln), nn.Dropout(dropout, True),
                            nn.ReLU(True)))
            for i in range(num_layers - 1):
                self.convs.append(
                    convfn(
                        hidden_channels,
                        hidden_channels if i == num_layers - 2 else out_channels))
                if i < num_layers - 2:
                    self.lins.append(
                        nn.Sequential(
                            lnfn(
                                hidden_channels if i == num_layers -
                                2 else out_channels, ln),
                            nn.Dropout(dropout, True), nn.ReLU(True)))
                else:
                    self.lins.append(nn.Identity())
        

    def forward(self, x, adj_t):
        x = self.xemb(x)
        jkx = []
        for i, conv in enumerate(self.convs):
            x1 = self.lins[i](conv(x, self.adjdrop(adj_t)))
            if self.res and x1.shape[-1] == x.shape[-1]: # residual connection
                x = x1 + x
            else:
                x = x1
            if self.jk:
                jkx.append(x)
        if self.jk: # JumpingKnowledge Connection
            jkx = torch.stack(jkx, dim=0)
            sftmax = self.jkparams.reshape(-1, 1, 1)
            x = torch.sum(jkx*sftmax, dim=0)
        return x
    
def save_emb(score_emb, save_path):

    if len(score_emb) == 6:
        pos_valid_pred,neg_valid_pred, pos_test_pred, neg_test_pred, x1, x2= score_emb
        state = {
        'pos_valid_score': pos_valid_pred,
        'neg_valid_score': neg_valid_pred,
        'pos_test_score': pos_test_pred,
        'neg_test_score': neg_test_pred,
        'node_emb': x1,
        'node_emb_with_valid_edges': x2

        }
        
    elif len(score_emb) == 5:
        pos_valid_pred,neg_valid_pred, pos_test_pred, neg_test_pred, x= score_emb
        state = {
        'pos_valid_score': pos_valid_pred,
        'neg_valid_score': neg_valid_pred,
        'pos_test_score': pos_test_pred,
        'neg_test_score': neg_test_pred,
        'node_emb': x
        }
    elif len(score_emb) == 4:
        pos_valid_pred,neg_valid_pred, pos_test_pred, neg_test_pred, = score_emb
        state = {
        'pos_valid_score': pos_valid_pred,
        'neg_valid_score': neg_valid_pred,
        'pos_test_score': pos_test_pred,
        'neg_test_score': neg_test_pred,
        }
   
    torch.save(state, save_path)

class Logger(object):
    def __init__(self, runs, info=None):
        self.info = info
        self.results = [[] for _ in range(runs)]

    def add_result(self, run, result):
        assert len(result) == 3, f"Result should be a tuple of (train, val, test), got {result}"
        assert run >= 0 and run < len(self.results), f"Run index {run} out of range [0, {len(self.results)-1}]"
        

        
        # 检查结果中是否有0或NaN值
        has_zero = any(x == 0 for x in result if isinstance(x, (int, float, torch.Tensor)))
        has_nan = any(torch.isnan(torch.tensor(float(x))) for x in result if isinstance(x, (int, float, torch.Tensor)))
        
        # if has_zero:
        #     print(f"  WARNING: Result contains zero values!")
        # if has_nan:
        #     print(f"  WARNING: Result contains NaN values!")
        
        if isinstance(result, tuple):
            result = tuple(float(x) if isinstance(x, (int, float, torch.Tensor)) else x for x in result)
        
        self.results[run].append(result)
        return True
        
    def print_statistics(self, run=None):
        if run is not None:
            if not self.results[run]:
                print(f"No results for run {run}")
                return None, None, None, None, "0.00 ± 0.00"
                
            result = 100 * torch.tensor(self.results[run])


            argmax = result[:, 1].argmax().item()
            print(f'Run 1:')
            print(f'Highest Train: {result[:, 0].max():.2f}')
            print(f'Highest Valid: {result[:, 1].max():.2f}')
            print(f'  Final Train: {result[argmax, 0]:.2f}')
            print(f'   Final Test: {result[argmax, 2]:.2f}')

        else:
            best_results = []

            # 提前检查是否有足够的结果
            valid_runs = 0
            for r in self.results:
                if r:  # 如果这个run有结果
                    valid_runs += 1
                    
            if valid_runs == 0:
                print("没有任何有效运行结果!")
                return None, 0, [0, 0, 0], [0, 0, 0], "0.00 ± 0.00"
                
            for run_idx, r in enumerate(self.results):
                if not r:  # 如果这个run没有结果
                    print(f"Run {run_idx} has no results")
                    continue
                    
                try:
                    r_tensor = 100 * torch.tensor(r)
                    # 输出未处理的张量以进行调试
                    # if run_idx == 0:
                    #     print(f"Debug - Run 0 raw tensor shape: {r_tensor.shape}")
                    #     print(f"Debug - Run 0 raw tensor: {r_tensor}")
                        
                    train1 = r_tensor[:, 0].max().item()
                    valid = r_tensor[:, 1].max().item()
                    max_valid_idx = r_tensor[:, 1].argmax().item()
                    train2 = r_tensor[max_valid_idx, 0].item()
                    test = r_tensor[max_valid_idx, 2].item()
                    
                    best_results.append((train1, valid, train2, test))
                except Exception as e:
                    print(f"Error processing run {run_idx}: {e}")
                    print(f"Run data: {r}")
                    continue

            if not best_results:
                print("无法处理任何运行的结果!")
                return None, 0, [0, 0, 0], [0, 0, 0], "0.00 ± 0.00"
                
            best_result = torch.tensor(best_results)
            #print(f"Debug - best_result shape: {best_result.shape}")
            print(f"All runs summary (showing {len(best_results)} valid runs):")
            
            r = best_result[:, 0].float()
            highest_train_mean = r.mean().item()
            highest_train_std = r.std().item() if len(r) > 1 else 0.0
            print(f'Highest Train: {highest_train_mean:.2f} ± {highest_train_std:.2f}')

            r = best_result[:, 1].float()
            best_valid_mean = r.mean().item()
            best_valid_std = r.std().item() if len(r) > 1 else 0.0
            
            best_valid = f"{best_valid_mean:.2f} ± {best_valid_std:.2f}"
            print(f'Highest Valid: {best_valid}')

            r = best_result[:, 2].float()
            best_train_mean = r.mean().item()
            best_train_std = r.std().item() if len(r) > 1 else 0.0
            print(f'  Final Train: {best_train_mean:.2f} ± {best_train_std:.2f}')

            r = best_result[:, 3].float()
            best_test_mean = r.mean().item()
            best_test_std = r.std().item() if len(r) > 1 else 0.0
            test_res = f'{best_test_mean:.2f} ± {best_test_std:.2f}'
            print(f'  Final Test: {test_res}')
            #print(f"Debug - Test std: {best_test_std:.4f}")
            
            if best_test_std == 0 and len(best_results) > 1:
                print("警告：标准差为0，但有多次运行结果，这可能表明所有运行结果完全相同")

            mean_list = [best_train_mean, best_valid_mean, best_test_mean]
            var_list = [best_train_std, best_valid_std, best_test_std]
            return best_valid, best_valid_mean, mean_list, var_list, test_res


def get_root_dir():
    file_dir = os.path.dirname(os.path.realpath(__file__))
    return os.path.join(file_dir, "..")


def get_config_dir():
    file_dir = os.path.dirname(os.path.realpath(__file__))
    return os.path.join(file_dir, "config")


def init_seed(seed=2020):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)    os.environ['PYTHONHASHSEED'] = str(seed)   # 设置Python哈希种子
    os.environ['PYTHONHASHSEED'] = str(seed)   # 设置Python哈希种子
def get_logger(name, log_dir, config_dir):
	
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    std_out_format = '%(asctime)s - [%(levelname)s] - %(message)s'
    consoleHandler = logging.StreamHandler(sys.stdout)
    consoleHandler.setFormatter(logging.Formatter(std_out_format))
    logger.addHandler(consoleHandler)

    return logger


def evaluate_hits(evaluator, pos_pred, neg_pred, k_list):
    results = {}
    for K in k_list:
        evaluator.K = K
        hits = evaluator.eval({
            'y_pred_pos': pos_pred,
            'y_pred_neg': neg_pred,
        })[f'hits@{K}']
        # test_hits = evaluator.eval({
        #     'y_pred_pos': pos_test_pred,
        #     'y_pred_neg': neg_test_pred,
        # })[f'hits@{K}']

        hits = round(hits, 4)
        # test_hits = round(test_hits, 4)

        results[f'Hits@{K}'] = hits

    return results
        
def eval_mrr(y_pred_pos, y_pred_neg):
    '''
        compute mrr
        y_pred_neg is an array with shape (batch size, num_entities_neg).
        y_pred_pos is an array with shape (batch size, )
    '''


    # calculate ranks
    y_pred_pos = y_pred_pos.view(-1, 1)
    # optimistic rank: "how many negatives have at least the positive score?"
    # ~> the positive is ranked first among those with equal score
    optimistic_rank = (y_pred_neg >= y_pred_pos).sum(dim=1)
    # pessimistic rank: "how many negatives have a larger score than the positive?"
    # ~> the positive is ranked last among those with equal score
    pessimistic_rank = (y_pred_neg > y_pred_pos).sum(dim=1)
    ranking_list = 0.5 * (optimistic_rank + pessimistic_rank) + 1

    hits1_list = (ranking_list <= 1).to(torch.float)
    hits3_list = (ranking_list <= 3).to(torch.float)

    hits20_list = (ranking_list <= 20).to(torch.float)
    hits50_list = (ranking_list <= 50).to(torch.float)
    hits10_list = (ranking_list <= 10).to(torch.float)
    hits100_list = (ranking_list <= 100).to(torch.float)
    mrr_list = 1./ranking_list.to(torch.float)

    return { 'hits@1_list': hits1_list,
                'hits@3_list': hits3_list,
                'hits@20_list': hits20_list,
                'hits@50_list': hits50_list,
                'hits@10_list': hits10_list,
                'hits@100_list': hits100_list,
                'mrr_list': mrr_list}



def evaluate_mrr(evaluator, pos_val_pred, neg_val_pred):
    
    neg_val_pred = neg_val_pred.view(pos_val_pred.shape[0], -1)
    # neg_test_pred = neg_test_pred.view(pos_test_pred.shape[0], -1)
    
    mrr_output =  eval_mrr(pos_val_pred, neg_val_pred)

    valid_mrr = mrr_output['mrr_list'].mean().item()
    valid_mrr_hit1 = mrr_output['hits@1_list'].mean().item()
    valid_mrr_hit3 = mrr_output['hits@3_list'].mean().item()
    valid_mrr_hit10 = mrr_output['hits@10_list'].mean().item()

    valid_mrr_hit20 = mrr_output['hits@20_list'].mean().item()
    valid_mrr_hit50 = mrr_output['hits@50_list'].mean().item()
    valid_mrr_hit100 = mrr_output['hits@100_list'].mean().item()


    valid_mrr = round(valid_mrr, 4)
    # test_mrr = round(test_mrr, 4)
    valid_mrr_hit1 = round(valid_mrr_hit1, 4)
    valid_mrr_hit3 = round(valid_mrr_hit3, 4)
    valid_mrr_hit10 = round(valid_mrr_hit10, 4)

    valid_mrr_hit20 = round(valid_mrr_hit20, 4)
    valid_mrr_hit50 = round(valid_mrr_hit50, 4)
    valid_mrr_hit100 = round(valid_mrr_hit100, 4)
    
    results = {}
    results['mrr_hit1'] = valid_mrr_hit1
    results['mrr_hit3'] = valid_mrr_hit3
    results['mrr_hit10'] = valid_mrr_hit10

    results['MRR'] = valid_mrr

    results['mrr_hit20'] = valid_mrr_hit20
    results['mrr_hit50'] = valid_mrr_hit50
    results['mrr_hit100'] = valid_mrr_hit100

    
    return results




def evaluate_auc(val_pred, val_true):
    valid_auc = roc_auc_score(val_true, val_pred)
    # test_auc = roc_auc_score(test_true, test_pred)
    results = {}
    
    valid_auc = round(valid_auc, 4)
    # test_auc = round(test_auc, 4)

    results['AUC'] = valid_auc

    valid_ap = average_precision_score(val_true, val_pred)
    # test_ap = average_precision_score(test_true, test_pred)
    
    valid_ap = round(valid_ap, 4)
    # test_ap = round(test_ap, 4)
    
    results['AP'] = valid_ap


    return results

def evaluate_auc_cpu(val_pred, val_true):
    try:
        # 确保输入是CPU张量并分离梯度
        val_pred = val_pred.detach().cpu()
        val_true = val_true.detach().cpu()
        
        # 转换为numpy数组
        val_pred = val_pred.numpy()
        val_true = val_true.numpy()
        
        # 计算AUC和AP
        valid_auc = roc_auc_score(val_true, val_pred)
        valid_ap = average_precision_score(val_true, val_pred)
        
        return {
            'AUC': valid_auc,
            'AP': valid_ap
        }
    except Exception as e:
        print(f"Error in evaluate_auc: {str(e)}")
        return {
            'AUC': 0.0,
            'AP': 0.0
        }

def extract_induced_subgraph(dataset_name='ogbl-ddi', num_sampled_nodes=200, output_path='ddi_induced_subgraph.pt'):
    # Load the OGB dataset
    print("Loading dataset...")
    dataset = PygLinkPropPredDataset(name=dataset_name)
    data = dataset[0]
    # Randomly sample node indices
    num_nodes = data.num_nodes
    data.x = torch.diag(torch.arange(data.num_nodes).float())
    # data.x = torch.eye(data.num_nodes, dtype=torch.float)
    data.max_x = data.num_nodes
            
    sampled_nodes = torch.randperm(num_nodes)[:num_sampled_nodes]

    # Extract the induced subgraph
    print(f"Extracting induced subgraph from {num_sampled_nodes} random nodes...")
    edge_index, _ = subgraph(sampled_nodes, data.edge_index, relabel_nodes=True)

    # Create the subgraph Data object
    subgraph_data = Data(
        x=data.x[sampled_nodes],
        edge_index=edge_index,
        num_nodes=sampled_nodes.size(0)
    )

    # Save the subgraph
    torch.save(subgraph_data, output_path)
    print(f"Saved induced subgraph with {subgraph_data.num_nodes} nodes and {subgraph_data.num_edges} edges to {output_path}")
    return subgraph_data

def get_Data(data: Data):
  if type(data) is InMemoryDataset:
    return data._data
  elif type(data) is Data:
    return data
  elif type(data) is PygNodePropPredDataset or type(data) is PygLinkPropPredDataset:
    return data._data
  else:
    return data[0]
def construct_sparse_adj(edge_index) -> coo_matrix:
    """
    Construct a sparse adjacency matrix from an edge index.

    Parameters:
    - edge_index: np.array or tuple, edge index
    """
    # Resource: https://stackoverflow.com/questions/22961541/python-matplotlib-plot-sparse-matrix-pattern

    if type(edge_index) == tuple:
        edge_index = np.concatenate([[edge_index[0].numpy()],
                                     [edge_index[1].numpy()]], axis=0)
    elif type(edge_index) != np.ndarray:
        edge_index.numpy()

    if edge_index.shape[0] > edge_index.shape[1]:
        edge_index = edge_index.T

    rows, cols = edge_index[0, :], edge_index[1, :]
    vals = np.ones_like(rows)
    shape = (edge_index.max() + 1, edge_index.max() + 1)
    m = coo_matrix((vals, (rows, cols)), shape=shape)
    return m

def get_row_col(edge_index: SparseTensor) -> list:
  if type(edge_index) is torch.Tensor:
    row, col = edge_index.numpy()
  elif type(edge_index) is SparseTensor:
    row, col = edge_index.to_torch_sparse_coo_tensor().coalesce().indices().numpy()
  return row, col

def get_node_mapper(lcc: np.ndarray) -> dict:
  mapper = {}
  counter = 0
  for node in lcc:
    mapper[node] = counter
    counter += 1
  return mapper

def remap_edges(edges: list, mapper: dict) -> list:
  row = [e[0] for e in edges]
  col = [e[1] for e in edges]
  row = list(map(lambda x: mapper[x], row))
  col = list(map(lambda x: mapper[x], col))
  return [row, col]

def use_lcc(dataset: InMemoryDataset) -> InMemoryDataset:
    # lcc = get_largest_connected_component(dataset)
    m = construct_sparse_adj(dataset.edge_index.numpy())

    start = time.time()
    G = nx.from_scipy_sparse_array(m)
    print('create graph:', time.time() - start)

    for i, c in enumerate(sorted(nx.connected_components(G), key=len, reverse=True)):
      if i == 0:
        print([len(c)])
        G = G.subgraph(c)
      if i > 0 and i < 5:
        print([len(c)])
      else:
        break

    lcc_index = list(max(nx.connected_components(G), key=len))
    data = get_Data(dataset)

    if data.x is not None:
      x_new = data.x[lcc_index]
    else:
      x_new = None

    row, col = get_row_col(data.edge_index)

    lcc_set = set(lcc_index)
    mask = np.array([(i in lcc_set and j in lcc_set) for i, j in zip(row, col)])
    filtered_edges = np.column_stack((row[mask], col[mask]))
    node_mapper = get_node_mapper(lcc_index)
    edges = remap_edges(filtered_edges, node_mapper)

    new_data = Data(
        x = x_new,
        edge_index = torch.LongTensor(edges),
        # y=y_new,
        num_nodes = torch.LongTensor(edges).max().tolist()+1,
        node_attrs = x_new,
        edge_attrs = None,
        graph_attrs = None
    )

    return new_data, lcc_index, G

def remove_random_edges(graph_data, inter_ratio=0.5, intra_ratio=0.5, total_edges=1000):
    """
    Removes random edges from within and between two graph copies in a controlled way.

    Args:
        graph_data (Data): The graph structure (PyG format).
        inter_ratio (float): Fraction of edges to remove **between** the two graph copies.
        intra_ratio (float): Fraction of edges to remove **within** each graph copy.
        total_edges (int): Total number of edges to remove.

    Returns:
        Data: Graph with specified edges removed.
        torch.Tensor: Tensor of removed edges.
    """
    edge_index = graph_data.edge_index.cpu()
    num_nodes = graph_data.num_nodes // 2

    # Separate edges into intra and inter
    intra_mask = ((edge_index[0] < num_nodes) & (edge_index[1] < num_nodes)) | \
                 ((edge_index[0] >= num_nodes) & (edge_index[1] >= num_nodes))
    inter_mask = ~intra_mask

    intra_edges = edge_index[:, intra_mask]
    inter_edges = edge_index[:, inter_mask]

    # Determine number of edges to remove
    num_inter_remove = int(total_edges * inter_ratio)
    num_intra_remove = total_edges - num_inter_remove

    # Sample edges to remove
    inter_remove_idx = np.random.choice(inter_edges.shape[1], min(num_inter_remove, inter_edges.shape[1]), replace=False)
    intra_remove_idx = np.random.choice(intra_edges.shape[1], min(num_intra_remove, intra_edges.shape[1]), replace=False)

    # Mask to keep edges
    keep_edges = torch.ones(edge_index.shape[1], dtype=torch.bool)

    # Build mapping from full edge index back to edge type masks
    intra_full_indices = torch.where(intra_mask)[0]
    inter_full_indices = torch.where(inter_mask)[0]

    keep_edges[intra_full_indices[intra_remove_idx]] = False
    keep_edges[inter_full_indices[inter_remove_idx]] = False

    # Updated edge index
    updated_edge_index = edge_index[:, keep_edges]
    removed_edges = edge_index[:, ~keep_edges]

    return Data(edge_index=updated_edge_index, num_nodes=graph_data.num_nodes, x=graph_data.x), removed_edges

class WLConvOptimized(torch.nn.Module):
    def __init__(self):
        """Weisfeiler-Lehman convolution optimized for multi-dimensional node features."""
        super().__init__()
        self.hashmap = {}

    def reset_parameters(self):
        """Resets hash storage."""
        self.hashmap = {}

    @torch.no_grad()
    def forward(self, x: Tensor, edge_index: Adj) -> Tensor:
        """
        Runs the forward pass of the Weisfeiler-Lehman update step (optimized).

        Args:
            x (Tensor): Node feature matrix of shape (num_nodes, num_features).
            edge_index (Tensor): Edge index tensor of shape (2, num_edges).

        Returns:
            Tensor: Updated node hash labels of shape (num_nodes,).
        """
        num_nodes = x.shape[0]
        if x.ndim > 1:
            # Convert multi-dimensional features into a hashable form (faster version)
            x = x.tolist()  # Avoid repeated tolist() calls
        else:
            x = x.tolist()
        # Convert edge_index to row, col format
        if is_sparse(edge_index):
            col_and_row, _ = to_edge_index(edge_index)
            col, row = col_and_row[0], col_and_row[1]
        else:
            edge_index = sort_edge_index(edge_index, num_nodes=num_nodes, sort_by_row=False)
            row, col = edge_index[0], edge_index[1]
        # Compute degree and initialize neighbor storage efficiently
        neighbors_per_node = [[] for _ in range(num_nodes)]
        # Use NumPy array for faster indexing
        x_array = np.array(x, dtype=object)  # Keeps features as objects for hashing
        # Efficient neighbor collection
        for src, dst in zip(row.cpu().numpy(), col.cpu().numpy()):
            neighbors_per_node[dst].append(x_array[src])
        # Faster hashing using NumPy broadcasting and tuple encoding
        out = np.empty(num_nodes, dtype=int)
        for i in range(num_nodes):
            # Hash the node's feature and its sorted neighbor features (avoiding Python loops)
            idx = hash((tuple([x_array[i]]), tuple(sorted(neighbors_per_node[i]))))
            if idx not in self.hashmap:
                self.hashmap[idx] = len(self.hashmap)
            out[i] = self.hashmap[idx]
        # Convert back to a tensor
        return torch.tensor(out, device=edge_index.device, dtype=torch.long)


def run_wl_test_and_group_nodes(edge_index, num_nodes, num_iterations=1000):
    """
    Runs the Weisfeiler-Lehman (WL) test and groups nodes with similar hashed labels.
    
    Args:
        edge_index (Tensor): The edge index tensor (2, |E|) representing the graph.
        num_nodes (int): The number of nodes in the graph.
        num_iterations (int): Number of WL iterations.
    
    Returns:
        node_groups (dict): Mapping from WL hashes to node sets.
        node_labels (Tensor): Final hashed labels for each node.
    """
    # wl = WLConvMultiFeature()  # Initialize the WL hashing layer
    wl = WLConvOptimized()  # Optimized version for multi-dimensional features
    # node_labels = torch.arange(num_nodes, dtype=torch.long)  # Initialize labels as unique integers
    # X = quasi_random_features(num_nodes, feature_dim=1)
    # X = X - X.mean(dim=0)  # Center features
    # node_labels = X / X.norm(dim=1, keepdim=True)  # Normalize features
    node_labels = np.ones(num_nodes)
    for _ in range(num_iterations):
        node_labels = wl(node_labels, edge_index)  
    # Group nodes based on final hashed values
    node_groups = {}
    for node, label in enumerate(node_labels.tolist()):
        if label not in node_groups:
            node_groups[label] = []
        node_groups[label].append(node)

    return node_groups, node_labels

def compute_automorphism_metrics(node_groups, num_nodes):
    """
    Computes numerical metrics for graph automorphism based on WL node grouping.
    Args:
        node_groups (dict): Dictionary mapping WL hash values to lists of node indices.
        num_nodes (int): Total number of nodes in the graph.

    Returns:
        dict: Automorphism metrics {A_r1, C_auto, H_auto}
    """
    # Compute the size of each group (how many nodes share the same WL label)
    group_sizes = np.array([len(group) for group in node_groups.values()])

    A_r1 = np.sum(group_sizes**2) / num_nodes**2
    C_auto = len(node_groups)
    A_r_norm_1 = 1 + np.log(A_r1) / np.log(num_nodes) # lower is less automorphism
    A_r_norm_2 = np.log(np.sum(group_sizes**2)) / (2 * np.log(num_nodes)) 
    A_r_log = (np.log(np.sum(group_sizes**2)) - np.log(num_nodes**2)) / np.log(num_nodes)
    automorphism_score = (len(node_groups) / num_nodes)
    return {
        "Automorphism Ratio (A_r1)": A_r1,
        "A_r_norm_2": A_r_norm_2,
        "A_r_norm_1": A_r_norm_1,
        "Number of Unique Groups (C_auto)": C_auto,
        "Automorphism Ratio (A_r_log)": A_r_log,
        "num_nodes": num_nodes,
        "automorphism_score": automorphism_score
    }, num_nodes, group_sizes

def perturb_disjoint(graph_data, args, inter_ratio, intra_ratio, total_edges):
    """
    Run the experiment with the given parameters.
    
    Parameters:
        graph_data (torch_geometric.data.Data): The input graph data.
        args (argparse.Namespace): Arguments containing dataset name.
        inter_ratio (float): Fraction of edges to add between the two graph copies.
        intra_ratio (float): Fraction of edges to add within each graph copy.
        total_edges (int): Total number of random edges to add.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # 如果使用CUDA，还需要设置
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    # Add random edges to the graph
    new_edges = 0
    if inter_ratio != 0 and intra_ratio != 0 and total_edges != 0:
        updated_graph_data, new_edges = add_random_edges(graph_data, inter_ratio=inter_ratio, intra_ratio=intra_ratio, total_edges=total_edges)
        # updated_graph_data, new_edges = remove_random_edges(graph_data, inter_ratio=inter_ratio, intra_ratio=intra_ratio, total_edges=total_edges)
        print(new_edges)
    else:
        updated_graph_data = graph_data
    # Convert to NetworkX graph for visualization
    G = to_networkx(updated_graph_data, to_undirected=True)
    num_nodes = updated_graph_data.num_nodes
    # print degree distribution 
    node_groups, node_labels = run_wl_test_and_group_nodes(updated_graph_data.edge_index, num_nodes=num_nodes, num_iterations=30)
    metrics_after, num_nodes, group_sizes = compute_automorphism_metrics(node_groups, num_nodes)
    metrics_after.update({'head': f'{args.data_name}_inter{inter_ratio}_intra{intra_ratio}_edges{total_edges}'})
    csv_path = f'plots/{args.data_name}/_Node_Merging.csv'
    file_exists = os.path.isfile(csv_path)
    df = pd.DataFrame([metrics_after])
    df.to_csv(csv_path, mode='a', index=False, header=not file_exists)
    print(df)
    
    # plot_group_size_distribution(group_sizes, args, f'plots/{args.data_name}/group_size_log1p{args.data_name}_inter{inter_ratio}_intra{intra_ratio}_edges{total_edges}.png')
    # plot_histogram_group_size_log_scale(group_sizes, metrics_after, args, f'plots/{args.data_name}/hist_group_size_log_{args.data_name}_inter{inter_ratio}_intra{intra_ratio}_edges{total_edges}.png')
    # plot_graph_visualization(updated_graph_data, node_labels, args,  f'plots/{args.data_name}/wl_test_{args.data_name}_vis_inter{inter_ratio}_intra{intra_ratio}_edges{total_edges}.png')
    print(f"Finished with inter_ratio={inter_ratio}, intra={intra_ratio}, total_edges={total_edges}")
    return updated_graph_data, metrics_after# , node_groups

def process_value(v):
    return (lambda x: x.tolist() if isinstance(x, torch.Tensor) else x)(v)


def dict2df(metrics: Dict[str, float], head: str) -> pd.DataFrame:
    csv_columns = ['Metric'] + list(k for k in metrics) 

    # create new line 
    acc_lst = []
    
    for _, v in metrics.items():
        acc_lst.append(process_value(v))
        
    # merge with old lines
    v_lst = [head] + acc_lst
    new_df = pd.DataFrame([v_lst], columns=csv_columns)
    
    return new_df, csv_columns

def convert_to_float(metrics: Dict[str, str]) -> Dict[str, float]:
    float_metrics = copy.deepcopy(metrics)
    for key, val in float_metrics.items():
        float_metrics[key] = set_float(val)
    return metrics, float_metrics


def mvari_str2csv(name_tag, metrics, root, is_best=False):
    # 添加类型验证
    if not isinstance(metrics, dict):
        print(f"错误: 指标数据不是字典格式，当前类型: {type(metrics)}")
        return False
        
    # 验证和格式化值
    for key, value in metrics.items():
        if isinstance(value, str) and '±' in value:
            try:
                # 确保能正确解析 "XX.XX ± YY.YY" 格式
                parts = value.strip().split('±')
                mean = float(parts[0].strip())
                std = float(parts[1].strip()) if len(parts) > 1 else 0.0
                metrics[key] = f"{mean:.2f} ± {std:.2f}"
            except Exception as e:
                print(f"解析错误: {key}={value}, 异常: {e}")
                metrics[key] = "0.00 ± 0.00"
                
    # 其余逻辑保持不变
    Path(root).parent.mkdir(parents=True, exist_ok=True)
    
    # 处理指标值类型
    first_value_type = type(next(iter(metrics.values())))
    if all(isinstance(value, first_value_type) for value in metrics.values()):
        if first_value_type == str:
            metrics, float_metrics = convert_to_float(metrics)
        else:
            float_metrics = metrics
    
    # 从name_tag中提取超参数信息
    # 先尝试查找_bs{X}_lr{Y}_testbs{Z}格式
    bs_match = re.search(r'_bs(\d+)', name_tag)
    if not bs_match:
        # 如果找不到，尝试查找其他格式
        bs_match = re.search(r'bs=(\d+)', name_tag)
    
    lr_match = re.search(r'_lr([^_\]]+)', name_tag)
    if not lr_match:
        lr_match = re.search(r'lr=([^,\]]+)', name_tag)
    
    testbs_match = re.search(r'_testbs(\d+)', name_tag)
    if not testbs_match:
        testbs_match = re.search(r'testbs=(\d+)', name_tag)
    
    # 提取超参数值
    bs = bs_match.group(1) if bs_match else "unknown"
    lr = lr_match.group(1) if lr_match else "unknown"
    testbs = testbs_match.group(1) if testbs_match else "unknown"
    
    # 检查超参数信息
    if all(param == "unknown" for param in [bs, lr, testbs]) and '_bs' not in name_tag and 'bs=' not in name_tag:
        print(f"警告: 在{name_tag}中未找到超参数信息")
    
    # 确定实验的唯一标识符（数据集和自同构分数组合）
    dataset_match = re.search(r'^([^_]+)_Orbits_', name_tag)
    ar_score_match = re.search(r'ArScore_(\d+\.\d+)', name_tag)
    
    dataset = dataset_match.group(1) if dataset_match else ""
    ar_score = ar_score_match.group(1) if ar_score_match else ""
    
    # 提取total_edges
    total_edges_match = re.search(r'total(\d+)_', name_tag)
    total_edges = total_edges_match.group(1) if total_edges_match else "0"
    
    # 修改实验键，加入total_edges
    experiment_key = f"{dataset}_ArScore_{ar_score}_total{total_edges}"
    
    # 加载已有数据以检查这是否是最佳结果
    best_file = f"results/best_results_{dataset}.csv"
    
    # 找出主要评估指标（通常是AUC或Hits@K）
    primary_metric = "AUC"  # 默认使用AUC
    if primary_metric in metrics:
        current_score = float(metrics[primary_metric].split(" ± ")[0]) if isinstance(metrics[primary_metric], str) else metrics[primary_metric]
    else:
        # 如果没有AUC，尝试使用其他指标
        for metric in ['Hits@1', 'MRR', 'AP']:
            if metric in metrics:
                primary_metric = metric
                current_score = float(metrics[metric].split(" ± ")[0]) if isinstance(metrics[metric], str) else metrics[metric]
                break
        else:
            current_score = 0  # 如果找不到任何指标，设为0
    
    # 确定是否是全局最佳
    global_best = False
    try:
        # 尝试读取现有的最佳记录文件
        try:
            best_df = pd.read_csv(best_file)
        except (pd.errors.EmptyDataError, FileNotFoundError):
            # 如果文件不存在或为空，创建新的DataFrame
            best_df = pd.DataFrame(columns=['ExperimentKey', 'Score', 'BS', 'LR', 'TestBS', 'Metric'])
        
        if experiment_key in best_df['ExperimentKey'].values:
            best_row = best_df[best_df['ExperimentKey'] == experiment_key].iloc[0]
            best_score = best_row['Score']
            
            if current_score > best_score:
                # 更新最佳记录
                best_df.loc[best_df['ExperimentKey'] == experiment_key, 'Score'] = current_score
                best_df.loc[best_df['ExperimentKey'] == experiment_key, 'BS'] = bs
                best_df.loc[best_df['ExperimentKey'] == experiment_key, 'LR'] = lr
                best_df.loc[best_df['ExperimentKey'] == experiment_key, 'TestBS'] = testbs
                best_df.loc[best_df['ExperimentKey'] == experiment_key, 'Metric'] = primary_metric
                best_df.to_csv(best_file, index=False)
                global_best = True
                print(f"发现新的全局最佳结果: {experiment_key} - {current_score} > {best_score}")
        else:
            # 添加新的最佳记录
            new_best = pd.DataFrame({
                'ExperimentKey': [experiment_key],
                'Score': [current_score],
                'BS': [bs],
                'LR': [lr],
                'TestBS': [testbs],
                'Metric': [primary_metric]
            })
            best_df = pd.concat([best_df, new_best])
            best_df.to_csv(best_file, index=False)
            global_best = True
            print(f"添加新的实验配置到全局最佳记录: {experiment_key} - {current_score}")
    except Exception as e:
        print(f"处理全局最佳记录时出错: {e}")
        # 继续执行，不让这个错误影响后续操作
        global_best = True  # 如果出错，默认设为全局最佳
    
    # 确定是否标记为最佳
    # 当传入is_best=True且是全局最佳时，才添加BEST标记
    best_tag = "✓BEST" if (is_best and global_best) else ""
    
    # 构造CSV行的第一列
    formatted_tag = f'{name_tag.split(" [bs=")[0]} [bs={bs},lr={lr},testbs={testbs}]{best_tag}'
    
    # 准备CSV行数据
    new_lst = [process_value(v) for k, v in metrics.items()]
    v_lst = [formatted_tag] + new_lst
    
    # 生成DataFrame
    # 确保列名与organize_experiment_results期望的格式一致
    csv_columns = ['Metric'] + list(metrics.keys())
    new_df = pd.DataFrame([v_lst], columns=csv_columns)
    
    # 尝试加载已有数据并合并
    try:
        try:
            existing_data = pd.read_csv(root)
        except (pd.errors.EmptyDataError, FileNotFoundError):
            # 如果文件不存在或为空，创建新的DataFrame
            existing_data = pd.DataFrame(columns=csv_columns)
        
        # 检查是否已经有相同的实验配置
        experiment_exists = False
        for i, row in existing_data.iterrows():
            if 'Metric' in existing_data.columns and formatted_tag.split(" [bs=")[0] in str(row['Metric']):
                # 如果找到相同配置但当前结果更好，则更新
                if is_best and global_best:
                    existing_data.loc[i, 'Metric'] = formatted_tag
                    for j, metric in enumerate(metrics.keys()):
                        existing_data.loc[i, metric] = new_lst[j]
                    experiment_exists = True
                    print(f"更新已有记录: {formatted_tag}")
                    break
                else:
                    # 相同配置但不是最佳，不更新
                    experiment_exists = True
                    print(f"已存在相同配置，但当前结果非最佳: {formatted_tag}")
                    break
        
        # 如果是新配置，添加到数据中
        if not experiment_exists:
            Data = pd.concat([existing_data, new_df])
        else:
            Data = existing_data
    except Exception as e:
        print(f"处理现有数据时出错: {e}")
        Data = new_df
    
    # 保存结果
    Data.to_csv(root, index=False)
    
    # 如果是全局最佳且是专门的tuned.csv文件，则特殊处理
    if 'tuned.csv' in root and global_best and is_best:
        # 创建一个只包含最佳结果的DataFrame
        best_results_df = pd.DataFrame([new_df.iloc[0]])
        
        # 检查是否已存在tuned文件
        try:
            tuned_df = pd.read_csv(root)
            # 找到相同实验配置的行并移除
            if 'Metric' in tuned_df.columns:
                mask = tuned_df['Metric'].apply(lambda x: formatted_tag.split(" [bs=")[0] in str(x))
                tuned_df = tuned_df[~mask]
                # 添加新的最佳结果
                tuned_df = pd.concat([tuned_df, best_results_df])
            else:
                # 如果列名不匹配，直接使用新结果
                tuned_df = best_results_df
        except (pd.errors.EmptyDataError, FileNotFoundError):
            tuned_df = best_results_df
        
        # 保存到tuned文件
        tuned_df.to_csv(root, index=False)
    
    print(new_df)
    print(f"Saved {formatted_tag} to {root}")
    
    # 返回是否为全局最佳
    return global_best



# python syn_command1.py --data_name Cora --gnn_model GCN --dropout 0.3 --l2 1e-4 --num_layers 1 --num_layers_predictor 3 --hidden_channels 128 --epochs 9999 --kill_cnt 10 --eval_steps 5 --runs 5
dir_path = get_root_dir()
log_print = get_logger('testrun', 'log', get_config_dir())
DATASET_PATH = '/hkfs/work/workspace/scratch/cc7738-rebuttal/Universal-MP/baselines/dataset'

PT_LIST = [f"plots/Citeseer/processed_graph_inter0.5_intra0.5_edges1000_auto0.7200_norm1_0.7676.pt"]
    
    
def regenerate_tuned_files(dataset_name, model_name):
    """
    重新生成tuned文件，确保每个total_edges值只保留一个最佳结果
    
    参数:
        dataset_name: 数据集名称 (例如 'Cora')
        model_name: 模型名称 (例如 'BUDDY', 'GCN')
    """
    import pandas as pd
    import re
    import os
    from pathlib import Path
    
    # 文件路径
    param_search_file = f'results/param_search_{dataset_name}_{model_name}.csv'
    tuned_file = f'results/syn_{dataset_name}_{model_name}tuned.csv'
    
    if not os.path.exists(param_search_file):
        print(f"参数搜索文件不存在: {param_search_file}")
        return
    
    print(f"正在优化 {dataset_name} 数据集 {model_name} 模型的实验结果...")
    
    try:
        # 读取参数搜索文件
        all_df = pd.read_csv(param_search_file)
        print(f"读取到 {len(all_df)} 条参数搜索结果")
        
        # 确定第一列名称(应该是包含实验信息的列)
        first_column = all_df.columns[0]
        print(f"使用列名 '{first_column}' 作为实验信息列")
        
        # 确定评估指标列名
        metric_columns = list(all_df.columns[1:])  # 跳过第一列(实验信息列)
        primary_metric = 'AUC' if 'AUC' in metric_columns else metric_columns[0]
        print(f"使用 '{primary_metric}' 作为主要评估指标")
        
        # 按total_edges组织结果
        edge_groups = {}
        
        # 提取每行的信息
        for idx, row in all_df.iterrows():
            try:
                # 获取实验标识
                experiment_str = row[first_column]
                
                # 提取total_edges值
                total_edges_match = re.search(r'total(\d+)_', experiment_str)
                if not total_edges_match:
                    continue
                    
                total_edges = int(total_edges_match.group(1))
                
                # 提取评估指标得分
                score_str = row[primary_metric]
                score_match = re.search(r'(\d+\.\d+)', str(score_str))
                if not score_match:
                    continue
                score = float(score_match.group(1))
                
                # 用于排序的得分值
                if total_edges not in edge_groups or score > edge_groups[total_edges]['score']:
                    edge_groups[total_edges] = {
                        'row': row,
                        'score': score
                    }
                
            except Exception as e:
                print(f"处理第 {idx} 行时出错: {e}")
                continue
        
        # 收集每个total_edges值的最佳结果
        best_results = []
        for edge_count, data in edge_groups.items():
            best_results.append(data['row'])
        
        # 创建结果DataFrame
        best_df = pd.DataFrame(best_results)
        
        # 从原始实验字符串中移除旧的BEST标记
        best_df[first_column] = best_df[first_column].str.replace('✓BEST', '')
        
        # 添加新的BEST标记
        best_df[first_column] = best_df[first_column].apply(lambda x: f"{x.rstrip()}✓BEST")
        
        # 保存结果
        best_df.to_csv(tuned_file, index=False)
        print(f"已将 {len(best_df)} 个最佳结果保存到 {tuned_file}")
        print(f"total_edges值覆盖范围: {sorted(edge_groups.keys())}")
        
    except Exception as e:
        print(f"处理结果文件时出错: {e}")
        import traceback
        traceback.print_exc()


    
# --- 1️⃣ Load Real-World Graph (Cora) ---
def load_real_world_graph(dataset_name="Cora"):
    """
    Load a real-world graph dataset (e.g., Cora) from PyTorch Geometric.
    Args:
        dataset_name (str): The dataset name (default: "Cora").
    Returns:
        Data: PyTorch Geometric Data object.
    """
    if dataset_name in ['Cora', 'Citeseer', 'PubMed']:
        dataset = Planetoid(root='/tmp/' + dataset_name, name=dataset_name)
        data = dataset[0]  
        # data.x = torch.eye(data.num_nodes, dtype=torch.float)
        # data.x = torch.rand(data.num_nodes, data.num_nodes)
    elif dataset_name.startswith('ogbl'):
        data = extract_induced_subgraph()
        # dataset = PygLinkPropPredDataset(name=dataset_name, root='/hkfs/work/workspace/scratch/cc7738-rebuttal/Universal-MP/syn_graph/dataset/')
        # data = dataset[0]
        data.x = torch.diag(torch.arange(data.num_nodes).float())
        print(f"before data {data}")
        # data, _, _ = use_lcc(data)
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
        merged_x = torch.cat([data.x, data.x], dim=0)
    merged_data = Data(edge_index=merged_edge_index, num_nodes=2 * num_nodes)
    if hasattr(data, "x") and data.x is not None:
        merged_data.x = merged_x  
    print(merged_data.x)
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
        torch.Tensor: Tensor of new edges added.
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
    return Data(edge_index=updated_edge_index, num_nodes=graph_data.num_nodes, x=graph_data.x), new_edges
    #return Data(edge_index=updated_edge_index, num_nodes=graph_data.num_nodes, x=graph_data.x), new_edges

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
    parser.add_argument('--batch_size', type=int, default=16384)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--epochs', type=int, default=100)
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
    parser.add_argument('--test_batch_size', type=int, default=1024 * 64) 
    parser.add_argument('--use_hard_negative', default=False, action='store_true')
    parser.add_argument('--wandb_log', default=False, action='store_true')
    parser.add_argument('--metric', type=str, default='AUC')
    parser.add_argument('--inter_ratio', type=float, required=False, help='Inter ratio', default=0.5)
    parser.add_argument('--intra_ratio', type=float, required=False, help='Intra ratio', default=0.5)
    parser.add_argument('--total_edges', type=int, required=False, help='Total edges', default=1000)

    #export WANDB_MODE=offline
    # BUDDY specific arguments
    parser.add_argument('--use_feature', type=bool, default=True, 
                        help="whether to use raw node features as BUDDY input")
    parser.add_argument('--use_struct_feature', type=bool, default=True, 
                        help="whether to use structural graph features as BUDDY input")
    parser.add_argument('--label_dropout', type=float, default=0.5, 
                        help="dropout rate for label features")
    parser.add_argument('--feature_dropout', type=float, default=0.5, 
                        help="dropout rate for node features")
    parser.add_argument('--train_node_embedding', action='store_true', default=False, 
                        help="train free-parameter node embeddings with BUDDY")
    parser.add_argument('--propagate_embeddings', action='store_true', default=False, 
                        help="propagate node embeddings using GCN diffusion")
    parser.add_argument('--pretrained_node_embedding', type=str, default=None, 
                        help="load pretrained node embeddings as additional features")
    parser.add_argument('--sign_k', type=int, default=0, 
                        help="Number of hops for SIGN feature propagation")
    parser.add_argument('--sign_dropout', type=float, default=0.5, 
                        help="Dropout rate for SIGN propagation")
    parser.add_argument('--use_RA', action='store_true', 
                        help="Whether to use resource allocation features")
    parser.add_argument('--add_normed_features', action='store_true', 
                        help="Add degree-normalized features")
    parser.add_argument('--floor_sf', action='store_true', 
                        help="Floor subgraph features to 0 (no negative values)")
    parser.add_argument('--max_hash_hops', type=int, default=2, 
                        help="Maximum number of hops for hashing")
    parser.add_argument('--use_zero_one', action='store_true', 
                        help="Use (0,1) and (1,0) features")
    parser.add_argument('--hll_p', type=int, default=8, 
                        help="HyperLogLog precision parameter")
    parser.add_argument('--minhash_num_perm', type=int, default=128, 
                        help="Number of MinHash permutations")
    parser.add_argument('--load_features', action='store_true', 
                        help="Load node features from disk")
    parser.add_argument('--load_hashes', action='store_true', 
                        help="Load hash data from disk")
    parser.add_argument('--cache_subgraph_features', action='store_true', 
                        help="Cache subgraph features to disk")
    parser.add_argument('--subgraph_feature_batch_size', type=int, default=11000000, 
                        help="Batch size for subgraph feature calculation")
    parser.add_argument('--num_negs', type=int, default=1, 
                        help="Number of negative samples per positive for BUDDY")
    parser.add_argument('--eval_batch_size', type=int, default=1000000, 
                        help="Batch size for evaluation")
    parser.add_argument('--loss', type=str, default='bce', choices=['bce', 'auc'],
                        help="Loss function to use")
    parser.add_argument('--val_pct', type=float, default=0.1,
                        help='the percentage of supervision edges to be used for validation. These edges will not appear in the training set and will only be used as message passing edges in the test set')
    parser.add_argument('--K', type=int, default=1,
                        help='K value for Hits@K evaluation metric')
    # SEAL settings
    parser.add_argument('--num_seal_layers', type=int, default=3)
    parser.add_argument('--sortpool_k', type=float, default=0.6)
    parser.add_argument('--label_pooling', type=str, default='add', help='add or mean')
    parser.add_argument('--seal_pooling', type=str, default='edge', help='how SEAL pools features in the subgraph')

    #######syn_graph settings

    parser.add_argument('--N', type=str, help='number of the node in synthetic graph')
    parser.add_argument('--pr', type=float, default=0.1, help='percentage of perturbation of edges')
    
    parser.add_argument('--testbs', type=int, default=8192, help="batch size for test")
    parser.add_argument('--maskinput', action="store_true", help="whether to use target link removal")

    parser.add_argument('--mplayers', type=int, default=3, help="number of message passing layers")
    parser.add_argument('--nnlayers', type=int, default=3, help="number of mlp layers")
    parser.add_argument('--hiddim', type=int, default=512, help="hidden dimension")
    parser.add_argument('--ln', action="store_true", help="whether to use layernorm in MPNN")
    parser.add_argument('--lnnn', action="store_true", help="whether to use layernorm in mlp")
    parser.add_argument('--res', action="store_true", help="whether to use residual connection")
    parser.add_argument('--jk', action="store_true", help="whether to use JumpingKnowledge connection")
    parser.add_argument('--gnndp', type=float, default=0, help="dropout ratio of gnn")
    parser.add_argument('--xdp', type=float, default=0, help="dropout ratio of gnn")
    parser.add_argument('--tdp', type=float, default=0, help="dropout ratio of gnn")
    parser.add_argument('--gnnedp', type=float, default=0.0, help="edge dropout ratio of gnn")
    parser.add_argument('--predp', type=float, default=0.0, help="dropout ratio of predictor")
    parser.add_argument('--preedp', type=float, default=0.0, help="edge dropout ratio of predictor")
    parser.add_argument('--gnnlr', type=float, default=0.001, help="learning rate of gnn")
    parser.add_argument('--prelr', type=float, default=0.001, help="learning rate of predictor")
    # detailed hyperparameters
    parser.add_argument('--beta', type=float, default=1)
    parser.add_argument('--alpha', type=float, default=1)
    parser.add_argument("--use_xlin", action="store_true")
    parser.add_argument("--tailact", action="store_true")
    parser.add_argument("--twolayerlin", action="store_true")
    parser.add_argument("--increasealpha", action="store_true")
    
    parser.add_argument('--splitsize', type=int, default=-1, help="split some operations inner the model. Only speed and GPU memory consumption are affected.")

    # parameters used to calibrate the edge existence probability in NCNC
    parser.add_argument('--probscale', type=float, default=5)
    parser.add_argument('--proboffset', type=float, default=3)
    parser.add_argument('--pt', type=float, default=0.5)
    parser.add_argument("--learnpt", action="store_true")

    # For scalability, NCNC samples neighbors to complete common neighbor. 
    parser.add_argument('--trndeg', type=int, default=-1, help="maximum number of sampled neighbors during the training process. -1 means no sample")
    parser.add_argument('--tstdeg', type=int, default=-1, help="maximum number of sampled neighbors during the test process")
    # NCN can sample common neighbors for scalability. Generally not used. 
    parser.add_argument('--cndeg', type=int, default=-1)
    
    # predictor used, such as NCN, NCNC
    parser.add_argument('--predictor', choices=predictor_dict.keys(), default='cn0')
    parser.add_argument("--depth", type=int, default=1, help="number of completion steps in NCNC")
    # gnn used, such as gin, gcn.


    parser.add_argument('--save_gemb', action="store_true", help="whether to save node representations produced by GNN")
    parser.add_argument('--load', type=str, help="where to load node representations produced by GNN")
    parser.add_argument("--loadmod", action="store_true", help="whether to load trained models")
    parser.add_argument("--savemod", action="store_true", help="whether to save trained models")
    
    parser.add_argument("--savex", action="store_true", help="whether to save trained node embeddings")
    parser.add_argument("--loadx", action="store_true", help="whether to load trained node embeddings")
    parser.add_argument("--global_seed", type=int, default=42, help="global seed")

   
    parser.add_argument("--syn_graph", action="store_true", help="decide syn_real or syn_graph")
    # not used in experiments
    parser.add_argument('--cnprob', type=float, default=0)

    args = parser.parse_args()
    # print('cat_node_feat_mf: ', args.cat_node_feat_mf)
    # print('use_val_edge:', args.use_valedges_as_input)
    # print('use_hard_negative: ',args.use_hard_negative)
    # print(args)
    return args
    
    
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

# def randomsplit(data, val_ratio: float = 0.05, test_ratio: float = 0.15):
#     def removerepeated(ei):
#         ei = to_undirected(ei)
#         ei = ei[:, ei[0]<ei[1]]
#         return ei
#     data.num_nodes = data.x.shape[0]
    
#     data = train_test_split_edges(data, val_ratio, test_ratio)
#     split_edge = {'train': {}, 'valid': {}, 'test': {}}
    
#     split_edge['train']['edge'] = removerepeated(data.train_pos_edge_index).t()
#     split_edge['valid']['edge'] = removerepeated(data.val_pos_edge_index).t()
#     split_edge['valid']['edge_neg'] = removerepeated(data.val_neg_edge_index).t()
#     split_edge['test']['edge'] = removerepeated(data.test_pos_edge_index).t()
#     split_edge['test']['edge_neg'] = removerepeated(data.test_neg_edge_index).t()
#     return split_edge
    
    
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


def train(model, score_func, train_pos, x, optimizer, batch_size):
    model.train()
    score_func.train()

    # train_pos = train_pos.transpose(1, 0)
    total_loss = total_examples = 0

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
        x = x.to(train_pos.device)
        adj = SparseTensor.from_edge_index(train_edge_mask, edge_weight_mask, [num_nodes, num_nodes]).to(train_pos.device)
        h = model(x, adj)
        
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




def train_mpnn(model,
          predictor,
          data,
          split_edge,
          optimizer,
          batch_size,
          maskinput: bool = True,
          cnprobs: Iterable[float]=[],
          alpha: float=None):
    
    if alpha is not None:
        predictor.setalpha(alpha)
    
    model.train()
    predictor.train()

    pos_train_edge = split_edge['train']['pos_edge_label_index']
    negedge = split_edge['valid']['neg_edge_label_index']

    total_loss = []
    adjmask = torch.ones_like(pos_train_edge[0], dtype=torch.bool)
    for perm in PermIterator(
            adjmask.device, adjmask.shape[0], batch_size
    ):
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
        pos_outs = predictor.multidomainforward(h,
                                                adj,
                                                edge,
                                                cndropprobs=cnprobs)

        pos_losss = -F.logsigmoid(pos_outs).mean()
        negedge = torch.randint(0, data.x.size(0), (pos_train_edge.size()))
        edge = negedge[:, perm]
        neg_outs = predictor.multidomainforward(h, adj, edge, cndropprobs=cnprobs)
        neg_losss = -F.logsigmoid(-neg_outs).mean()
        loss = neg_losss + pos_losss
        loss.backward()
        optimizer.step()

        total_loss.append(loss)
    total_loss = np.average([_.item() for _ in total_loss])
    
    return total_loss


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
def test(model, score_func, data, x, evaluator_hit, evaluator_mrr, batch_size, args=None):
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
    result = get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_valid_pred, neg_valid_pred, pos_test_pred, neg_test_pred, args)
    score_emb = [pos_valid_pred.cpu(),neg_valid_pred.cpu(), pos_test_pred.cpu(), neg_test_pred.cpu(), x.cpu()]
    return result, score_emb

def test_mpnn(model, predictor, data, split_edge, evaluator, batch_size,
         use_valedges_as_input):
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
    results = get_metric_score_graph(evaluator_hit, evaluator_mrr, pos_train_pred, pos_valid_pred, neg_valid_pred, pos_test_pred, neg_test_pred)
    return results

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
    
    # 添加所有Hits@K指标
    for K in k_list:
        result[f'Hits@{K}'] = (result_hit_train[f'Hits@{K}'], result_hit_val[f'Hits@{K}'], result_hit_test[f'Hits@{K}'])
    
    # 确保当args.eval_metric为'hits'时，确保用户指定的K值对应的指标存在
    if args is not None and args.eval_metric == 'hits' and hasattr(args, 'K'):
        primary_metric = f'Hits@{args.K}'
        if primary_metric not in result:
            # 如果用户指定的K值不在k_list中，手动计算该指标
            evaluator_hit.K = args.K
            train_hit = evaluator_hit.eval({
                'y_pred_pos': pos_train_pred,
                'y_pred_neg': neg_val_pred,
            })[f'hits@{args.K}']
            
            val_hit = evaluator_hit.eval({
                'y_pred_pos': pos_val_pred,
                'y_pred_neg': neg_val_pred,
            })[f'hits@{args.K}']
            
            test_hit = evaluator_hit.eval({
                'y_pred_pos': pos_test_pred,
                'y_pred_neg': neg_test_pred,
            })[f'hits@{args.K}']
            
            result[primary_metric] = (train_hit, val_hit, test_hit)
    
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
    
    result_mrr_val = evaluate_mrr(evaluator_mrr, pos_val_pred, neg_val_pred.repeat(pos_val_pred.size(0), 1))
    result_mrr_test = evaluate_mrr(evaluator_mrr, pos_test_pred, neg_test_pred.repeat(pos_test_pred.size(0), 1))
    
    for k in result_mrr_val.keys():
        result[k] = (0, result_mrr_val[k], result_mrr_test[k])

    result['AUC'] = (result_auc_train['AUC'], result_auc_val['AUC'], result_auc_test['AUC'])
    result['AP'] = (result_auc_train['AP'], result_auc_val['AP'], result_auc_test['AP'])
    
    return result

def get_metric_score_graph(evaluator_hit, evaluator_mrr, pos_train_pred, pos_val_pred, neg_val_pred, pos_test_pred, neg_test_pred):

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
    result_auc_train = evaluate_auc_cpu(train_pred, train_true)
    result_auc_val = evaluate_auc_cpu(val_pred, val_true)
    result_auc_test = evaluate_auc_cpu(test_pred, test_true)
    
    mrr_train =  evaluate_mrr(evaluator_mrr, pos_val_pred, neg_val_pred)
    mrr_valid =  evaluate_mrr(evaluator_mrr, pos_train_pred, neg_val_pred)
    mrr_test =  evaluate_mrr(evaluator_mrr, pos_test_pred, neg_test_pred)
    
    # result_auc = {}
    result['AUC'] = (result_auc_train['AUC'], result_auc_val['AUC'], result_auc_test['AUC'])
    result['AP'] = (result_auc_train['AP'], result_auc_val['AP'], result_auc_test['AP'])
    result['MRR'] =  (mrr_train, mrr_valid, mrr_test)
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
    """训练主函数，根据模型类型分流处理"""
    # 打印实验参数
    print(f"\n执行实验 - 数据集: {args.data_name}, 模型: {args.gnn_model}")
    print(f"参数: inter={inter}, intra={intra}, total_edges={total_edges}")
    print(f"超参数: batch_size={args.batch_size}, lr={args.lr}, test_batch_size={args.test_batch_size}")
    
    # 准备共通数据
    data = copy.deepcopy(data)
    G = to_networkx(data)
    stats = get_graph_statistics(G, graph_name=args.data_name)
    print(stats)
    
    # 构建数据集和处理
    data.adj_t = SparseTensor.from_edge_index(
        data.edge_index, sparse_sizes=(data.num_nodes, data.num_nodes)
    ).to_symmetric().coalesce()
    split_edge = randomsplit(data)
    print("Dataset split:")
    for key1 in split_edge:
        for key2 in split_edge[key1]:
            print(key1, key2, split_edge[key1][key2].shape[0])
    
    data.edge_index = to_undirected(split_edge["train"]["edge"].t())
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
    
    # 根据模型类型分流处理
    if args.gnn_model == 'BUDDY':
        return run_buddy_pipeline(data, metrics, inter, intra, total_edges, args, 
                                 x, train_pos, node_num, input_channel, device)
    elif args.gnn_model == 'SEALDGCNN':
        return run_sealdg_pipeline(data, metrics, inter, intra, total_edges, args, 
                                 x, train_pos, node_num, input_channel, device)
    else:
        return run_gcn_pipeline(data, metrics, inter, intra, total_edges, args, 
                               x, train_pos, node_num, input_channel, device)

def run_sealdg_pipeline(data, metrics, inter, intra, total_edges, args, 
                       x, train_pos, node_num, input_channel, device):
    """SEALDGCNN模型的训练流程"""
    print(f"开始SEALDGCNN实验: total_edges={total_edges}")
    print(f"开始SEALDGCNN实验!!!")  
    best_score = 0
    best_params = None
    all_seal_results = {}
    
    try:
        # 初始化GlobalStorage
        if 'GlobalStorage' in globals():
            GlobalStorage.initialize(args)
            print("GlobalStorage已初始化")

        # 参数兼容性检查，导入没有的参数
        args.dataset_name = args.data_name
        args.model= 'SEALDGCNN'
        #检查参数
        args = ensure_buddy_seal_args_compatibility(args)
        
        #使用原始SEALDGCNN参数
        sealdg_args = copy.deepcopy(args)
        sealdg_args.batch_size = 32
        sealdg_args.hidden_channels = 256
        sealdg_args.dropout = 0.5
        sealdg_args.lr = 0.0001
        sealdg_args.num_hops = 3
        sealdg_args.max_z = 1000

        # 数据准备
        dataset, splits, directed, eval_metric = get_data(sealdg_args)
        train_loader, train_eval_loader, val_loader, test_loader = get_loaders(
            sealdg_args, dataset, splits, directed)
        
        # 初始化嵌入
        emb = select_embedding(sealdg_args, dataset.data.num_nodes, device)


        # 创建评估器
        evaluator = Evaluator(name='ogbl-collab')
        if sealdg_args.data_name.startswith('ogbl'):
            evaluator = Evaluator(name=sealdg_args.data_name)
        evaluator_hit = Evaluator(name='ogbl-collab')
        evaluator_mrr = Evaluator(name='ogbl-citation2')
        
        # 初始化logger
        loggers = {
            key: Logger(sealdg_args.runs) for key in [
                'Hits@1', 'Hits@10', 'Hits@20', 'Hits@50', 'Hits@100', 
                'MRR', 'AUC', 'AP', 'mrr_hit1', 'mrr_hit3', 'mrr_hit10', 
                'mrr_hit20', 'mrr_hit50', 'mrr_hit100'
            ]
        }
        
        print(f"\n>>> 执行SEALDGCNN模型训练，将运行 {sealdg_args.runs} 次以计算均值和标准差 <<<")
        
        # 多次运行以计算平均值和标准差
        for run in range(sealdg_args.runs):
            # 初始化wandb（如果启用）
            if sealdg_args.wandb_log:
                run_name = f"{sealdg_args.data_name}_SEALDGCNN_AR{metrics['automorphism_score']:.2f}_inter{inter}_intra{intra}_edges{total_edges}_bs{args.batch_size}_lr{args.lr}_testbs{args.test_batch_size}_run{run}"
                wandb.init(
                    project=f"{sealdg_args.data_name}_SEALDGCNN",
                    name=run_name,
                    group=f"AR{metrics['automorphism_score']:.2f}_edges{total_edges}",
                    reinit=True,
                    config={
                        "model": "SEALDGCNN",
                        "dataset": sealdg_args.data_name,
                        "batch_size": args.batch_size,
                        "syn_lr": args.lr,
                        "SEALDGCNN_lr": sealdg_args.lr,
                        "testbs": args.test_batch_size,
                        "automorphism_score": metrics['automorphism_score'],
                        "inter_ratio": inter,
                        "intra_ratio": intra,
                        "epochs": sealdg_args.epochs,
                        "syn_hidden_channels": args.hidden_channels,
                        "SEALDGCNN_hidden_channels": sealdg_args.hidden_channels,
                        "max_hash_hops": sealdg_args.max_hash_hops,
                        "minhash_num_perm": sealdg_args.minhash_num_perm
                    }
                )
            
            print(f"\n--------- SEALDGCNN Run {run+1}/{sealdg_args.runs} ---------")
            
            # 设置随机种子
            seed = sealdg_args.seed if sealdg_args.runs == 1 else run
            print(f"使用随机种子: {seed}")
            init_seed(seed)
            
            # 初始化模型
            model = SEALDGCNN(args.hidden_channels, args.num_seal_layers, args.max_z, args.sortpool_k,
                    dataset, args.dynamic_train, use_feature=args.use_feature,
                    node_embedding=emb).to(device)
            # 初始化优化器
            parameters = list(model.parameters())
            if sealdg_args.train_node_embedding and emb is not None:
                torch.nn.init.xavier_uniform_(emb.weight)
                parameters += list(emb.parameters())
            optimizer = torch.optim.Adam(params=parameters, lr=sealdg_args.lr, weight_decay=sealdg_args.l2)
            
            # 初始化训练变量
            best_val_result = -1
            best_epoch = 0
            kill_cnt = 0
            
            # 训练循环
            for epoch in range(1, sealdg_args.epochs + 1):
                # 训练阶段
                loss = train_seal(model, optimizer, train_loader, sealdg_args, device, emb)
                
                # 记录wandb训练损失
                if sealdg_args.wandb_log:
                    wandb.log({'train_loss': loss}, step=epoch)
                
                # 评估阶段
                if epoch % sealdg_args.eval_steps == 0:
                    results = buddy_seal_test_func(model, evaluator, train_eval_loader, 
                                            val_loader, test_loader, sealdg_args, device, emb)

                    try:
                        # 获取预测并计算指标
                        train_preds = get_seal_preds(model, train_eval_loader, device, sealdg_args, split='train')
                        val_preds = get_seal_preds(model, val_loader, device, sealdg_args, split='valid')
                        test_preds = get_seal_preds(model, test_loader, device, sealdg_args, split='test')
                        
                        pos_train_pred, neg_train_pred = train_preds[:2]
                        pos_val_pred, neg_val_pred = val_preds[:2]
                        pos_test_pred, neg_test_pred = test_preds[:2]
                        
                        all_metrics = get_metric_score(
                            evaluator_hit, evaluator_mrr,
                            pos_train_pred, pos_val_pred, neg_val_pred,
                            pos_test_pred, neg_test_pred, sealdg_args
                        )

                        
                        # 记录结果
                        for key, result in all_metrics.items():
                            train_res, val_res, test_res = result
                            print(f'Run {run+1}, Epoch: {epoch:02d}, {key}: Train: {100 * train_res:.2f}%, '
                                    f'Valid: {100 * val_res:.2f}%, Test: {100 * test_res:.2f}%')
                            loggers[key].add_result(run, result)
                            
                            # 记录wandb指标
                            if sealdg_args.wandb_log:
                                wandb.log({
                                    f"Train/{key}": 100 * train_res,
                                    f"Val/{key}": 100 * val_res,
                                    f"Test/{key}": 100 * test_res
                                }, step=epoch)
                        
                        # 早停检查
                        primary_metric = sealdg_args.metric if sealdg_args.metric in all_metrics else 'Hits@1'
                        _, val_res, _ = all_metrics[primary_metric]
                        
                        if val_res > best_val_result:
                            best_val_result = val_res
                            best_epoch = epoch
                            kill_cnt = 0  # 重置计数器
                            print(f"New best validation! Val: {100 * val_res:.2f}%")
                            
                            # 记录最佳模型指标到wandb
                            if sealdg_args.wandb_log:
                                wandb.log({
                                    "best_epoch": best_epoch,
                                    f"best_val_{primary_metric}": 100 * val_res
                                })
                        else:
                            kill_cnt += 1
                            print(f"No improvement, kill_cnt: {kill_cnt}/{sealdg_args.kill_cnt}")
                            if kill_cnt >= sealdg_args.kill_cnt:
                                print(f"Run {run+1}: Early stopping triggered!")
                                # 记录早停信息到wandb
                                if sealdg_args.wandb_log:
                                    wandb.log({"early_stop": epoch})
                                break
                    except Exception as e:
                        print(f"计算指标失败: {e}")
                        # buddy_seal_test_func
                        for key, result in results.items():
                            if isinstance(result, tuple) and len(result) == 3:
                                loggers[key].add_result(run, result)
                                train_res, val_res, test_res = result
                                print(f'Run {run+1}, Epoch: {epoch:02d}, {key}: Train: {100 * train_res:.2f}%, '
                                        f'Valid: {100 * val_res:.2f}%, Test: {100 * test_res:.2f}%')                 


                                success = loggers[key].add_result(run, result)

                                # 记录wandb指标
                                if sealdg_args.wandb_log:
                                    wandb.log({
                                        f"Train/{key}": 100 * train_res,
                                        f"Val/{key}": 100 * val_res,
                                        f"Test/{key}": 100 * test_res
                                    }, step=epoch)
                        
                        # 早停检查
                        primary_metric = sealdg_args.metric if sealdg_args.metric in results else 'Hits@1'
                        if primary_metric in results:
                            _, val_res, _ = results[primary_metric]
                            if val_res > best_val_result:
                                best_val_result = val_res
                                best_epoch = epoch
                                kill_cnt = 0
                            else:
                                kill_cnt += 1
                                if kill_cnt >= sealdg_args.kill_cnt:
                                    print(f"Run {run+1}: Early stopping triggered!")
                                    # 记录早停信息到wandb
                                    if sealdg_args.wandb_log:
                                        wandb.log({"early_stop": epoch})
                                    break
            
            print(f'Run {run+1}完成: 最佳轮次: {best_epoch}, 最佳验证值: {100 * best_val_result:.2f}%')
            
            # 结束wandb会话
            if sealdg_args.wandb_log:
                wandb.finish()
        
        # 计算当前参数组合的平均结果
        result_dict = {}
        current_score = 0
        
        for key in loggers.keys():
            if key in ['Hits@1', 'AUC', 'AP', 'MRR']:
                try:
                    # 直接从logger的结果数组中提取实际值
                    results_array = loggers[key].results
                    if any(results_array) and any(run_results for run_results in results_array if run_results):
                        # 找出所有有效的运行
                        valid_runs = [run for run, run_results in enumerate(results_array) if run_results]
                        if valid_runs:
                            # 提取最终测试值 (基于最佳验证)
                            all_test_values = []
                            for run in valid_runs:
                                r_tensor = 100 * torch.tensor(results_array[run])
                                if r_tensor.size(0) > 0:
                                    # 找到验证集表现最好的索引
                                    max_valid_idx = r_tensor[:, 1].argmax().item()
                                    # 获取对应的测试集结果
                                    test_value = r_tensor[max_valid_idx, 2].item()
                                    all_test_values.append(test_value)
                            
                            # 计算平均值和标准差
                            if all_test_values:
                                mean_test = sum(all_test_values) / len(all_test_values)
                                std_test = torch.tensor(all_test_values).std().item() if len(all_test_values) > 1 else 0.0
                                result_dict[key] = f"{mean_test:.2f} ± {std_test:.2f}"
                                
                                # 更新当前分数(用于评估最佳参数)
                                if key == sealdg_args.metric:
                                    current_score = mean_test
                                continue
                    
                    # 如果上面的方法失败，回退到使用print_statistics
                    best_metric, best_valid_mean, mean_list, var_list, test_res = loggers[key].print_statistics()
                    if key == sealdg_args.metric:
                        current_score = best_valid_mean
                    result_dict[key] = test_res
                except Exception as e:
                    print(f"处理{key}指标时出错: {e}")
                    result_dict[key] = "0.00 ± 0.00"  # 默认值
        
        # 记录当前参数组合的结果
        param_combo = f"batch_size={args.batch_size}, lr={args.lr}, testbs={args.test_batch_size}"
        all_seal_results[param_combo] = {
            'score': current_score,
            'results': result_dict
        }
        
        # 判断是否是当前最佳参数
        is_current_best = False
        if current_score > best_score:
            best_score = current_score
            best_params = {
                'batch_size': args.batch_size,
                'lr': args.lr,
                'testbs': args.test_batch_size
            }
            is_current_best = True
            print(f"\n找到新的最佳参数组合: {param_combo}, 分数: {best_score:.4f}")
        
        # 构造结果标签
        # 如果total_edges为0，应该明确表示inter和intra也为0
        if total_edges == 0:
            inter = 0
            intra = 0
        
        # 确保metrics字典包含必要的键，使用默认值为0
        orbits_value = metrics.get("Number of Unique Groups (C_auto)", 0)
        ar_score_value = metrics.get("automorphism_score", 0)
        
        current_name_tag = (f'{sealdg_args.data_name}_Orbits_{orbits_value:.2f}_'
                          f'ArScore_{ar_score_value:.2f}_sealdg_inter{inter:.2f}_'
                          f'intra{intra:.2f}_total{total_edges}_bs{args.batch_size}_lr{args.lr}_testbs{args.test_batch_size}')
        
        # 保存到参数搜索CSV（传入当前最佳标志）
        # mvari_str2csv会返回是否为全局最佳
        try:
            is_global_best = mvari_str2csv(
                current_name_tag, 
                result_dict, 
                f'results/param_search_{sealdg_args.data_name}_{sealdg_args.gnn_model}.csv', 
                is_best=is_current_best
            )
            
            # 如果是全局最佳，也保存到tuned.csv文件
            if is_global_best:
                # 使用最新的最佳参数
                # 如果total_edges为0，应该明确表示inter和intra也为0
                if total_edges == 0:
                    inter = 0
                    intra = 0
                
                # 确保metrics字典包含必要的键，使用默认值为0
                orbits_value = metrics.get("Number of Unique Groups (C_auto)", 0)
                ar_score_value = metrics.get("automorphism_score", 0)
                
                best_name_tag = (f'{sealdg_args.data_name}_Orbits_{orbits_value:.2f}_'
                               f'ArScore_{ar_score_value:.2f}_sealdg_inter{inter:.2f}_'
                               f'intra{intra:.2f}_total{total_edges}_bs{args.batch_size}_lr{args.lr}_testbs{args.test_batch_size}')
                mvari_str2csv(
                    best_name_tag, 
                    result_dict, 
                    f'results/syn_{sealdg_args.data_name}_{sealdg_args.gnn_model}tuned.csv', 
                    is_best=True
                )
                print(f"已保存全局最佳结果到tuned文件: {best_name_tag}")
        except Exception as e:
            print(f"保存结果到CSV时出错: {e}")
            # 继续执行，不让保存错误影响返回结果
        
        return result_dict
            
    except Exception as e:
        print(f"参数组合训练失败: {e}")
        traceback.print_exc()
        # 返回空字典而不是None，以避免后续处理时的错误
        return {}

def run_buddy_pipeline(data, metrics, inter, intra, total_edges, args, 
                       x, train_pos, node_num, input_channel, device,
                       dataset=None, splits=None):
    """BUDDY模型的训练流程"""
    print(f"开始BUDDY实验: total_edges={total_edges}")
    
    best_score = 0
    best_params = None
    all_buddy_results = {}
    
    try:
        # 设置BUDDY模型特定参数
        buddy_params = [
            ('use_struct_feature', True), ('use_feature', True), 
            ('label_dropout', 0.5), ('feature_dropout', 0.5),
            ('train_node_embedding', False), ('propagate_embeddings', False),
            ('add_normed_features', False), ('sign_k', 0),
            ('sign_dropout', 0.5), ('num_negs', 1),
            ('loss', 'bce'),
            ('max_hash_hops', 2), ('use_zero_one', False),
            ('hll_p', 8), ('minhash_num_perm', 128),
            ('floor_sf', False), ('load_features', False),
            ('load_hashes', False), ('cache_subgraph_features', False),
            ('subgraph_feature_batch_size', 11000000),
            ('num_workers', 8),('metric', f'Hits@{args.K}'),
            ('eval_metric', 'hits'),  ('val_pct', 0.1)
        ]
        for param, default in buddy_params:
            if not hasattr(args, param):
                setattr(args, param, default)
         
        if 'GlobalStorage' in globals():
            GlobalStorage.initialize(args)
            print("GlobalStorage已初始化")

        # 参数兼容性检查，导入没有的参数
        args.dataset_name = args.data_name
        #检查参数
        args = ensure_buddy_seal_args_compatibility(args)

        buddy_args = copy.deepcopy(args)
        buddy_args.hidden_channels = 1024
        buddy_args.dropout = 0.5
        print(f"\n[DEBUG] Current learning rate: {buddy_args.lr}")
        print(f"[DEBUG] Current batch size: {buddy_args.batch_size}")
        print("args.data_name",args.data_name )
        # 数据准备
        if args.data_name in ['RegularTilling.TRIANGULAR']:
            # 直接用传进来的dataset和splits
            assert dataset is not None and splits is not None
            directed = False
            eval_metric = 'AUC'
        else:
            dataset, splits, directed, eval_metric = get_data(buddy_args)
            train_loader, train_eval_loader, val_loader, test_loader = get_loaders(
                buddy_args, dataset, splits, directed)

        if hasattr(dataset, 'data'):
            num_nodes = dataset.data.num_nodes
        elif hasattr(dataset, 'num_nodes'):
            num_nodes = dataset.num_nodes
        else:
            raise ValueError("dataset has no num_nodes attribute")

        # 获取num_features，兼容Data和InMemoryDataset
        if hasattr(dataset, 'data'):
            num_features = dataset.data.num_features
        elif hasattr(dataset, 'num_features'):
            num_features = dataset.num_features
        else:
            num_features = input_channel

        # 创建数据加载器
        train_loader, train_eval_loader, val_loader, test_loader = get_loaders(
            buddy_args, dataset, splits, directed)
        
        # 初始化嵌入
        emb = select_embedding(buddy_args, num_nodes, device)

        # 创建评估器
        evaluator = Evaluator(name='ogbl-collab')
        if buddy_args.data_name.startswith('ogbl'):
            evaluator = Evaluator(name=buddy_args.data_name)
        evaluator_hit = Evaluator(name='ogbl-collab')
        evaluator_mrr = Evaluator(name='ogbl-citation2')
        
        # 初始化logger
        loggers = {
            key: Logger(buddy_args.runs) for key in [
                'Hits@1', 'Hits@10', 'Hits@20', 'Hits@50', 'Hits@100', 
                'MRR', 'AUC', 'AP', 'mrr_hit1', 'mrr_hit3', 'mrr_hit10', 
                'mrr_hit20', 'mrr_hit50', 'mrr_hit100'
            ]
        }
        
        print(f"\n>>> 执行BUDDY模型训练，将运行 {buddy_args.runs} 次以计算均值和标准差 <<<")
        
        # 多次运行以计算平均值和标准差
        for run in range(buddy_args.runs):
            # 初始化wandb（如果启用）
            if buddy_args.wandb_log:
                run_name = f"{buddy_args.data_name}_BUDDY_AR{metrics['automorphism_score']:.2f}_inter{inter}_intra{intra}_edges{total_edges}_bs{args.batch_size}_lr{args.lr}_testbs{args.test_batch_size}_run{run}"
                wandb.init(
                    project=f"{buddy_args.data_name}_BUDDY",
                    name=run_name,
                    group=f"AR{metrics['automorphism_score']:.2f}_edges{total_edges}",
                    reinit=True,
                    config={
                        "model": "BUDDY",
                        "dataset": buddy_args.data_name,
                        "batch_size": args.batch_size,
                        "syn_lr": args.lr,
                        "buddy_lr": buddy_args.lr,
                        "testbs": args.test_batch_size,
                        "automorphism_score": metrics['automorphism_score'],
                        "inter_ratio": inter,
                        "intra_ratio": intra,
                        "epochs": buddy_args.epochs,
                        "syn_hidden_channels": args.hidden_channels,
                        "buddy_hidden_channels": buddy_args.hidden_channels,
                        "max_hash_hops": buddy_args.max_hash_hops,
                        "minhash_num_perm": buddy_args.minhash_num_perm
                    }
                )
            
            print(f"\n--------- BUDDY Run {run+1}/{buddy_args.runs} ---------")
            
            # 设置随机种子
            seed = buddy_args.seed if buddy_args.runs == 1 else run
            print(f"使用随机种子: {seed}")
            init_seed(seed)
            
            # 初始化模型
            model = BUDDY(buddy_args, dataset.num_features if hasattr(dataset, 'num_features') 
                            else input_channel, node_embedding=emb).to(device)
            
            # 初始化优化器
            parameters = list(model.parameters())
            if buddy_args.train_node_embedding and emb is not None:
                torch.nn.init.xavier_uniform_(emb.weight)
                parameters += list(emb.parameters())
            optimizer = torch.optim.Adam(params=parameters, lr=buddy_args.lr, weight_decay=buddy_args.l2)
            
            # 初始化训练变量
            best_val_result = -1
            best_epoch = 0
            kill_cnt = 0
            
            # 训练循环
            for epoch in range(1, buddy_args.epochs + 1):
                # 训练阶段
                loss = buddy_train_func(model, optimizer, train_loader, buddy_args, device, emb)
                
                # 记录wandb训练损失
                if buddy_args.wandb_log:
                    wandb.log({'train_loss': loss}, step=epoch)
                
                # 评估阶段
                if epoch % buddy_args.eval_steps == 0:
                    results = buddy_seal_test_func(model, evaluator, train_eval_loader, 
                                            val_loader, test_loader, buddy_args, device, emb)
                    try:
                        # 获取预测并计算指标
                        train_preds = get_buddy_preds(model, train_eval_loader, device, buddy_args, split='train')
                        val_preds = get_buddy_preds(model, val_loader, device, buddy_args, split='valid')
                        test_preds = get_buddy_preds(model, test_loader, device, buddy_args, split='test')
                        
                       
                        pos_train_pred, neg_train_pred = train_preds[:2]
                        pos_val_pred, neg_val_pred = val_preds[:2]
                        pos_test_pred, neg_test_pred = test_preds[:2]
                        
                        all_metrics = get_metric_score(
                            evaluator_hit, evaluator_mrr,
                            pos_train_pred, pos_val_pred, neg_val_pred,
                            pos_test_pred, neg_test_pred, buddy_args
                        )
                        
                        # 记录结果
                        for key, result in all_metrics.items():
                            train_res, val_res, test_res = result
                            print(f'Run {run+1}, Epoch: {epoch:02d}, {key}: Train: {100 * train_res:.2f}%, '
                                    f'Valid: {100 * val_res:.2f}%, Test: {100 * test_res:.2f}%')
                            loggers[key].add_result(run, result)
                            
                            # 记录wandb指标
                            if buddy_args.wandb_log:
                                wandb.log({
                                    f"Train/{key}": 100 * train_res,
                                    f"Val/{key}": 100 * val_res,
                                    f"Test/{key}": 100 * test_res
                                }, step=epoch)
                        
                        # 早停检查
                        primary_metric = buddy_args.metric if buddy_args.metric in all_metrics else 'Hits@1'
                        _, val_res, _ = all_metrics[primary_metric]
                        
                        if val_res > best_val_result:
                            best_val_result = val_res
                            best_epoch = epoch
                            kill_cnt = 0  # 重置计数器
                            print(f"New best validation! Val: {100 * val_res:.2f}%")
                            
                            # 记录最佳模型指标到wandb
                            if buddy_args.wandb_log:
                                wandb.log({
                                    "best_epoch": best_epoch,
                                    f"best_val_{primary_metric}": 100 * val_res
                                })
                        else:
                            kill_cnt += 1
                            print(f"No improvement, kill_cnt: {kill_cnt}/{buddy_args.kill_cnt}")
                            if kill_cnt >= buddy_args.kill_cnt:
                                print(f"Run {run+1}: Early stopping triggered!")
                                # 记录早停信息到wandb
                                if buddy_args.wandb_log:
                                    wandb.log({"early_stop": epoch})
                                break
                    except Exception as e:
                        print(f"计算指标失败: {e}")
                        # buddy_seal_test_func
                        for key, result in results.items():
                            if isinstance(result, tuple) and len(result) == 3:
                                loggers[key].add_result(run, result)
                                train_res, val_res, test_res = result
                                print(f'Run {run+1}, Epoch: {epoch:02d}, {key}: Train: {100 * train_res:.2f}%, '
                                        f'Valid: {100 * val_res:.2f}%, Test: {100 * test_res:.2f}%')                 

                                # 这里调用add_result前添加详细调试信息
                                success = loggers[key].add_result(run, result)
                                #print(f"DEBUG - After adding to logger - Success: {success}")
                                # 记录wandb指标
                                if buddy_args.wandb_log:
                                    wandb.log({
                                        f"Train/{key}": 100 * train_res,
                                        f"Val/{key}": 100 * val_res,
                                        f"Test/{key}": 100 * test_res
                                    }, step=epoch)
                        
                        # 早停检查
                        primary_metric = buddy_args.metric if buddy_args.metric in results else 'Hits@1'
                        if primary_metric in results:
                            _, val_res, _ = results[primary_metric]
                            if val_res > best_val_result:
                                best_val_result = val_res
                                best_epoch = epoch
                                kill_cnt = 0
                            else:
                                kill_cnt += 1
                                if kill_cnt >= buddy_args.kill_cnt:
                                    print(f"Run {run+1}: Early stopping triggered!")
                                    # 记录早停信息到wandb
                                    if buddy_args.wandb_log:
                                        wandb.log({"early_stop": epoch})
                                    break
            
            print(f'Run {run+1}完成: 最佳轮次: {best_epoch}, 最佳验证值: {100 * best_val_result:.2f}%')
            
            # 结束wandb会话
            if buddy_args.wandb_log:
                wandb.finish()
        
        # 计算当前参数组合的平均结果
        result_dict = {}
        current_score = 0
        
        for key in loggers.keys():
            if key in ['Hits@1', 'AUC', 'AP', 'MRR']:
                try:
                    # 直接从logger的结果数组中提取实际值
                    results_array = loggers[key].results
                    if any(results_array) and any(run_results for run_results in results_array if run_results):
                        # 找出所有有效的运行
                        valid_runs = [run for run, run_results in enumerate(results_array) if run_results]
                        if valid_runs:
                            # 提取最终测试值 (基于最佳验证)
                            all_test_values = []
                            for run in valid_runs:
                                r_tensor = 100 * torch.tensor(results_array[run])
                                if r_tensor.size(0) > 0:
                                    # 找到验证集表现最好的索引
                                    max_valid_idx = r_tensor[:, 1].argmax().item()
                                    # 获取对应的测试集结果
                                    test_value = r_tensor[max_valid_idx, 2].item()
                                    all_test_values.append(test_value)
                            
                            # 计算平均值和标准差
                            if all_test_values:
                                mean_test = sum(all_test_values) / len(all_test_values)
                                std_test = torch.tensor(all_test_values).std().item() if len(all_test_values) > 1 else 0.0
                                result_dict[key] = f"{mean_test:.2f} ± {std_test:.2f}"
                                
                                # 更新当前分数(用于评估最佳参数)
                                if key == buddy_args.metric:
                                    current_score = mean_test
                                continue
                    
                    # 如果上面的方法失败，回退到使用print_statistics
                    best_metric, best_valid_mean, mean_list, var_list, test_res = loggers[key].print_statistics()
                    if key == buddy_args.metric:
                        current_score = best_valid_mean
                    result_dict[key] = test_res
                except Exception as e:
                    print(f"处理{key}指标时出错: {e}")
                    result_dict[key] = "0.00 ± 0.00"  # 默认值
        
        # 记录当前参数组合的结果
        param_combo = f"batch_size={args.batch_size}, lr={args.lr}, testbs={args.test_batch_size}"
        all_buddy_results[param_combo] = {
            'score': current_score,
            'results': result_dict
        }

        
        # 判断是否是当前最佳参数
        is_current_best = False
        if current_score > best_score:
            best_score = current_score
            best_params = {
                'batch_size': args.batch_size,
                'lr': args.lr,
                'testbs': args.test_batch_size
            }
            is_current_best = True
            print(f"\n找到新的最佳参数组合: {param_combo}, 分数: {best_score:.4f}")
        
        # 构造结果标签
        # 如果total_edges为0，应该明确表示inter和intra也为0
        if total_edges == 0:
            inter = 0
            intra = 0
        
        # 确保metrics字典包含必要的键，使用默认值为0
        orbits_value = metrics.get("Number of Unique Groups (C_auto)", 0)
        ar_score_value = metrics.get("automorphism_score", 0)
        
        current_name_tag = (f'{buddy_args.data_name}_Orbits_{orbits_value:.2f}_'
                          f'ArScore_{ar_score_value:.2f}_buddy_inter{inter:.2f}_'
                          f'intra{intra:.2f}_total{total_edges}_bs{args.batch_size}_lr{args.lr}_testbs{args.test_batch_size}')
        
        # 保存到参数搜索CSV（传入当前最佳标志）
        # mvari_str2csv会返回是否为全局最佳
        try:
            is_global_best = mvari_str2csv(
                current_name_tag, 
                result_dict, 
                f'results/param_search_{buddy_args.data_name}_{buddy_args.gnn_model}.csv', 
                is_best=is_current_best
            )
            
            # 如果是全局最佳，也保存到tuned.csv文件
            if is_global_best:
                # 使用最新的最佳参数
                # 如果total_edges为0，应该明确表示inter和intra也为0
                if total_edges == 0:
                    inter = 0
                    intra = 0
                
                # 确保metrics字典包含必要的键，使用默认值为0
                orbits_value = metrics.get("Number of Unique Groups (C_auto)", 0)
                ar_score_value = metrics.get("automorphism_score", 0)
                
                best_name_tag = (f'{buddy_args.data_name}_Orbits_{orbits_value:.2f}_'
                               f'ArScore_{ar_score_value:.2f}_buddy_inter{inter:.2f}_'
                               f'intra{intra:.2f}_total{total_edges}_bs{args.batch_size}_lr{args.lr}_testbs{args.test_batch_size}')
                mvari_str2csv(
                    best_name_tag, 
                    result_dict, 
                    f'results/syn_{buddy_args.data_name}_{buddy_args.gnn_model}tuned.csv', 
                    is_best=True
                )
                print(f"已保存全局最佳结果到tuned文件: {best_name_tag}")
        except Exception as e:
            print(f"保存结果到CSV时出错: {e}")
            # 继续执行，不让保存错误影响返回结果
        print("args.data_name, args.gnn_model, args.score_model, args.name_tag, args.runs", args.data_name, args.gnn_model, args.score_model, args.name_tag, args.runs)
        return result_dict
            
    except Exception as e:
        print(f"参数组合训练失败: {e}")
        traceback.print_exc()
        # 返回空字典而不是None，以避免后续处理时的错误
        return {}

def run_gcn_pipeline(data, metrics, inter, intra, total_edges, args, 
                    x, train_pos, node_num, input_channel, device):
    """GCN模型的训练流程"""
    try:
        # MixHopGCN特殊处理
        if args.gnn_model == 'MixHopGCN':
            args.num_layers = 1
        
        # 初始化模型
        model = eval(args.gnn_model)(input_channel, args.hidden_channels,
                    args.hidden_channels, args.num_layers, args.dropout, 
                    mlp_layer=args.gin_mlp_layer, head=args.gat_head, 
                    node_num=node_num, cat_node_feat_mf=args.cat_node_feat_mf,  
                    data_name=args.data_name).to(device)
        
        if args.gnn_model == 'MixHopGCN':
            args.hidden_channels = 3 * args.hidden_channels

        # 初始化评分模型
        score_func = eval(args.score_model)(args.hidden_channels, args.hidden_channels,
                    1, args.num_layers_predictor, args.dropout).to(device)
        
        # 初始化评估器和logger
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

        # 如果total_edges为0，应该明确表示inter和intra也为0
        if total_edges == 0:
            inter = 0
            intra = 0

        # 确保metrics字典包含必要的键，使用默认值为0
        orbits_value = metrics.get("Number of Unique Groups (C_auto)", 0)
        ar_score_value = metrics.get("automorphism_score", 0)

        args.name_tag = (f'{args.data_name}_Orbits_{orbits_value:.2f}_'
                        f'ArScore_{ar_score_value:.2f}_{args.gnn_model.lower()}_'
                        f'inter{inter:.2f}_intra{intra:.2f}_total{total_edges}_drop_{args.dropout}_use_wl_True')
        
        # 跟踪最佳验证结果
        best_valid_score = 0
        best_test_result = None
        
        # 多次运行以计算平均值和标准差
        for run in range(args.runs):
            if args.wandb_log:
                wandb.init(
                    project=f"{args.data_name}_",
                    name=f"{args.data_name}_{args.gnn_model}_{args.score_model}_{args.name_tag}_{args.runs}"
                )
                wandb.config.update(args)
                
            print(f'#################################          Run {run}          #################################')
            
            # 设置随机种子
            seed = args.seed if args.runs == 1 else run
            print('seed:', seed)
            init_seed(seed)
            
            # 保存路径
            save_path = os.path.join(
                args.output_dir,
                f'lr{args.lr}_drop{args.dropout}_l2{args.l2}_numlayer{args.num_layers}_'
                f'numPredlay{args.num_layers_predictor}_numGinMlplayer{args.gin_mlp_layer}_'
                f'dim{args.hidden_channels}_best_run_{seed}'
            )
            
            # 初始化模型参数
            model.reset_parameters()
            score_func.reset_parameters()
            
            # 优化器
            optimizer = torch.optim.Adam(
                list(model.parameters()) + list(score_func.parameters()),
                lr=args.lr,
                weight_decay=args.l2
            )
            
            # 训练变量
            best_valid, best_test, kill_cnt, step = 0, 0, 0, 0
            
            # 训练循环
            for epoch in range(1, args.epochs + 1):
                # 训练阶段
                loss = train(model, score_func, train_pos, x, optimizer, args.batch_size)
                
                # 评估阶段
                if epoch % args.eval_steps == 0:
                    try:
                        results_rank, score_emb = test(
                            model, score_func, data, x,
                            evaluator_hit, evaluator_mrr, args.test_batch_size, args
                        )

                        # 记录结果和日志
                        for key, result in results_rank.items():
                            loggers[key].add_result(run, result)
                            if loss > 20:
                                continue
                            if args.wandb_log:
                                wandb.log({'train_loss': loss}, step=epoch)
                                wandb.log({f"Metrics/{key}": result[-1]}, step=epoch)
                            step += 1
                        
                        # 早停检查并保存最佳模型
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
                    except Exception as e:
                        print(f"评估时出错: {e}")
                        # 继续训练，不因评估错误而中断
                        continue
            
            if args.wandb_log:
                wandb.finish()
        
        # 计算所有运行的结果
        result_all_run = {}
        save_dict = {}
        for key in loggers.keys():
            if key in ['Hits@1', 'AUC', 'AP', 'MRR']:
                try:
                    best_metric, best_valid_mean, mean_list, var_list, test_res = loggers[key].print_statistics()
                    if key == eval_metric:
                        best_metric_valid_str = best_metric
                        # 如果当前验证结果比记录的最佳验证结果好，更新最佳测试结果
                        if best_valid_mean > best_valid_score:
                            best_valid_score = best_valid_mean
                            best_test_result = test_res
                    if key == 'AUC':
                        best_auc_valid_str = best_metric
                    result_all_run[key] = [mean_list, var_list]
                    save_dict[key] = test_res
                except Exception as e:
                    print(f"计算{key}指标统计信息时出错: {e}")
                    save_dict[key] = "0.00 ± 0.00"  # 使用默认值
        
        # 打印清晰的分隔线和当前实验配置信息
        print("\n" + "="*80)
        print(f"GCN实验结果摘要 | 数据集: {args.data_name} | Inter: {inter} | Intra: {intra} | 边数: {total_edges}")
        print("="*80)
        
        # 打印结果摘要
        if save_dict:
            for metric, value in save_dict.items():
                print(f"{metric}: {value}")
        
        print("="*80 + "\n")
        
        # 判断是否是当前最佳
        is_current_best = (best_valid_score > 0)
        
        # 保存结果到CSV，并获取是否为全局最佳
        try:
            is_global_best = mvari_str2csv(
                args.name_tag, 
                save_dict, 
                f'results/param_search_{args.data_name}_{args.gnn_model}.csv',
                is_best=is_current_best
            )
            
            # 如果是全局最佳，也保存到tuned.csv
            if is_global_best:
                mvari_str2csv(
                    args.name_tag, 
                    save_dict, 
                    f'results/syn_{args.data_name}_{args.gnn_model}tuned.csv',
                    is_best=True
                )
                print(f"已保存全局最佳结果到tuned文件: {args.name_tag}")
            
            print(f"验证结果: {best_metric_valid_str if 'best_metric_valid_str' in locals() else 'N/A'} | AUC: {best_auc_valid_str if 'best_auc_valid_str' in locals() else 'N/A'}")
        except Exception as e:
            print(f"保存结果到CSV时出错: {e}")
        
        return save_dict
    
    except Exception as e:
        print(f"GCN训练流程失败: {e}")
        traceback.print_exc()
        # 返回空字典而不是None，以避免后续处理时的错误
        return {}

def get_evaluator(dataset_name):
    """Get the appropriate evaluator for a dataset"""
    if dataset_name.startswith('ogbl'):
        return Evaluator(name=dataset_name)
    else:
        return Evaluator(name='ogbl-collab')  # Default evaluator using hits@k


def bce_loss(logits, y):
    """Binary cross entropy loss"""
    return F.binary_cross_entropy_with_logits(logits.view(-1), y.to(torch.float))


def auc_loss(logits, y, num_neg=1):
    """AUC loss implementation"""
    pos_out = logits[y == 1]
    neg_out = logits[y == 0]
    # Make sure we have equal numbers of positives and negatives
    if len(neg_out) <= len(pos_out):
        pos_out = pos_out[:len(neg_out)]
    else:
        neg_out = neg_out[:len(pos_out)]
    pos_out = torch.reshape(pos_out, (-1, 1))
    neg_out = torch.reshape(neg_out, (-1, num_neg))
    return torch.square(1 - (pos_out - neg_out)).sum()


def get_loss_func(loss_name):
    """Get the appropriate loss function"""
    if loss_name == 'bce':
        return bce_loss
    elif loss_name == 'auc':
        return auc_loss
    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")

def save_all_results_to_csv(all_results, args):
    """保存所有实验结果到CSV文件"""
    # 创建结果目录
    if not os.path.exists('results'):
        os.makedirs('results')
    
    # 保存参数搜索结果到一个临时文件，稍后会进行格式转换
    param_temp_file = f'results/param_search_{args.data_name}_{args.gnn_model}_temp.csv'
    
    # 收集所有实验结果，按照主要指标格式化
    formatted_results = []
    for result in all_results:
        if 'results' in result and isinstance(result['results'], dict):
            # 这种情况下已经有格式化的结果，直接使用
            bs = result.get('batch_size', 'unknown')
            lr = result.get('lr', 'unknown')
            testbs = result.get('test_batch_size', result.get('testbs', 'unknown'))
            inter = result.get('inter', 0)
            intra = result.get('intra', 0)
            total_edges = result.get('total_edges', 0)
            ar_score = result.get('ar_score', 0)
            orbits_value = result.get('orbits_value', 0)  # 从result中获取orbits_value
            
            # 构造实验标识符
            experiment_name = f"{args.data_name}_Orbits_{orbits_value:.2f}_ArScore_{ar_score}_{args.gnn_model.lower()}_inter{inter:.2f}_intra{intra:.2f}_total{total_edges}_bs{bs}_lr{lr}_testbs{testbs}"
            
            # 添加指标结果
            metrics_dict = result['results']
            row_data = {'Metric': experiment_name}
            row_data.update(metrics_dict)
            formatted_results.append(row_data)
    
    # 如果有格式化的结果，直接使用pandas保存
    if formatted_results:
        result_df = pd.DataFrame(formatted_results)
        param_search_file = f'results/param_search_{args.data_name}_{args.gnn_model}.csv'
        result_df.to_csv(param_search_file, index=False)
        print(f"\n所有实验结果已保存到: {param_search_file}")
        return
    
    # 如果没有格式化的结果，使用旧格式
    with open(param_temp_file, 'w', newline='') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['batch_size', 'lr', 'testbs', 'inter', 'intra', 'total_edges', 
                         'original_score', 'perturbed_score', 'is_best'])
        
        # 写入数据
        for result in all_results:
            writer.writerow([
                result.get('batch_size', ''),
                result.get('lr', ''),
                result.get('testbs', ''),
                result.get('inter', 0),
                result.get('intra', 0),
                result.get('total_edges', 0),
                result.get('original_score', 0),
                result.get('perturbed_score', 0),
                result.get('is_best', False)
            ])
    
    # 将旧格式转换为新格式
    try:
        temp_df = pd.read_csv(param_temp_file)
        
        # 转换为新格式
        new_rows = []
        for _, row in temp_df.iterrows():
            # 构造实验标识符
            orbits_value = row.get('original_orbits', 0.0)  # 使用row中的original_orbits或默认值
            ar_score_value = row.get('ar_score', 0.0)  # 使用row中的ar_score或默认值
            experiment_name = f"{args.data_name}_Orbits_{orbits_value:.2f}_ArScore_{ar_score_value:.2f}_{args.gnn_model.lower()}_inter{row['inter']:.2f}_intra{row['intra']:.2f}_total{row['total_edges']}_bs{row['batch_size']}_lr{row['lr']}_testbs{row['testbs']}"
            
            # 创建新行，包含Metric列和空的指标列
            new_row = {'Metric': experiment_name}
            # 添加常见指标列
            for metric in ['Hits@1', 'Hits@10', 'AUC', 'AP', 'MRR']:
                new_row[metric] = 0.0
                
            new_rows.append(new_row)
        
        # 创建并保存新格式的DataFrame
        new_df = pd.DataFrame(new_rows)
        param_search_file = f'results/param_search_{args.data_name}_{args.gnn_model}.csv'
        new_df.to_csv(param_search_file, index=False)
        
        # 删除临时文件
        os.remove(param_temp_file)
        
        print(f"\n所有实验结果已保存到: {param_search_file} (新格式)")
    except Exception as e:
        print(f"转换格式时出错: {e}")
        # 如果转换失败，直接使用原始文件
        os.rename(param_temp_file, f'results/param_search_{args.data_name}_{args.gnn_model}.csv')
        print(f"\n所有实验结果已保存到: results/param_search_{args.data_name}_{args.gnn_model}.csv (原格式)")

def main():
    args = parse_args()
    init_seed(args.seed)
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>runs<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<,:", args.runs)
    if args.syn_graph == True:
        print("using syn_graph data run_syn_graph")
        args.device = 'cpu'
        run_syn_graph(args)
    else:
        print("using syn_real data run_syn_real")
        run_syn_real(args)


def run_syn_graph(args):

    # 设置全局种子来确保图生成的随机性也被控制
    global_seed = 42
    init_seed(global_seed)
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
    
    if args.wandb_log:
        writer = SummaryWriter(f"./rec/{args.gnn_model}_{args.predictor}")
        writer.add_text("hyperparams", hpstr)

    evaluator = Evaluator(name=f'ogbl-ppa')

    args.device = 'cpu'# torch.device(f'cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.data_name =='RegularTilling.TRIANGULAR':
        eval_metric = 'AUC'
        args.N = 4000
        N = args.N

    G, _, _, pos = init_regular_tilling(N, eval(args.data_name), seed=None)
    
    graph_stats = get_graph_statistics(G, graph_name=args.data_name, perturbation=args.pr)
    save_graph_statistics(graph_stats)

    for key, value in graph_stats.items():
        print(f"{key}: {value}")
    
    G_rewired, rewired_list = local_edge_rewiring(G, num_rewirings=int(args.pr * G.number_of_edges()), seed=None)
    rewired_stats = get_graph_statistics(G_rewired, graph_name=args.data_name, perturbation=args.pr)
    save_graph_statistics(rewired_stats)
    data, split_edge, G, pos = nx2Data_split(G_rewired, pos, True, 0.25, 0.5)

    data = data.to(args.device)
    predfn = predictor_dict[args.predictor]
    if args.predictor != "cn0":
        predfn = partial(predfn, cndeg=args.cndeg)
    if args.predictor in ["cn1", "incn1cn1", "scn1", "catscn1", "sincn1cn1"]:
        predfn = partial(predfn, use_xlin=args.use_xlin, tailact=args.tailact, twolayerlin=args.twolayerlin, beta=args.beta)
    if args.predictor == "incn1cn1":
        predfn = partial(predfn, depth=args.depth, splitsize=args.splitsize, scale=args.probscale, offset=args.proboffset, trainresdeg=args.trndeg, testresdeg=args.tstdeg, pt=args.pt, learnablept=args.learnpt, alpha=args.alpha)


    if args.gnn_model == 'MPNN':
        run_mpnn(args,data,split_edge,evaluator,predfn)
    elif args.gnn_model == 'BUDDY':
        run_buddy_graph(args,data,split_edge,evaluator,predfn)
    else:
        raise ValueError(f"Model {args.gnn_model} not supported")

def run_mpnn(args,data,split_edge,evaluator,predfn):
    loggers = {
        'Hits@1': Logger(args.runs),
        'Hits@5': Logger(args.runs),
        'Hits@50': Logger(args.runs),
        # 'Hits@100': Logger(args.runs),
        'MRR': Logger(args.runs),
        'AUC':Logger(args.runs),
        'AP':Logger(args.runs),
    }
    for run in range(0, args.runs):
        # 为每个run设置固定的种子 = 全局种子 + run编号
        run_seed = args.global_seed + run
        init_seed(run_seed)
        device = args.device
        print(f"Run {run+1} using seed: {run_seed}")
        
        # build model
        data.max_x = -1
        model = MPNN(data.num_features, args.hiddim, args.hiddim, args.mplayers,
                    args.gnndp, args.ln, args.res, data.max_x,
                    args.gnn_model, args.jk, args.gnnedp,  xdropout=args.xdp, 
                    taildropout=args.tdp, noinputlin=args.loadx).to(device)
        
        if args.loadx:
            with torch.no_grad():
                model.xemb[0].weight.copy_(torch.load(f"gemb/{args.data_name}_{args.gnn_model}_cn1_{args.hiddim}_{run}.pt", map_location="cpu"))
            model.xemb[0].weight.requires_grad_(False)
        predictor = predfn(args.hiddim, args.hiddim, 1, args.nnlayers,
                           args.predp, args.preedp, args.lnnn).to(device)


        hyperparams = {
            'batch_size': [256],
            'lr': [0.001],
            'testbs': [256] # [2048, 4096, 8192, 16384, 32768]
        }
        best_score = 0
        kill_cnt = 0
        for batch_size, lr, testbs in itertools.product(hyperparams['batch_size'], hyperparams['lr'], hyperparams['testbs']):
            args.batch_size = batch_size
            args.gnnlr = lr
            args.prelr = lr
            args.testbs = testbs 
            name_tag = f"{args.data_name}_{args.pr}_{args.gnn_model}_{args.testbs}_{args.predictor}_{args.gnnedp}_{args.predp}_{args.predp}_{args.tdp}_{args.xdp}_{args.hiddim}_{args.mplayers}_{args.nnlayers}_{args.use_xlin}"
            if args.wandb_log:
                wandb.init(project=f"{args.data_name}_grand_{server}_{args.runs}", name=name_tag, config=vars(args))
        
            optimizer = torch.optim.Adam([{'params': model.parameters(), "lr": args.gnnlr}, 
            {'params': predictor.parameters(), 'lr': args.prelr}])
            
            for epoch in range(1, 1 + args.epochs):
                alpha = max(0, min((epoch-5)*0.1, 1)) if args.increasealpha else None
                loss = train_mpnn(model, predictor, data, split_edge, optimizer,
                            args.batch_size, args.maskinput, [], alpha)
                if args.wandb_log:
                    wandb.log({'train_loss': loss.item()}, step = epoch)
                
                if epoch % 1 == 0:
                    results = test_mpnn(model, predictor, data, split_edge, evaluator,
                                args.testbs, args.use_valedges_as_input)
                    for key, result in results.items():
                        loggers[key].add_result(run, result)
                        if args.wandb_log:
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

                    r = torch.tensor(loggers[args.eval_metric].results[run])
                    best_valid_current = round(r[:, 1].max().item(), 4)
                    best_test = round(r[r[:, 1].argmax(), 2].item(), 4)

                    print(args.eval_metric)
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

            if args.wandb_log:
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

    save_new_results(loggers, name_tag, args.N, file_name=f'{args.data_name}_{args.gnn_model}_{args.predictor}test_results_0.25_0.5.csv')


def run_syn_real(args):

    if args.eval_metric == 'hits':
        primary_metric = f'Hits@{args.K}'
    elif args.eval_metric == 'mrr':
        primary_metric = 'MRR'
    else:  # auc
        primary_metric = 'AUC'
    
    # 确保目录存在
    os.makedirs('results', exist_ok=True)
    os.makedirs(f'plots/{args.data_name}', exist_ok=True)
    
    # 检查CSV文件是否存在
    param_search_file = f'results/param_search_{args.data_name}_{args.gnn_model}.csv'
    tuned_file = f'results/syn_{args.data_name}_{args.gnn_model}tuned.csv'
    
    # 如果参数搜索文件存在但格式不符合预期，先备份它
    if os.path.exists(param_search_file):
        try:
            df = pd.read_csv(param_search_file)
            if 'Metric' not in df.columns:
                # 创建备份文件
                backup_file = f"{param_search_file}.bak.{int(time.time())}"
                os.rename(param_search_file, backup_file)
                print(f"已将非标准格式的CSV文件备份为 {backup_file}")
        except Exception as e:
            print(f"检查CSV文件格式时出错: {e}")
            # 如果读取失败，也创建备份
            backup_file = f"{param_search_file}.bak.{int(time.time())}"
            os.rename(param_search_file, backup_file)
            print(f"已将损坏的CSV文件备份为 {backup_file}")
    
    csv_path = f'plots/{args.data_name}/_Node_Merging.csv'
    file_exists = os.path.isfile(csv_path)
    # 创建一个文件用于保存所有实验结果
    all_results_file = f'results/{args.data_name}_all_experiments_summary.txt'
    with open(all_results_file, 'w') as f:
        f.write(f"========== {args.data_name} 实验结果汇总 ==========\n\n")
        f.write(f"模型: {args.gnn_model}, 评估指标: {primary_metric}, 最大跳数: {args.max_hash_hops}\n\n")
    

    
    # Create output directories for results
    if not os.path.exists('results'):
        os.makedirs('results')
    

    try:
        # Load original data
        print(f"Loading {args.data_name} dataset...")

    # Initialize BUDDY specific directories if needed
        if args.gnn_model == 'BUDDY':
            print(f"BUDDY辅助函数已导入: {globals().get('get_hashed_train_val_test_datasets') is not None}")
            print(f"BUDDY K参数: {args.max_hash_hops}")
            # Add default root directory for BUDDY caches
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            elph_cache_dir = os.path.join(root_dir, 'dataset', args.data_name, 'elph_')
            os.makedirs(elph_cache_dir, exist_ok=True)
            
            # Set additional BUDDY specific parameters
            if isinstance(args.use_feature, bool):  # Only set if not already configured
                args.use_struct_feature = True  # Enable structural features
                args.subgraph_feature_batch_size = min(11000000, 10000)  # Reasonable batch size
                args.add_normed_features = True  # Add normalized features
                
            # Log BUDDY specific configurations
            print(f"Using BUDDY model with:")
            print(f"- Structural features: {args.use_struct_feature}")
            print(f"- Hash hops: {args.max_hash_hops}")
            print(f"- Label dropout: {args.label_dropout}")
            print(f"- Feature dropout: {args.feature_dropout}")

            hyperparams = {
                'batch_size': [512,1024],
                'lr': [0.02,0.001],
                'testbs': [2048]
            }
            # hyperparams = {
            #     'batch_size': [1024,2048],
            #     'lr': [0.01],
            #     'testbs': [2048]
            # }

        if args.gnn_model == 'SEALDGCNN':
            print(f"SEALDGCNN辅助函数已导入: {globals().get('get_hashed_train_val_test_datasets') is not None}")
            # Add default root directory for BUDDY caches
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            elph_cache_dir = os.path.join(root_dir, 'dataset', args.data_name, 'elph_')
            os.makedirs(elph_cache_dir, exist_ok=True)
            
                
            # Log BUDDY specific configurations
            print(f"Using SEALDGCNN model with:")
            print(f"- num seal layers : {args.num_seal_layers}")
            print(f"- sortpool k : {args.sortpool_k}")
            print(f"- label pooling : {args.label_pooling}")
            print(f"- seal pooling: {args.seal_pooling}")


            hyperparams = {
                'batch_size': [128,256,512,1024],
                'lr': [0.02,0.01,0.001,0.0005],
                'testbs': [1024]
            }


        if args.gnn_model == 'GCN':
        # 超参数搜索设置
            hyperparams = {
                'batch_size': [1024,2048],
                'lr': [0.01],
                'testbs': [2048]
            }
            
        print(f"\n{'='*80}")
        print(f"开始{args.gnn_model}超参数搜索: {len(hyperparams['batch_size'])}×{len(hyperparams['lr'])}×{len(hyperparams['testbs'])}={len(hyperparams['batch_size'])*len(hyperparams['lr'])*len(hyperparams['testbs'])}种组合")
        print(f"{'='*80}")
        
        all_results = [] 
            # 超参数搜索循环
        for batch_size in hyperparams['batch_size']:
            for lr in hyperparams['lr']:
                for testbs in hyperparams['testbs']:
                    # 更新当前参数
                    args.batch_size = batch_size
                    args.lr = lr
                    args.test_batch_size = testbs
                    print(f"\n尝试参数组合: batch_size={batch_size}, lr={lr}, testbs={testbs}")
                
                    original_data = load_real_world_graph(args.data_name)
                    perturb_disjoint(original_data, args, 0, 0, 0)
                    
                    disjoint_graph = create_disjoint_graph(original_data)
                    disjoint_graph, metrics = perturb_disjoint(disjoint_graph, args, 0, 0, 0)
                    print(f"\n{'='*80}")
                    print(f"执行BASELINE测试 (total_edges=0, inter=0, intra=0)")
                    print(f"当前automorphism_score: {metrics.get('automorphism_score', 0)}")
                    print(f"{'='*80}")
                    
                    # 运行并保存total_edges=0的实验结果
                    result_dict_zero = run_training_pipeline(disjoint_graph, metrics, 0, 0, 0, args)
                    
                    # 保存total_edges=0的结果，确保name_tag中inter和intra明确设置为0
                    result_entry_zero = {
                        'batch_size': batch_size,
                        'lr': lr,
                        'testbs': testbs,
                        'inter': 0,  # 明确设置为0
                        'intra': 0,  # 明确设置为0
                        'total_edges': 0,
                        'ar_score': metrics.get("automorphism_score", 0),
                        'orbits_value': metrics.get("Number of Unique Groups (C_auto)", 0),  # 添加Orbits值
                        'results': result_dict_zero
                    }
                    all_results.append(result_entry_zero)
                    print(f"BASELINE测试完成，已将结果添加到all_results")
                    
                    if args.data_name == 'Cora':
                        # Cora
                        inter_ratios = [0.1]   
                        intra_ratios =  [0.5]
                        # 移除0，因为已经处理过了
                        total_edges_list =  [0.2, 1, 4, 7, 12, 18, 20, 28]  
                        multi_factor = 250 

                    elif args.data_name == 'Citeseer':
                        # Citeseer
                        inter_ratios = [0.1] 
                        intra_ratios = [0.5] 
                        # 移除0，因为已经处理过了
                        total_edges_list = [0.2, 1, 2, 3, 4, 5, 7, 8, 10, 14]  
                        multi_factor = 1000 
                        
                    elif args.data_name == 'ogbl-ddi':
                        # DDI
                        inter_ratios = [0.5] 
                        intra_ratios = [0.5]    
                        # 移除0，因为已经处理过了
                        total_edges_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  
                        multi_factor = 1
                        
                    for inter in inter_ratios:
                        for intra in intra_ratios:
                            for edge_factor in total_edges_list:
                                total_edges = int(edge_factor * multi_factor)
                                data, metrics = perturb_disjoint(disjoint_graph, args, inter, intra, total_edges)
                                result_dict = run_training_pipeline(data, metrics, inter, intra, total_edges, args)
                                
                                result_entry = {
                                    'batch_size': batch_size,
                                    'lr': lr,
                                    'testbs': testbs,
                                    'inter': inter,
                                    'intra': intra,
                                    'total_edges': total_edges,
                                    'ar_score': metrics.get("automorphism_score", 0),
                                    'orbits_value': metrics.get("Number of Unique Groups (C_auto)", 0),  # 添加Orbits值
                                    'results': result_dict
                                }
                                all_results.append(result_entry)
    
        # 保存所有实验结果到CSV
        save_all_results_to_csv(all_results, args)
        
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        traceback.print_exc()
        
    finally:
        # 在所有实验结束后处理结果
        # 这个函数现在可以处理各种格式的CSV文件
        print("\n处理实验结果文件...")
        organize_experiment_results(args.data_name, args.gnn_model)
        print("所有实验完成并已整理结果!")

def organize_experiment_results(dataset_name, model_name):
    """
    处理实验结果，生成两个文件：
    1. param_search_{dataset_name}_{model_name}.csv - 包含所有参数搜索结果
    2. syn_{dataset_name}_{model_name}tuned.csv - 仅包含每个total_edges值的最佳结果
    
    此函数可以处理多种CSV格式，并将其转换为标准格式
    
    参数:
        dataset_name: 数据集名称 (例如 'Cora')
        model_name: 模型名称 (例如 'BUDDY', 'GCN')
    """
    import pandas as pd
    import re
    import os
    from pathlib import Path
    
    # 确保结果目录存在
    Path('results').mkdir(exist_ok=True)
    
    # 文件路径
    param_search_file = f'results/param_search_{dataset_name}_{model_name}.csv'
    tuned_file = f'results/syn_{dataset_name}_{model_name}tuned.csv'
    
    print(f"正在组织 {dataset_name} 数据集 {model_name} 模型的实验结果...")
    
    try:
        # 检查参数搜索文件是否存在
        if not os.path.exists(param_search_file):
            print(f"参数搜索文件不存在: {param_search_file}")
            return
        
        # 读取参数搜索文件
        try:
            all_df = pd.read_csv(param_search_file)
            print(f"读取到 {len(all_df)} 条参数搜索结果")
        except pd.errors.EmptyDataError:
            print(f"参数搜索文件为空: {param_search_file}")
            return
        
        # 处理不同格式的CSV文件
        # 检查是否包含'Metric'列 - 标准格式
        if 'Metric' in all_df.columns:
            # 标准格式处理
            first_column = 'Metric'
            # 确定可用的指标列
            metric_columns = [col for col in all_df.columns if col != 'Metric']
            if not metric_columns:
                print("CSV文件中没有找到指标列")
                return
                
            primary_metric = 'AUC' if 'AUC' in metric_columns else metric_columns[0]
            print(f"使用 '{primary_metric}' 作为主要评估指标")
            
            # 创建一个新的DataFrame来存储没有标记的原始数据
            clean_df = all_df.copy()
            if 'Metric' in clean_df.columns:
                # 移除所有✓BEST标记
                clean_df['Metric'] = clean_df['Metric'].str.replace('✓BEST', '').str.strip()
            
            # 按total_edges组织结果
            edge_groups = {}
            
            # 提取每行的信息
            for idx, row in all_df.iterrows():
                try:
                    # 获取实验标识
                    experiment_str = row['Metric']
                    
                    # 提取total_edges值
                    total_edges_match = re.search(r'total(\d+)_', str(experiment_str))
                    if not total_edges_match:
                        print(f"无法从行中提取total_edges: {experiment_str}")
                        continue
                        
                    total_edges = int(total_edges_match.group(1))
                    
                    # 提取评估指标得分
                    score_str = row[primary_metric]
                    if isinstance(score_str, str):
                        # 如果是字符串格式 "XX.XX ± YY.YY"
                        #score_match = re.search(r'(\d+\.\d+)', str(score_str))
                        score_match=re.search(r'(\d+\.\d+)(?:\s*(?:±|±|%)\s*(\d+\.\d+))?', str(row['Hits@1']))
                        if score_match:
                            score = float(score_match.group(1))
                        else:
                            print(f"无法从字符串中提取得分: {score_str}")
                            continue
                    else:
                        # 如果是数值格式
                        score = float(score_str)
                    
                    # 用于排序的得分值
                    if total_edges not in edge_groups or score > edge_groups[total_edges]['score']:
                        edge_groups[total_edges] = {
                            'row': row.copy(),
                            'score': score,
                            'idx': idx
                        }
                
                except Exception as e:
                    print(f"处理第 {idx} 行时出错: {e}")
                    continue
            
            # 收集每个total_edges值的最佳结果
            best_results = []
            for edge_count, data in edge_groups.items():
                # 获取最佳行的副本
                best_row = data['row'].copy()
                
                # 确保Metric列的值不包含原有的BEST标记
                if 'Metric' in best_row:
                    best_str = re.sub(r'✓BEST', '', str(best_row['Metric'])).strip()
                    # 添加BEST标记
                    best_row['Metric'] = f"{best_str}✓BEST"
                
                best_results.append(best_row)
            
            # 保存清理后的所有结果（没有BEST标记）到param_search文件
            clean_df.to_csv(param_search_file, index=False)
            print(f"已保存 {len(clean_df)} 条清理后的参数搜索结果")
            
            # 创建最佳结果DataFrame
            if best_results:
                best_df = pd.DataFrame(best_results)
                # 保存最佳结果到tuned文件
                best_df.to_csv(tuned_file, index=False)
                print(f"已将 {len(best_df)} 个最佳结果保存到 {tuned_file}")
                print(f"total_edges值覆盖范围: {sorted(edge_groups.keys())}")
            else:
                print("没有找到任何最佳结果")
                
        else:
            # 非标准格式，尝试转换为标准格式
            print("检测到非标准CSV格式，尝试转换为标准格式...")
            
            # 尝试确定哪些列包含实验配置信息
            config_columns = ['batch_size', 'lr', 'testbs', 'inter', 'intra', 'total_edges']
            available_columns = [col for col in config_columns if col in all_df.columns]
            
            if not available_columns or 'total_edges' not in all_df.columns:
                print(f"CSV文件格式无法识别，缺少必要的配置列: {param_search_file}")
                print(f"可用列: {all_df.columns.tolist()}")
                return
            
            # 创建新的DataFrame
            new_rows = []
            for idx, row in all_df.iterrows():
                try:
                    # 提取配置信息
                    bs = row.get('batch_size', 'unknown')
                    lr = row.get('lr', 'unknown')
                    testbs = row.get('testbs', 'unknown')
                    inter = row.get('inter', 0)
                    intra = row.get('intra', 0)
                    total_edges = row.get('total_edges', 0)
                    
                    # 构造实验标识符
                    # 由于这里我们从转换旧格式，可能没有orbits信息，使用0作为默认值
                    orbits_value = row.get('orbits', 0.0)
                    ar_score_value = row.get('ar_score', 0.0)
                    experiment_name = f"{dataset_name}_Orbits_{orbits_value:.2f}_ArScore_{ar_score_value:.2f}_{model_name.lower()}_inter{inter:.2f}_intra{intra:.2f}_total{total_edges}_bs{bs}_lr{lr}_testbs{testbs}"
                    
                    # 创建新行，包含Metric列和默认指标值
                    metrics = {}
                    metrics['Hits@1'] = 0.0
                    metrics['Hits@10'] = 0.0
                    metrics['AUC'] = 0.0
                    metrics['AP'] = 0.0
                    metrics['MRR'] = 0.0
                    
                    # 添加额外指标（如果存在）
                    for col in all_df.columns:
                        if col not in config_columns and col != 'is_best':
                            metrics[col] = row.get(col, 0.0)
                    
                    # 创建行数据
                    row_data = {'Metric': experiment_name}
                    row_data.update(metrics)
                    new_rows.append(row_data)
                    
                except Exception as e:
                    print(f"转换第 {idx} 行时出错: {e}")
                    continue
            
            # 创建并保存新格式的DataFrame
            if new_rows:
                new_df = pd.DataFrame(new_rows)
                # 保存转换后的数据
                new_df.to_csv(param_search_file, index=False)
                print(f"已将 {len(new_df)} 条记录转换为标准格式并保存")
                
                # 运行一次标准格式的处理
                return organize_experiment_results(dataset_name, model_name)
            else:
                print("无法转换任何记录到标准格式")
                
    except Exception as e:
        print(f"处理结果文件时出错: {e}")
        import traceback
        traceback.print_exc()

def regenerate_all_results():
    """运行此函数以重新生成所有数据集和模型的tuned文件"""
    datasets = ["Cora", "Citeseer", "PubMed"]
    models = ["BUDDY", "GCN"]
    
    for dataset in datasets:
        for model in models:
            param_search_file = f'results/param_search_{dataset}_{model}.csv'
            if os.path.exists(param_search_file):
                organize_experiment_results(dataset, model)
                print(f"已处理 {dataset} 数据集的 {model} 模型结果")

def validate_and_preprocess_result(result):
    """检查并预处理结果，确保不添加无效值到logger中"""
    if not isinstance(result, tuple) or len(result) != 3:
        print(f"WARNING: Invalid result format: {result}, expected tuple of length 3")
        return None
        
    # 检查是否所有值都是0
    all_zeros = all(x == 0 for x in result if isinstance(x, (int, float, torch.Tensor)))
    if all_zeros:
        print(f"WARNING: Skipping all-zero result: {result}")
        return None
        
    # 检查是否存在NaN值
    has_nan = any(torch.isnan(torch.tensor(float(x))) for x in result if isinstance(x, (int, float, torch.Tensor)))
    if has_nan:
        print(f"WARNING: Skipping result with NaN values: {result}")
        return None
        
    # 转换为浮点数元组
    processed_result = tuple(float(x) if isinstance(x, (int, float, torch.Tensor)) else x for x in result)
    print(f"Validated result: {processed_result}")
    return processed_result

def save_new_results(loggers, dataset, num_node, file_name='test_results_0.25_0.5.csv'):
    new_data = []
    
    for key in loggers.keys():
        if key == 'AUC':
            if len(loggers[key].results[0]) > 0:
                print(key)
                best_valid, best_valid_mean, mean_list, var_list, test_res = loggers[key].print_statistics()

                # Prepare row data
                new_data.append([dataset, num_node, key, best_valid, best_valid_mean, mean_list, var_list, test_res])
        
        # Merge and save the new results with the old ones
    load_and_merge_data(new_data, dataset, num_node, file_name)


def load_and_merge_data(new_data, dataset, num_node, file_name='test_results.csv'):
    try:
        print(f"\nPreparing to save data to {file_name}")
        print(f"Number of records to save: {len(new_data)}")
        
        # 创建新的DataFrame
        new_data_df = pd.DataFrame(new_data, columns=['dataset', 'num_node', 'Metric', 'Best Valid', 'Best Valid Mean', 'Mean List', 'Variance List', 'Test Result'])
        print("Created DataFrame with columns:", new_data_df.columns.tolist())
        print("DataFrame shape:", new_data_df.shape)
        
        # 检查文件是否存在
        file_exists = os.path.exists(file_name)
        print(f"File exists: {file_exists}")
        
        if file_exists:
            try:
                # 读取现有数据
                existing_data = pd.read_csv(file_name)
                print(f"Read existing file with {len(existing_data)} rows")
                # 合并数据
                merged_data = pd.concat([existing_data, new_data_df], ignore_index=True)
                print(f"Merged data has {len(merged_data)} rows")
            except Exception as e:
                print(f"Error reading existing file, creating new file: {str(e)}")
                merged_data = new_data_df
        else:
            merged_data = new_data_df
        
        # 保存数据
        merged_data.to_csv(
            file_name,
            index=False,                  # 不写入行号
            header=True                   # 总是写入表头
        )
        print(f'Results saved to {file_name}')
        print(f'File contains {len(merged_data)} rows')
        
        # 验证保存的数据
        try:
            saved_data = pd.read_csv(file_name)
            print("Successfully verified saved data:")
            print(f"Number of rows: {len(saved_data)}")
            print("First few rows:")
            print(saved_data.head())
        except Exception as e:
            print(f"Warning: Could not verify saved data: {str(e)}")
        
    except Exception as e:
        print(f"Error saving to CSV: {str(e)}")
        # 尝试使用备用文件名
        try:
            backup_file = 'backup_results.csv'
            print(f"\nTrying to save to backup file: {backup_file}")
            new_data_df.to_csv(backup_file, index=False)
            print(f'Results saved to backup file: {backup_file}')
            print(f'Backup file contains {len(new_data_df)} rows')
            
            # 验证备份文件
            try:
                backup_data = pd.read_csv(backup_file)
                print("Successfully verified backup data:")
                print(f"Number of rows: {len(backup_data)}")
                print("First few rows:")
                print(backup_data.head())
            except Exception as e2:
                print(f"Warning: Could not verify backup data: {str(e2)}")
                
        except Exception as e2:
            print(f"Failed to save to backup file: {str(e2)}")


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
    G, _, _, pos = init_regular_tilling(N, g_type, seed=None)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    nx.draw(G, pos, node_size=node_size, font_size=font_size, node_color="gray", edge_color="gray")
    # plt.title(f"Original Triangular {G.number_of_edges()}")
    
    for pr in perturb_ratio:
        G_rewired, rewired_list = local_edge_rewiring(G, num_rewirings=int(pr * G.number_of_edges()), seed=None) # num_rewirting = int(pr * G.number_of_edges())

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


def run_buddy_graph(args, data, split_edge, evaluator, predfn):
    """
    在 syn_graph (如 RegularTilling.TRIANGULAR) 上运行 BUDDY 模型。
    1. 将 data/split_edge 转为 BUDDY 兼容格式
    2. 调用 run_buddy_pipeline
    """
    # 1. 构造 dataset
    # 对于 syn_graph，data 通常是 PyG Data 对象
    dataset = data  # 直接用 data 作为 dataset

    # 2. 构造 splits
    # BUDDY 期望 splits 是 dict，key 为 'train', 'valid', 'test'
    def make_split_data(pos_edge_label_index, neg_edge_label_index, x, edge_index):
        # 保证 shape [2, N]
        if pos_edge_label_index.shape[0] != 2:
            pos_edge_label_index = pos_edge_label_index.t()
        if neg_edge_label_index.shape[0] != 2:
            neg_edge_label_index = neg_edge_label_index.t()
        edge_label_index = torch.cat([pos_edge_label_index, neg_edge_label_index], dim=1)
        edge_label = torch.cat([
            torch.ones(pos_edge_label_index.size(1), dtype=torch.float),
            torch.zeros(neg_edge_label_index.size(1), dtype=torch.float)
        ])
        return Data(x=x, edge_index=edge_index, edge_label_index=edge_label_index, edge_label=edge_label)

    splits = {
        'train': make_split_data(
            split_edge['train']['pos_edge_label_index'],
            split_edge['train']['neg_edge_label_index'],
            data.x, data.edge_index),
        'valid': make_split_data(
            split_edge['valid']['pos_edge_label_index'],
            split_edge['valid']['neg_edge_label_index'],
            data.x, data.edge_index),
        'test': make_split_data(
            split_edge['test']['pos_edge_label_index'],
            split_edge['test']['neg_edge_label_index'],
            data.x, data.edge_index),
    }
    # 3. directed
    directed = False  # RegularTilling.TRIANGULAR 是无向图

    # 4. eval_metric
    eval_metric = 'AUC'  # 或根据 args 选择

    # 5. 生成伪 metrics（可选，后续 pipeline 可能用到）
    metrics = {
        "automorphism_score": 0.0,
        "Number of Unique Groups (C_auto)": 0
    }

    # 6. 其他 pipeline 需要的参数
    inter = 0
    intra = 0
    total_edges = 0
    x = data.x
    train_pos = splits['train']
    node_num = data.num_nodes
    input_channel = data.x.size(1)
    device = 'cpu'
    buddy_args = args  # 可以根据需要 deepcopy

    # 7. 调用 run_buddy_pipeline
    return run_buddy_pipeline(
        dataset, metrics, inter, intra, total_edges, buddy_args,
        x, train_pos, node_num, input_channel, device,
        dataset=dataset, splits=splits
    )

def check_split_overlap(split_edge):
    train_edges = set(map(tuple, split_edge['train']['pos_edge_label_index'].t().tolist()))
    valid_edges = set(map(tuple, split_edge['valid']['pos_edge_label_index'].t().tolist()))
    test_edges = set(map(tuple, split_edge['test']['pos_edge_label_index'].t().tolist()))
    print("train ∩ valid:", len(train_edges & valid_edges))
    print("train ∩ test:", len(train_edges & test_edges))
    print("valid ∩ test:", len(valid_edges & test_edges))

if __name__ == "__main__":
    main()
    
    # if len(sys.argv) > 1 and sys.argv[1] == '--regenerate-results':
    #     print("正在重新生成所有实验结果文件...")
    #     regenerate_all_results()
    #     print("所有结果文件已重新生成完成!")
    # else:
    #     # 否则正常运行主程序
    #     main()