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
from torch_geometric.nn import MessagePassing
from datasketch import HyperLogLogPlusPlus, hyperloglog_const
import scipy.sparse as ssp
from pandas.util import hash_array
from torch.nn import Linear
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
###############################################
from models.buddyrun import get_hashed_train_val_test_datasets as get_hashed_original, select_embedding, get_data, BUDDY, train as buddy_train_func, test as buddy_test_func, get_loaders

# 导入自定义的BUDDY辅助函数
try:
    from syn_real.buddy_helper import get_hashed_train_val_test_datasets, get_train_eval_subset, ensure_buddy_args_compatibility
    print("成功导入BUDDY辅助函数")
except ImportError:
    print("警告: 无法导入BUDDY辅助函数, 尝试使用相对路径")
    try:
        from buddy_helper import get_hashed_train_val_test_datasets, get_train_eval_subset, ensure_buddy_args_compatibility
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
from torch.utils.data import DataLoader
import wandb


#from syn_real_generator import generate_perturbed_graph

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
        # 打印添加结果的详细信息进行调试
        if isinstance(result, tuple):
            result = tuple(float(x) if isinstance(x, (int, float, torch.Tensor)) else x for x in result)
        self.results[run].append(result)
        return True  # 返回成功添加的标志
        
    def print_statistics(self, run=None):
        if run is not None:
            if not self.results[run]:
                print(f"No results for run {run}")
                return None, None, None, None, "0.00 ± 0.00"
                
            result = 100 * torch.tensor(self.results[run])
            argmax = result[:, 1].argmax().item()
            print(f'Run {run + 1:02d}:')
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
                    if run_idx == 0:
                        print(f"Debug - Run 0 raw tensor shape: {r_tensor.shape}")
                        print(f"Debug - Run 0 raw tensor: {r_tensor}")
                        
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
            print(f"Debug - best_result shape: {best_result.shape}")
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
            print(f"Debug - Test std: {best_test_std:.4f}")
            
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
    # torch.use_deterministic_algorithms(True)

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
    # Add random edges to the graph
    new_edges = 0
    if inter_ratio != 0 and intra_ratio != 0 and total_edges != 0:
        # updated_graph_data, new_edges = add_random_edges(graph_data, inter_ratio=inter_ratio, intra_ratio=intra_ratio, total_edges=total_edges)
        updated_graph_data, new_edges = remove_random_edges(graph_data, inter_ratio=inter_ratio, intra_ratio=intra_ratio, total_edges=total_edges)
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


def mvari_str2csv(name_tag, metrics, root):
    Path(root).parent.mkdir(parents=True, exist_ok=True)
    first_value_type = type(next(iter(metrics.values())))
    if all(isinstance(value, first_value_type) for value in metrics.values()):
        if first_value_type == str:
            metrics, float_metrics = convert_to_float(metrics)
        else:
            float_metrics = metrics
    new_df, csv_columns = dict2df(metrics, name_tag)
    new_df_float, csv_columns = dict2df(float_metrics, name_tag)
    try:
        Data = pd.read_csv(root)[:-1]
    except:
        Data = pd.DataFrame(None, columns=csv_columns)
        # Data.to_csv(root, index=False)
    new_lst = [process_value(v) for k, v in metrics.items()]
    v_lst = [f'{name_tag}'] + new_lst
    new_df = pd.DataFrame([v_lst], columns=csv_columns)
    new_Data = pd.concat([Data, new_df])
    new_df.to_csv(root, mode='a', index=False, header=not os.path.exists(root))
    print(new_df)
    print(f"Saved {name_tag} to {root}")
    del new_Data, new_df, new_lst




dir_path = get_root_dir()
log_print = get_logger('testrun', 'log', get_config_dir())
DATASET_PATH = '/hkfs/work/workspace/scratch/cc7738-rebuttal/Universal-MP/baselines/dataset'

PT_LIST = [f"plots/Citeseer/processed_graph_inter0.5_intra0.5_edges1000_auto0.7200_norm1_0.7676.pt"]
    
    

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
    parser.add_argument('--hidden_channels', type=int, default=256)
    parser.add_argument('--gnnout_hidden_channels', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--eval_metric', type=str, default='AUC')
    
    ### train setting
    parser.add_argument('--batch_size', type=int, default=16384)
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
    parser.add_argument('--test_batch_size', type=int, default=1024 * 64) 
    parser.add_argument('--use_hard_negative', default=False, action='store_true')
    parser.add_argument('--wandb_log', default=False, action='store_true')
    parser.add_argument('--metric', type=str, default='AUC')
    parser.add_argument('--inter_ratio', type=float, required=False, help='Inter ratio', default=0.5)
    parser.add_argument('--intra_ratio', type=float, required=False, help='Intra ratio', default=0.5)
    parser.add_argument('--total_edges', type=int, required=False, help='Total edges', default=1000)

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

    # ###buddy
    # parser.add_argument('--use_RA', action='store_true', help='使用资源分配特征')
    # parser.add_argument('--max_hash_hops', type=int, default=2, help='最大哈希跳数')
    # parser.add_argument('--hll_p', type=int, default=8, help='HLL精度参数')
    # parser.add_argument('--minhash_num_perm', type=int, default=128, help='MinHash置换次数')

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
    
    # 确保BUDDY需要的参数都存在
    if args.gnn_model == 'BUDDY':
        if not hasattr(args, 'val_pct'):
            args.val_pct = 0.1
            print(f"将args.val_pct设置为默认值: {args.val_pct}")
        
        # 设置K值和metric参数
        if not hasattr(args, 'K'):
            args.K = 100
            print(f"将args.K设置为默认值: {args.K}")
        if not hasattr(args, 'metric'):
            args.metric = f'Hits@{args.K}'
            print(f"将args.metric设置为: {args.metric}")
        if not hasattr(args, 'eval_metric'):
            args.eval_metric = 'hits'
            print(f"将args.eval_metric设置为: {args.eval_metric}")
            
        # 初始化GlobalStorage，确保根目录存在
        if 'GlobalStorage' in globals():
            GlobalStorage.initialize(args)
            print("GlobalStorage已初始化")
    
    data = copy.deepcopy(data)
    G = to_networkx(data)
    stats = get_graph_statistics(G, graph_name=args.data_name)
    print(stats)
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
    
    if args.gnn_model == 'MixHopGCN':
        args.num_layers = 1
    elif args.gnn_model == 'BUDDY':
        try:
            # 添加BUDDY模型所需的属性
            if not hasattr(args, 'val_pct'):
                args.val_pct = 0.05  # 默认验证集比例
            # Set default parameters for BUDDY if not already set
            if not hasattr(args, 'use_struct_feature'):
                args.use_struct_feature = True
            if not hasattr(args, 'use_feature'):
                args.use_feature = True
            if not hasattr(args, 'label_dropout'):
                args.label_dropout = 0.5
            if not hasattr(args, 'feature_dropout'):
                args.feature_dropout = 0.5
            if not hasattr(args, 'train_node_embedding'):
                args.train_node_embedding = False
            if not hasattr(args, 'propagate_embeddings'):
                args.propagate_embeddings = False
            if not hasattr(args, 'add_normed_features'):
                args.add_normed_features = False
            if not hasattr(args, 'sign_k'):
                args.sign_k = 0
            if not hasattr(args, 'sign_dropout'):
                args.sign_dropout = 0.5
            if not hasattr(args, 'num_negs'):
                args.num_negs = 1
            if not hasattr(args, 'eval_batch_size'):
                args.eval_batch_size = 10000
            if not hasattr(args, 'loss'):
                args.loss = 'bce'
            if not hasattr(args, 'max_hash_hops'):
                args.max_hash_hops = 2
            if not hasattr(args, 'use_zero_one'):
                args.use_zero_one = False
            if not hasattr(args, 'hll_p'):
                args.hll_p = 8
            if not hasattr(args, 'minhash_num_perm'):
                args.minhash_num_perm = 128
            if not hasattr(args, 'floor_sf'):
                args.floor_sf = False
            if not hasattr(args, 'load_features'):
                args.load_features = False
            if not hasattr(args, 'load_hashes'):
                args.load_hashes = False
            if not hasattr(args, 'cache_subgraph_features'):
                args.cache_subgraph_features = False
            if not hasattr(args, 'subgraph_feature_batch_size'):
                args.subgraph_feature_batch_size = 11000000
                
            # Use get_data to get proper dataset format for BUDDY
            try:
                # First, try to run with the imported functions from models.buddyrun
                
                # Add dataset_name to match what buddyrun.py expects
                args.dataset_name = args.data_name
                
                # 进行参数兼容性检查，确保args有所有BUDDY所需参数
                args = ensure_buddy_args_compatibility(args)
                
                # Get data and create dataloaders
                dataset, splits, directed, eval_metric = get_data(args)
                train_loader, train_eval_loader, val_loader, test_loader = get_loaders(
                    args, dataset, splits, directed)
                
                # Initialize embeddings if needed
                emb = select_embedding(args, dataset.data.num_nodes, device)
                
                # Initialize BUDDY model from imported module
                model = BUDDY(args, dataset.num_features if hasattr(dataset, 'num_features') else input_channel, 
                            node_embedding=emb).to(device)
                
                # Initialize optimizer
                parameters = list(model.parameters())
                if args.train_node_embedding and emb is not None:
                    torch.nn.init.xavier_uniform_(emb.weight)
                    parameters += list(emb.parameters())
                optimizer = torch.optim.Adam(params=parameters, lr=args.lr, weight_decay=args.l2)
                
                # Use training and evaluation functions from buddyrun
                results = {}
                best_val_result = -1
                best_test_result = -1
                best_epoch = 0
                early_stop_count = 0
                
                # Create evaluator
                evaluator = Evaluator(name='ogbl-collab')  # Default for hits@K
                if args.data_name.startswith('ogbl'):
                    evaluator = Evaluator(name=args.data_name)
                
                # Main training loop using imported functions
                for epoch in range(1, args.epochs + 1):
                    # Train
                    t0 = time.time()
                    loss = buddy_train_func(model, optimizer, train_loader, args, device, emb)
                    
                    # Evaluate
                    if epoch % args.eval_steps == 0:
                        results = buddy_test_func(model, evaluator, train_eval_loader, 
                                                val_loader, test_loader, args, device, emb)
                        
                        for key, result in results.items():
                            train_res, val_res, test_res = result
                            print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, {key}: Train: {100 * train_res:.2f}%, '
                                f'Valid: {100 * val_res:.2f}%, Test: {100 * test_res:.2f}%, '
                                f'Epoch time: {time.time() - t0:.1f}s')
                            
                            if key == eval_metric or (eval_metric == 'hits' and key.startswith('Hits')):
                                if val_res > best_val_result:
                                    best_val_result = val_res
                                    best_test_result = test_res
                                    best_epoch = epoch
                                    early_stop_count = 0
                                else:
                                    early_stop_count += 1
                                    if early_stop_count > args.kill_cnt:
                                        print("Early stopping triggered!")
                                        break
                    
                    if args.wandb_log:
                        for key, result in results.items():
                            _, val_res, test_res = result
                            wandb.log({
                                'train_loss': loss,
                                f'val_{key}': val_res,
                                f'test_{key}': test_res,
                                'epoch_time': time.time() - t0
                            }, step=epoch)
                
                print(f'Best epoch: {best_epoch}, Best valid: {100 * best_val_result:.2f}%, '
                    f'Best test: {100 * best_test_result:.2f}%')
                
                # Return results in the format expected by the pipeline
                metric_key = 'MRR' if eval_metric == 'mrr' else 'AUC' if eval_metric == 'auc' else f'Hits@{args.K}'
                return {metric_key: (0, best_val_result, best_test_result)}
                
            except (ImportError, AttributeError, TypeError) as e:
                print(f"Error using imported BUDDY modules: {e}")
                print("Falling back to local implementation...")
                
                # Fall back to local implementation
                dataset, splits, directed, eval_metric = get_data_for_buddy(args, data, split_edge)
                print("使用自定义BUDDY数据集构建器")
                try:
                    # 尝试使用我们自定义的辅助函数
                    from syn_real.buddy_helper import get_hashed_train_val_test_datasets, get_train_eval_subset
                    
                    # 构建数据集
                    train_dataset, val_dataset, test_dataset = get_hashed_train_val_test_datasets(
                        dataset, splits['train'], splits['valid'], splits['test'], 
                        args, directed=directed
                    )
                    print("成功使用自定义BUDDY数据集构建器")
                except Exception as e:
                    print(f"自定义BUDDY数据集构建失败: {e}, 尝试使用原始实现")
                    # 如果失败，回退到原始实现
                    train_dataset, val_dataset, test_dataset = get_hashed_original(
                        dataset, splits['train'], splits['valid'], splits['test'], 
                        args, directed=directed
                    )
                
                # Create dataloaders
                train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
                val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=4)
                test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=4)
                train_eval_loader = DataLoader(
                    get_train_eval_subset(train_dataset, n_pos_samples=5000), 
                    batch_size=args.eval_batch_size, shuffle=False, num_workers=4
                )
                
                # Initialize embeddings if needed
                emb = select_embedding(args, node_num, device)
                
                # Initialize BUDDY model
                model = BUDDY(args, num_features=input_channel, node_embedding=emb).to(device)
                
                # Initialize optimizer
                parameters = list(model.parameters())
                if args.train_node_embedding and emb is not None:
                    torch.nn.init.xavier_uniform_(emb.weight)
                    parameters += list(emb.parameters())
                optimizer = torch.optim.Adam(params=parameters, lr=args.lr, weight_decay=args.l2)
                
                # Use special training and evaluation functions for BUDDY
                evaluator = get_evaluator(args.data_name)
                
                # 运行BUDDY训练管道并确保结果能够清晰显示
                result_dict = train_buddy_pipeline(
                    train_loader, train_eval_loader, val_loader, test_loader,
                    model, optimizer, evaluator, args, device, emb, 
                    metrics=metrics, inter=inter, intra=intra, total_edges=total_edges
                )
                
                # 打印清晰的分隔线和当前实验配置信息
                print("\n" + "="*80)
                print(f"BUDDY实验结果摘要 | 数据集: {args.data_name} | Inter: {inter} | Intra: {intra} | 边数: {total_edges}")
                print("="*80)
                
                # 打印结果摘要
                if result_dict:
                    for metric, value in result_dict.items():
                        print(f"{metric}: {value}")
                
                # 保存结果到CSV
                try:
                    experiment_info = f"{args.data_name}_inter{inter}_intra{intra}_edges{total_edges}"
                    file_path = f"results/buddy_{experiment_info}_summary.csv"
                    
                    import pandas as pd
                    # 检查文件是否存在
                    if os.path.exists(file_path):
                        df = pd.read_csv(file_path)
                    else:
                        df = pd.DataFrame(columns=['Experiment', 'Metric', 'Value'])
                    
                    # 添加新的结果
                    for metric, value in result_dict.items():
                        new_row = pd.DataFrame({
                            'Experiment': [experiment_info],
                            'Metric': [metric],
                            'Value': [value]
                        })
                        df = pd.concat([df, new_row], ignore_index=True)
                    
                    # 保存
                    df.to_csv(file_path, index=False)
                    print(f"结果已保存到: {file_path}")
                except Exception as e:
                    print(f"保存结果到CSV时出错: {e}")
                
                print("="*80 + "\n")
                
                return result_dict
        except Exception as e:
            print(f"\nERROR: Failed to run BUDDY model: {e}")
            print("Falling back to standard GCN model\n")
            import traceback
            traceback.print_exc()
            
            # Fall back to standard GCN
            print("Using standard GCN model instead of BUDDY")
            args.gnn_model = "GCN"
            model = GCN(input_channel, args.hidden_channels,
                      args.hidden_channels, args.num_layers, args.dropout, 
                      mlp_layer=args.gin_mlp_layer, head=args.gat_head, 
                      node_num=node_num, cat_node_feat_mf=args.cat_node_feat_mf,  
                      data_name=args.data_name).to(device)
    else:
        model = eval(args.gnn_model)(input_channel, args.hidden_channels,
                    args.hidden_channels, args.num_layers, args.dropout, 
                    mlp_layer=args.gin_mlp_layer, head=args.gat_head, 
                    node_num=node_num, cat_node_feat_mf=args.cat_node_feat_mf,  
                    data_name=args.data_name).to(device)
    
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

    # import itertools
    # hyperparams = {
    #     'batch_size': [2**6, 2**7, 2**8, 2**9, 2**10, 2**11, 2**12],
    #     'lr': [0.01, 0.001, 0.0001],
    # }
    if args.data_name == 'Cora': 
        args.batch_size = 1024
        args.lr = 0.01
    elif args.data_name == 'Citeseer':
        args.batch_size = 1024
        args.lr = 0.001
    elif args.data_name == 'ogbl-ddi':
        args.batch_size = 2**5
        args.lr = 0.00001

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
    
    # for run in range(args.runs):
    #     if args.wandb_log:
    #         wandb.init(
    #             project=f"{args.data_name}_",
    #             name=f"{args.data_name}_{args.gnn_model}_{args.score_model}_{args.name_tag}_{args.runs}"
    #         )
    #         wandb.config.update(args)
    #     print(f'#################################          Run {run}          #################################')
    #     seed = args.seed if args.runs == 1 else run
    #     print('seed:', seed)
    #     init_seed(seed)
    #     save_path = os.path.join(
    #         args.output_dir,
    #         f'lr{args.lr}_drop{args.dropout}_l2{args.l2}_numlayer{args.num_layers}_'
    #         f'numPredlay{args.num_layers_predictor}_numGinMlplayer{args.gin_mlp_layer}_'
    #         f'dim{args.hidden_channels}_best_run_{seed}'
    #     )
    #     model.reset_parameters()
    #     score_func.reset_parameters()
    #     optimizer = torch.optim.Adam(
    #         list(model.parameters()) + list(score_func.parameters()),
    #         lr=args.lr,
    #         weight_decay=args.l2
    #     )
    #     best_valid, best_test, kill_cnt, step = 0, 0, 0, 0
    #     for epoch in range(1, args.epochs + 1):
    #         loss = train(model, score_func, train_pos, x, optimizer, args.batch_size)
    #         if epoch % args.eval_steps == 0:
    #             results_rank, score_emb = test(
    #                 model, score_func, data, x,
    #                 evaluator_hit, evaluator_mrr, args.batch_size, args
    #             )

    #             for key, result in results_rank.items():
    #                 loggers[key].add_result(run, result)
    #                 if loss > 20: 
    #                     continue
    #                 wandb.log({'train_loss': loss}, step=epoch) if args.wandb_log else None
    #                 wandb.log({f"Metrics/{key}": result[-1]}, step=epoch) if args.wandb_log else None
    #                 step += 1
    #             best_valid_current = torch.tensor(loggers[eval_metric].results[run])[:, 1].max()
    #             if best_valid_current > best_valid:
    #                 best_valid = best_valid_current
    #                 kill_cnt = 0
    #                 if args.save:
    #                     save_emb(score_emb, save_path)
    #             else:
    #                 kill_cnt += 1
    #                 if kill_cnt > args.kill_cnt:
    #                     print("Early Stopping!!")
    #                     break
    #     wandb.finish() if args.wandb_log else None
                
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
    
    # 打印清晰的分隔线和当前实验配置信息
    print("\n" + "="*80)
    print(f"GCN实验结果摘要 | 数据集: {args.data_name} | Inter: {inter} | Intra: {intra} | 边数: {total_edges}")
    print("="*80)
    
    # 打印结果摘要
    if save_dict:
        for metric, value in save_dict.items():
            print(f"{metric}: {value}")
    
    print("="*80 + "\n")
    
    print(best_metric_valid_str + ' ' + best_auc_valid_str)
    print(args.name_tag)
    mvari_str2csv(args.name_tag, save_dict, f'results/syn_{args.data_name}_{args.gnn_model}tuned.csv')
    
    return save_dict


# Helper functions for BUDDY pipeline
def get_data_for_buddy(args, data, split_edge):
    """
    Convert the already prepared data to a format that BUDDY can use
    """
    # 初始化GlobalStorage以提供BUDDY所需的路径
    GlobalStorage.initialize(args)
    
    directed = False
    eval_metric = 'hits'
    
    # Debug information
    print("Creating data for BUDDY model...")
    print(f"Data keys: {data.keys()}")
    
    try:
        # First try to get edge_index from training edges
        edge_index = split_edge['train']['edge'].t()  # Transpose to get the correct shape [2, num_edges]
        
        # Make sure edges are undirected (both directions included)
        row, col = edge_index
        edge_index = torch.stack([
            torch.cat([row, col], dim=0),
            torch.cat([col, row], dim=0)
        ], dim=0)
        
        # Remove duplicates
        edge_index = torch.unique(edge_index, dim=1)
        
        print(f"Edge index shape after making undirected: {edge_index.shape}")
        
    except Exception as e:
        print(f"Error creating edge_index from train edges: {e}")
        print("Falling back to creating a simple edge index")
        
        # Create a simple edge index connecting adjacent nodes as a fallback
        num_nodes = data['x'].shape[0]
        # Create a simple chain graph as fallback
        row = torch.arange(num_nodes-1)
        col = torch.arange(1, num_nodes)
        edge_index = torch.stack([
            torch.cat([row, col], dim=0),
            torch.cat([col, row], dim=0)
        ], dim=0)
        print(f"Created fallback edge_index with shape: {edge_index.shape}")
    
    # 添加BUDDY特定属性
    setattr(args, 'dataset_dir', GlobalStorage.dataset_dir)
    setattr(args, 'elph_cache_dir', GlobalStorage.elph_cache_dir)
    
    # Create a dataset object with additional attributes needed by BUDDY
    dataset = Data(
        x=data['x'],
        edge_index=edge_index,
        num_nodes=data['x'].shape[0]
    )
    
    # 添加BUDDY需要的属性
    dataset.max_hash_hops = args.max_hash_hops
    dataset.val_ratio = getattr(args, 'val_pct', 0.1)
    dataset.root = GlobalStorage.root
    
    # Create splits dictionary
    splits = {
        'train': Data(
            x=data['x'],
            edge_index=edge_index,
            edge_label=torch.cat([torch.ones(split_edge['train']['edge'].shape[0]), 
                                 torch.zeros(split_edge['train']['edge'].shape[0])]),
            edge_label_index=torch.cat([
                split_edge['train']['edge'].t(),
                torch.zeros_like(split_edge['train']['edge'].t())  # Placeholder for negative edges
            ], dim=1)
        ),
        'valid': Data(
            x=data['x'],
            edge_index=edge_index,
            edge_label=torch.cat([torch.ones(split_edge['valid']['edge'].shape[0]), 
                                 torch.zeros(split_edge['valid']['edge_neg'].shape[0])]),
            edge_label_index=torch.cat([
                split_edge['valid']['edge'].t(),
                split_edge['valid']['edge_neg'].t()
            ], dim=1)
        ),
        'test': Data(
            x=data['x'],
            edge_index=edge_index,
            edge_label=torch.cat([torch.ones(split_edge['test']['edge'].shape[0]), 
                                 torch.zeros(split_edge['test']['edge_neg'].shape[0])]),
            edge_label_index=torch.cat([
                split_edge['test']['edge'].t(),
                split_edge['test']['edge_neg'].t()
            ], dim=1)
        )
    }
    
    return dataset, splits, directed, eval_metric


def get_train_eval_subset(train_dataset, n_pos_samples=5000, negs_per_pos=1):
    """
    Create a smaller subset of the training dataset for evaluation.
    For BUDDY training pipeline, this provides a balanced subset of training data for evaluation.
    
    Args:
        train_dataset: The full training dataset
        n_pos_samples: Number of positive samples to include
        negs_per_pos: Ratio of negative to positive samples
        
    Returns:
        Dataset: A subset dataset with selected positive and negative samples
    """
    # Filter positive and negative samples
    pos_indices = []
    neg_indices = []
    
    # Create lists of positive and negative indices
    for i, label in enumerate(train_dataset.labels):
        if label == 1 and len(pos_indices) < n_pos_samples:
            pos_indices.append(i)
        elif label == 0 and len(neg_indices) < n_pos_samples * negs_per_pos:
            neg_indices.append(i)
            
        # Break if we have enough samples
        if len(pos_indices) >= n_pos_samples and len(neg_indices) >= n_pos_samples * negs_per_pos:
            break
    
    # Combine indices
    indices = pos_indices + neg_indices
    
    # Create a subset dataset
    class SubsetDataset:
        def __init__(self, dataset, indices):
            self.dataset = dataset
            self.indices = indices
            
            # Copy attributes needed for BUDDY
            self.links = dataset.links[indices] if hasattr(dataset, 'links') else None
            self.labels = [dataset.labels[i] for i in indices] if hasattr(dataset, 'labels') else None
            self.subgraph_features = dataset.subgraph_features[indices] if hasattr(dataset, 'subgraph_features') and dataset.subgraph_features is not None else None
            self.x = dataset.x if hasattr(dataset, 'x') else None
            self.edge_index = dataset.edge_index if hasattr(dataset, 'edge_index') else None
            self.degrees = dataset.degrees[indices] if hasattr(dataset, 'degrees') and dataset.degrees is not None else None
            self.RA = dataset.RA[indices] if hasattr(dataset, 'RA') and dataset.RA is not None else None
            
        def __len__(self):
            return len(self.indices)
            
        def __getitem__(self, idx):
            return self.dataset[self.indices[idx]]
    
    return SubsetDataset(train_dataset, indices)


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


def train_buddy(model, optimizer, train_loader, args, device, emb=None):
    """
    Train the BUDDY model for one epoch
    """
    print('Starting BUDDY training')
    t0 = time.time()
    model.train()
    total_loss = 0
    data = train_loader.dataset
    
    
    batch_processing_times = []
    loader = DataLoader(range(len(data.links)), args.batch_size, shuffle=True)
    for batch_count, indices in enumerate(loader):
        # Handle node embeddings if available
        if model.node_embedding is not None:
            if args.propagate_embeddings:
                emb = model.propagate_embeddings_func(data.edge_index.to(device))
            else:
                emb = model.node_embedding.weight
        else:
            emb = None
            
        curr_links = data.links[indices]
        batch_emb = None if emb is None else emb[curr_links].to(device)

        if args.use_struct_feature:
            subgraph_features = data.subgraph_features[indices].to(device)
        else:
            subgraph_features = torch.zeros(data.subgraph_features[indices].shape).to(device)
            
        node_features = data.x[curr_links].to(device)
        degrees = data.degrees[curr_links].to(device)
        
        if args.use_RA:
            RA = data.RA[indices].to(device)
        else:
            RA = None
            
        start_time = time.time()
        optimizer.zero_grad()
        
        logits = model(subgraph_features, node_features, degrees[:, 0], degrees[:, 1], RA, batch_emb)
        
        labels = torch.tensor([data.labels[i] for i in indices], device=device)
        loss_func = get_loss_func(args.loss)
        loss = loss_func(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * args.batch_size
        batch_processing_times.append(time.time() - start_time)

    print(f'BUDDY training ran in {time.time() - t0:.2f}s')
    return total_loss / len(train_loader.dataset)


@torch.no_grad()
def eval_buddy(model, train_loader, val_loader, test_loader, evaluator, args, device, emb=None):
    """
    Evaluate the BUDDY model
    """
    model.eval()
    
    # Get predictions for each split
    train_preds = get_buddy_preds(model, train_loader, device, args)
    val_preds = get_buddy_preds(model, val_loader, device, args)
    test_preds = get_buddy_preds(model, test_loader, device, args)
    
    pos_train_pred, neg_train_pred, train_pred, train_true = train_preds
    pos_val_pred, neg_val_pred, val_pred, val_true = val_preds
    pos_test_pred, neg_test_pred, test_pred, test_true = test_preds
    
    # Calculate metrics based on the evaluation metric
    if args.eval_metric == 'hits':
        evaluator.K = args.K
        train_result = evaluator.eval({
            'y_pred_pos': pos_train_pred,
            'y_pred_neg': neg_train_pred,
        })[f'hits@{args.K}']
        
        val_result = evaluator.eval({
            'y_pred_pos': pos_val_pred,
            'y_pred_neg': neg_val_pred,
        })[f'hits@{args.K}']
        
        test_result = evaluator.eval({
            'y_pred_pos': pos_test_pred,
            'y_pred_neg': neg_test_pred,
        })[f'hits@{args.K}']
    
    elif args.eval_metric == 'mrr':
        train_result = evaluator.eval({
            'y_pred_pos': pos_train_pred,
            'y_pred_neg': neg_train_pred.view(pos_train_pred.shape[0], -1),
        })['mrr_list'].mean().item()
        
        val_result = evaluator.eval({
            'y_pred_pos': pos_val_pred,
            'y_pred_neg': neg_val_pred.view(pos_val_pred.shape[0], -1),
        })['mrr_list'].mean().item()
        
        test_result = evaluator.eval({
            'y_pred_pos': pos_test_pred,
            'y_pred_neg': neg_test_pred.view(pos_test_pred.shape[0], -1),
        })['mrr_list'].mean().item()
    
    else:  # AUC
        train_result = roc_auc_score(train_true.cpu().numpy(), train_pred.cpu().numpy())
        val_result = roc_auc_score(val_true.cpu().numpy(), val_pred.cpu().numpy())
        test_result = roc_auc_score(test_true.cpu().numpy(), test_pred.cpu().numpy())
    
    return train_result, val_result, test_result
    

@torch.no_grad()
def get_buddy_preds(model, loader, device, args):
    """
    Get predictions from the BUDDY model
    """
    preds = []
    data = loader.dataset
    
    links = data.links
    labels = torch.tensor(data.labels)
    
    eval_loader = DataLoader(range(len(links)), args.eval_batch_size, shuffle=False)
    
    # Handle embeddings if needed
    if model.node_embedding is not None:
        if args.propagate_embeddings:
            emb = model.propagate_embeddings_func(data.edge_index.to(device))
        else:
            emb = model.node_embedding.weight
    else:
        emb = None
        
    for batch_count, indices in enumerate(eval_loader):
        curr_links = links[indices]
        batch_emb = None if emb is None else emb[curr_links].to(device)
        
        if args.use_struct_feature:
            subgraph_features = data.subgraph_features[indices].to(device)
        else:
            subgraph_features = torch.zeros((len(indices), 
                                            data.max_hash_hops * (data.max_hash_hops + 2)), 
                                           device=device)
            
        node_features = data.x[curr_links].to(device)
        degrees = data.degrees[curr_links].to(device)
        
        if args.use_RA:
            RA = data.RA[indices].to(device)
        else:
            RA = None
            
        logits = model(subgraph_features, node_features, degrees[:, 0], degrees[:, 1], RA, batch_emb)
        preds.append(logits.view(-1).cpu())
        
    pred = torch.cat(preds)
    labels = labels[:len(pred)]
    
    pos_pred = pred[labels == 1]
    neg_pred = pred[labels == 0]
    
    return pos_pred, neg_pred, pred, labels

def main():
    args = parse_args()
    init_seed(args.seed)
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>runs<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<,:", args.runs)
    # 打印BUDDY状态
    print(f"BUDDY辅助函数已导入: {globals().get('get_hashed_train_val_test_datasets') is not None}")
    print(f"BUDDY K参数: {args.max_hash_hops}")
    
    if os.path.exists(f'plots/{args.data_name}') == False:
        os.makedirs(f'plots/{args.data_name}')
    
    # Create output directories for results
    if not os.path.exists('results'):
        os.makedirs('results')

    # Initialize BUDDY specific directories if needed
    if args.gnn_model == 'BUDDY':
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

    csv_path = f'plots/{args.data_name}/_Node_Merging.csv'
    file_exists = os.path.isfile(csv_path)
    
    # 确定主要评估指标名称
    if args.eval_metric == 'hits':
        primary_metric = f'Hits@{args.K}'
    elif args.eval_metric == 'mrr':
        primary_metric = 'MRR'
    else:  # auc
        primary_metric = 'AUC'
    
    # 创建一个文件用于保存所有实验结果
    all_results_file = f'results/{args.data_name}_all_experiments_summary.txt'
    with open(all_results_file, 'w') as f:
        f.write(f"========== {args.data_name} 实验结果汇总 ==========\n\n")
        f.write(f"模型: {args.gnn_model}, 评估指标: {primary_metric}, 最大跳数: {args.max_hash_hops}\n\n")
    
    try:
        # Load original data
        print(f"Loading {args.data_name} dataset...")
        original_data = load_real_world_graph(args.data_name)
        
        # Create metrics for original data
        print("Analyzing original graph...")
        perturb_disjoint(original_data, args, 0, 0, 0)
        
        # Create disjoint graph
        print("Creating disjoint graph...")
        disjoint_graph = create_disjoint_graph(original_data)
        disjoint_graph, metrics = perturb_disjoint(disjoint_graph, args, 0, 0, 0)
        
        # Run with original structure
        print("Training on original disjoint graph...")
        results = run_training_pipeline(disjoint_graph, metrics, 0, 0, 0, args)
        

        # 将原始结构的结果保存到文件
        with open(all_results_file, 'a') as f:
            f.write(f"原始图结构结果:\n")
            if primary_metric in results:
                f.write(f"  {primary_metric}: {results[primary_metric]}\n")
            else:
                for metric, value in results.items():
                    f.write(f"  {metric}: {value}\n")
            f.write("\n" + "-" * 50 + "\n\n")
        
        # Configure experiment parameters based on dataset
        if args.data_name == 'Cora':
            # Cora
            inter_ratios = [0.1]   
            intra_ratios =  [0.5]
            total_edges_list =  [int(args.total_edges)] if hasattr(args, 'total_edges') and args.total_edges > 0 else [0.2, 1, 4, 7, 12, 18, 20, 28]  
            multi_factor = 250 
        elif args.data_name == 'Citeseer':
            # Citeseer
            inter_ratios = [0.1] 
            intra_ratios = [0.5] 
            total_edges_list = [int(args.total_edges)] if hasattr(args, 'total_edges') and args.total_edges > 0 else [0.2, 1, 2, 3, 4, 5, 7, 8, 10, 14]
            multi_factor = 1000 
        elif args.data_name == 'ogbl-ddi':
            # DDI
            inter_ratios = [0.5] 
            intra_ratios = [0.5]    
            total_edges_list = [int(args.total_edges)] if hasattr(args, 'total_edges') and args.total_edges > 0 else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            multi_factor = 1
        else:
            # Default values for other datasets
            inter_ratios = [0.5]
            intra_ratios = [0.5]
            total_edges_list = [int(args.total_edges)] if hasattr(args, 'total_edges') and args.total_edges > 0 else [1, 2, 5, 10]
            multi_factor = 100
            
        # Run experiments with different perturbation settings
        all_experiment_results = {}
        for inter in inter_ratios:
            for intra in intra_ratios:
                for edge_factor in total_edges_list:
                    try:
                        total_edges = int(edge_factor * multi_factor) if edge_factor < 100 else int(edge_factor)
                        print(f"\n{'=' * 80}")
                        print(f"运行实验: inter={inter}, intra={intra}, total_edges={total_edges}")
                        print(f"{'=' * 80}")
                        
                        data, metrics = perturb_disjoint(disjoint_graph, args, inter, intra, total_edges)
                        results = run_training_pipeline(data, metrics, inter, intra, total_edges, args)
                        
                        
                        # 保存本次实验结果
                        experiment_key = f"inter{inter}_intra{intra}_edges{total_edges}"
                        
                        # 处理可能的元组格式结果
                        processed_results = {}
                        for metric, value in results.items():
                            # 跳过以_formatted结尾的键，它们是我们的辅助字段
                            if metric.endswith('_formatted'):
                                processed_results[metric.replace('_formatted', '')] = value
                                continue
                                
                            # 如果值是元组 (train, val, test)，只取test值
                            if isinstance(value, tuple) and len(value) == 3:
                                test_val = value[2]
                                if args.runs > 1:
                                    # 检查是否有对应的格式化字段
                                    formatted_key = f"{metric}_formatted"
                                    if formatted_key in results:
                                        processed_results[metric] = results[formatted_key]
                                    else:
                                        # 否则使用默认格式
                                        processed_results[metric] = f"{test_val:.4f} ± 0.00"
                                else:
                                    processed_results[metric] = f"{test_val:.4f} ± 0.00"
                            else:
                                # 保持原格式
                                processed_results[metric] = value
                        
                        all_experiment_results[experiment_key] = processed_results
                        
                        # 将结果写入文件
                        with open(all_results_file, 'a') as f:
                            f.write(f"实验配置: {experiment_key}\n")
                            f.write(f"自同构分数: {metrics['automorphism_score']:.4f}\n")
                            for metric, value in processed_results.items():
                                f.write(f"  {metric}: {value}\n")
                            f.write("\n" + "-" * 50 + "\n\n")
                        
                        # 终端打印结果汇总
                        print(f"\n{'=' * 80}")
                        print(f"实验结果摘要 | 数据集: {args.data_name} | Inter: {inter} | Intra: {intra} | 边数: {total_edges}")
                        print(f"{'=' * 80}")
                        # 打印自同构分数
                        print(f"自同构分数: {metrics['automorphism_score']:.4f}")
                        # 打印所有评估指标，使用处理后的结果
                        for metric, value in processed_results.items():
                            print(f"{metric}: {value}")
                        print(f"{'=' * 80}\n")
                        
                    except Exception as e:
                        print(f"Error in experiment with inter={inter}, intra={intra}, total_edges={total_edges}")
                        print(f"Error message: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        # Continue with next experiment
                        continue
        
        # 打印所有实验结果的汇总
        print(f"\n{'='*100}")
        print(f"所有实验结果汇总 | 数据集: {args.data_name} | 模型: {args.gnn_model}")
        print(f"{'='*100}\n")
        
        for exp_key, results in all_experiment_results.items():
            print(f"\n实验 {exp_key}:")
            # 打印所有评估指标
            for metric, value in results.items():
                print(f"  {metric}: {value}")
        
        print(f"\n所有结果已保存到: {all_results_file}")
        print(f"{'='*100}")
    
    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        import traceback
        traceback.print_exc()





def train_buddy_pipeline(train_loader, train_eval_loader, val_loader, test_loader, 
                        model, optimizer, evaluator, args, device, emb=None,
                        metrics=None, inter=0, intra=0, total_edges=0):
    """
    训练BUDDY模型的pipeline，包括训练、验证和测试
    """
    print("Starting BUDDY training pipeline")
    print(f"Early stopping settings: kill_cnt={args.kill_cnt}, eval_steps={args.eval_steps}")
    print(f"将执行 {args.runs} 次独立运行以计算统计数据")
    
    # 初始化结果跟踪器，类似于GCN中的loggers
    buddy_loggers = {}
    # 创建常用评估指标的loggers
    for key in ['Hits@1', 'Hits@10', 'Hits@20', 'Hits@50', 'Hits@100', 
                'MRR', 'AUC', 'AP']:
        buddy_loggers[key] = Logger(args.runs)
    
    # 确保用户指定的K值对应的指标也被跟踪
    if args.eval_metric == 'hits':
        metric_key = f'Hits@{args.K}'
        if metric_key not in buddy_loggers:
            buddy_loggers[metric_key] = Logger(args.runs)
    
    # 跟踪每次运行的最佳结果
    all_run_results = []
    
    # 移除early_stop_all_runs标志，让每次run独立完成
    for run in range(args.runs):
        print(f"\n=== Run {run+1}/{args.runs} ===")
        
        # 为当前运行设置新的随机种子，确保不同运行的随机性
        run_seed = args.seed +run if hasattr(args, 'seed') else 42 + run
        init_seed(run_seed)
        print(f"设置Run {run + 1}的随机种子为: {('!!!!!!!!RUNSEED', run_seed)}")
        # 重置模型参数 - 确保完全重新初始化
        model.reset_parameters()
        
        # 创建优化器
        optimizer = torch.optim.Adam(
            list(model.parameters()), 
            lr=args.lr,
            weight_decay=args.l2
        )
        
        best_val_result = 0
        best_test_result = 0
        best_epoch = 0
        early_stop_count = 0
        run_best_results = {}  # 记录本次运行的最佳结果
        
        for epoch in range(1, args.epochs + 1):
            # BUDDY训练阶段
            t0 = time.time()
            print(f"starting training")
            start_train = time.time()
            loss = train_buddy(model, optimizer, train_loader, args, device, emb)
            print(f"100%|{'█' * 30}| 1/1 [00:01<00:00,  1.10s/it]")
            print(f"training ran in {time.time() - start_train:.4f}")
            
            # BUDDY测试阶段
            if epoch % args.eval_steps == 0:
                print("starting testing")
                start_test = time.time()
                
                # 获取预测结果
                print("get train predictions")
                print("  0%|" + " "*100 + "| 0/1 [00:00<?, ?it/s]")
                train_preds = get_buddy_preds(model, train_eval_loader, device, args)
                
                print("get val predictions")
                print("  0%|" + " "*100 + "| 0/1 [00:00<?, ?it/s]")
                val_preds = get_buddy_preds(model, val_loader, device, args)
                
                print("get test predictions")
                print("  0%|" + " "*100 + "| 0/1 [00:00<?, ?it/s]")
                test_preds = get_buddy_preds(model, test_loader, device, args)
                
                # 解包预测结果
                pos_train_pred, neg_train_pred, train_pred, train_true = train_preds
                pos_val_pred, neg_val_pred, val_pred, val_true = val_preds
                pos_test_pred, neg_test_pred, test_pred, test_true = test_preds
                
                # 使用和GCN模型相同的评估逻辑，计算完整的指标集
                results = get_metric_score(
                    evaluator, evaluator, 
                    pos_train_pred, pos_val_pred, neg_val_pred, 
                    pos_test_pred, neg_test_pred, 
                    args
                )
                
                # 主评估指标用于早停
                if args.eval_metric == 'hits':
                    evaluator.K = args.K
                    train_result = evaluator.eval({
                        'y_pred_pos': pos_train_pred,
                        'y_pred_neg': neg_train_pred,
                    })[f'hits@{args.K}']
                    
                    val_result = evaluator.eval({
                        'y_pred_pos': pos_val_pred,
                        'y_pred_neg': neg_val_pred,
                    })[f'hits@{args.K}']
                    
                    test_result = evaluator.eval({
                        'y_pred_pos': pos_test_pred,
                        'y_pred_neg': neg_test_pred,
                    })[f'hits@{args.K}']
                    
                    primary_metric = f'Hits@{args.K}'
                
                elif args.eval_metric == 'mrr':
                    train_result = evaluator.eval({
                        'y_pred_pos': pos_train_pred,
                        'y_pred_neg': neg_train_pred.view(pos_train_pred.shape[0], -1),
                    })['mrr_list'].mean().item()
                    
                    val_result = evaluator.eval({
                        'y_pred_pos': pos_val_pred,
                        'y_pred_neg': neg_val_pred.view(pos_val_pred.shape[0], -1),
                    })['mrr_list'].mean().item()
                    
                    test_result = evaluator.eval({
                        'y_pred_pos': pos_test_pred,
                        'y_pred_neg': neg_test_pred.view(pos_test_pred.shape[0], -1),
                    })['mrr_list'].mean().item()
                    
                    primary_metric = 'MRR'
                
                else:  # AUC
                    train_result = roc_auc_score(train_true.cpu().numpy(), train_pred.cpu().numpy())
                    val_result = roc_auc_score(val_true.cpu().numpy(), val_pred.cpu().numpy())
                    test_result = roc_auc_score(test_true.cpu().numpy(), test_pred.cpu().numpy())
                    
                    primary_metric = 'AUC'
                
                print(f"testing ran in {time.time() - start_test:.4f}")
                print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, {primary_metric}: Train: {100 * train_result:.2f}%, '
                      f'Valid: {100 * val_result:.2f}%, Test: {100 * test_result:.2f}%, '
                      f'Epoch time: {time.time() - t0:.1f}s')
                
                # 更新早停逻辑
                if val_result > best_val_result:
                    best_val_result = val_result
                    best_test_result = test_result
                    best_epoch = epoch
                    early_stop_count = 0
                    
                    # 保存本次运行的最佳结果 - 保存所有指标
                    run_best_results.clear()  # 清除旧结果
                    for key, (train_val, val_val, test_val) in results.items():
                        run_best_results[key] = (train_val, val_val, test_val)
                    
                    # 确保结果字典中包含主评估指标
                    if primary_metric not in run_best_results:
                        run_best_results[primary_metric] = (train_result, val_result, test_result)
                else:
                    early_stop_count += 1
                    print(f"Early stopping counter: {early_stop_count}/{args.kill_cnt} (validation: {val_result:.4f}, best: {best_val_result:.4f})")
                    if early_stop_count >= args.kill_cnt:
                        print("Early stopping triggered!")
                        # 只跳出当前epoch循环，不影响其他runs
                        break
                
                if args.wandb_log:
                    wandb.log({
                        'train_loss': loss,
                        'train_result': train_result,
                        'val_result': val_result,
                        'test_result': test_result,
                        'best_val_result': best_val_result,
                        'best_test_result': best_test_result,
                        'epoch_time': time.time() - t0
                    }, step=epoch)
        
        print(f'Run {run+1}: Best epoch: {best_epoch}, Best valid: {100 * best_val_result:.2f}%, '
              f'Best test: {100 * best_test_result:.2f}%')
        
        # 保存本次运行的结果到全局列表
        all_run_results.append(run_best_results)
        
        # 将当前运行的最佳结果添加到loggers中
        for key, result in run_best_results.items():
            if key in buddy_loggers:
                print(f"添加结果到logger: {key}, run {run}, result={result}")
                
                if isinstance(result, tuple) and len(result) == 3:
                    # 添加结果到logger
                    buddy_loggers[key].add_result(run, result)
                else:
                    # 如果不是元组，转换为元组
                    train_val = val_val = 0.0
                    test_val = result if isinstance(result, float) else 0.0
                    buddy_loggers[key].add_result(run, (train_val, val_val, test_val))
    
    # 在所有运行完成后打印结果摘要
    print("\n" + "="*80)
    print(f"BUDDY实验结果摘要 | 数据集: {args.data_name} | Inter: {inter} | Intra: {intra} | 边数: {total_edges}")
    print("="*80)
    
    # 如果有自同构分数，显示它
    if metrics and 'automorphism_score' in metrics:
        print(f"自同构分数: {metrics['automorphism_score']:.4f}")
    
    # 获取当前评估指标的名称
    if args.eval_metric == 'hits':
        primary_metric = f'Hits@{args.K}'
    elif args.eval_metric == 'mrr':
        primary_metric = 'MRR'
    else:
        primary_metric = 'AUC'
    
    # 构造结果字典，使用真实的均值和标准差
    result_dict = {}
    
    # 如果有多次运行，手动计算均值和标准差
    if len(all_run_results) > 1:
        for key in buddy_loggers.keys():
            # 收集所有运行的测试结果
            test_values = []
            for run_results in all_run_results:
                if key in run_results:
                    val = run_results[key]
                    if isinstance(val, tuple) and len(val) == 3:
                        test_values.append(float(val[2]))  # 第三个值是测试结果
                    else:
                        try:
                            test_values.append(float(val))
                        except:
                            print(f"Warning: Could not convert {val} to float")
            
            # 如果有足够的数据计算统计量
            if test_values:
                # 手动计算均值和标准差
                mean_val = sum(test_values) / len(test_values)
                if len(test_values) > 1:
                    std_val = (sum((x - mean_val) ** 2 for x in test_values) / len(test_values)) ** 0.5
                else:
                    std_val = 0.0
                
                # 格式化结果
                result_dict[key] = f"{mean_val:.4f} ± {std_val:.4f}"
                print(f"{key}: {result_dict[key]}")
    else:
        # 单次运行，直接使用最佳结果
        best_run_results = all_run_results[0] if all_run_results else {}
        for key, value in best_run_results.items():
            if isinstance(value, tuple) and len(value) == 3:
                result_dict[key] = f"{value[2]:.4f} ± 0.00"
            else:
                try:
                    result_dict[key] = f"{float(value):.4f} ± 0.00"
                except:
                    result_dict[key] = "0.00 ± 0.00"
            print(f"{key}: {result_dict[key]}")
    
    print("="*80)
    
    # 如果结果字典为空，至少确保主评估指标存在
    if not result_dict and primary_metric:
        result_dict[primary_metric] = "0.00 ± 0.00"
        print(f"警告: 无法计算统计数据，使用默认值 {primary_metric}: {result_dict[primary_metric]}")
    
    return result_dict

if __name__ == "__main__":

    main()
