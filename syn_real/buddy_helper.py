import os
import torch
import torch.nn.functional as F
from torch_sparse import SparseTensor, coalesce
from torch_geometric.utils import to_undirected, add_self_loops
from torch.utils.data import DataLoader
from torch_geometric.data import Data, Dataset
import time
import numpy as np
from pandas.util import hash_array
from torch_geometric.nn import MessagePassing
from datasketch import HyperLogLogPlusPlus, hyperloglog_const
import scipy.sparse as ssp

# 确保参数兼容性的辅助函数
def ensure_buddy_seal_args_compatibility(args):
    """
    确保args对象包含BUDDY模型所需的所有参数
    如果缺少必要参数，则设置为默认值
    """
    # BUDDY基础参数
    if not hasattr(args, 'test_pct'):
        print("args对象缺少test_pct参数，设置为默认值0.15")
        setattr(args, 'test_pct', 0.15)
    
    if not hasattr(args, 'model'):
        print("args对象缺少model参数，设置为默认值'BUDDY'")
        setattr(args, 'model', 'BUDDY')
    
    if not hasattr(args, 'dataset_name'):
        # 尝试从data_name获取，这是syn_command1.py中使用的参数
        if hasattr(args, 'data_name'):
            setattr(args, 'dataset_name', args.data_name)
        else:
            print("args对象缺少dataset_name参数，设置为默认值'Cora'")
            setattr(args, 'dataset_name', 'Cora')
    
    # 模型结构参数
    if not hasattr(args, 'hidden_channels'):
        print("args对象缺少hidden_channels参数，设置为默认值128")
        setattr(args, 'hidden_channels', 128)
    
    # Dropout参数
    if not hasattr(args, 'label_dropout'):
        setattr(args, 'label_dropout', 0.5)
    
    if not hasattr(args, 'feature_dropout'):
        setattr(args, 'feature_dropout', 0.5)
    
    if not hasattr(args, 'dropout'):
        setattr(args, 'dropout', 0.5)
    
    # SIGN特征传播参数
    if not hasattr(args, 'sign_k'):
        setattr(args, 'sign_k', 0)
    
    if not hasattr(args, 'sign_dropout'):
        setattr(args, 'sign_dropout', 0.5)
    
    # 嵌入相关参数
    if not hasattr(args, 'train_node_embedding'):
        setattr(args, 'train_node_embedding', False)
    
    if not hasattr(args, 'propagate_embeddings'):
        setattr(args, 'propagate_embeddings', False)
    
    if not hasattr(args, 'pretrained_node_embedding'):
        setattr(args, 'pretrained_node_embedding', None)
    
    # 子图特征参数
    if not hasattr(args, 'subgraph_feature_batch_size'):
        setattr(args, 'subgraph_feature_batch_size', 100000)
    
    if not hasattr(args, 'floor_sf'):
        setattr(args, 'floor_sf', False)
    
    if not hasattr(args, 'use_zero_one'):
        setattr(args, 'use_zero_one', False)
    
    if not hasattr(args, 'add_normed_features'):
        setattr(args, 'add_normed_features', False)
    
    # 使用特征参数
    if not hasattr(args, 'use_feature'):
        setattr(args, 'use_feature', True)
    
    if not hasattr(args, 'use_struct_feature'):
        setattr(args, 'use_struct_feature', True)
    
    if not hasattr(args, 'use_RA'):
        setattr(args, 'use_RA', False)
    
    if not hasattr(args, 'use_edge_weight'):
        setattr(args, 'use_edge_weight', False)
    
    # 训练参数
    if not hasattr(args, 'loss'):
        setattr(args, 'loss', 'bce')
    
    if not hasattr(args, 'num_negs'):
        setattr(args, 'num_negs', 1)
    
    if not hasattr(args, 'eval_batch_size'):
        setattr(args, 'eval_batch_size', 10000)
    
    if not hasattr(args, 'num_workers'):
        setattr(args, 'num_workers', 4)
    
    if not hasattr(args, 'weight_decay'):
        setattr(args, 'weight_decay', 0.0)
    
    if not hasattr(args, 'epochs'):
        setattr(args, 'epochs', 100)
    
    if not hasattr(args, 'eval_steps'):
        setattr(args, 'eval_steps', 1)
    
    # SEAL/动态训练参数
    if not hasattr(args, 'dynamic_train'):
        setattr(args, 'dynamic_train', False)
    
    if not hasattr(args, 'dynamic_val'):
        setattr(args, 'dynamic_val', False)
    
    if not hasattr(args, 'dynamic_test'):
        setattr(args, 'dynamic_test', False)
    
    if not hasattr(args, 'node_label'):
        setattr(args, 'node_label', 'drnl')
    
    if not hasattr(args, 'ratio_per_hop'):
        setattr(args, 'ratio_per_hop', 1.0)
    
    if not hasattr(args, 'max_nodes_per_hop'):
        setattr(args, 'max_nodes_per_hop', None)
    
    if not hasattr(args, 'num_hops'):
        setattr(args, 'num_hops', 1)
    
    if not hasattr(args, 'max_dist'):
        setattr(args, 'max_dist', 4)
    
    if not hasattr(args, 'max_z'):
        setattr(args, 'max_z', 1000)
    
    # 样本相关参数
    if not hasattr(args, 'train_samples'):
        setattr(args, 'train_samples', float('inf'))
    
    if not hasattr(args, 'val_samples'):
        setattr(args, 'val_samples', float('inf'))
    
    if not hasattr(args, 'test_samples'):
        setattr(args, 'test_samples', float('inf'))
    
    if not hasattr(args, 'K'):
        setattr(args, 'K', 20)  # 用于Hits@K评估
    
    if not hasattr(args, 'eval_metric'):
        setattr(args, 'eval_metric', 'hits')
    
    # 缓存相关参数
    if not hasattr(args, 'load_features'):
        setattr(args, 'load_features', False)
    
    if not hasattr(args, 'load_hashes'):
        setattr(args, 'load_hashes', False)
    
    # wandb相关参数
    if not hasattr(args, 'wandb'):
        setattr(args, 'wandb', False)
    
    if not hasattr(args, 'log_features'):
        setattr(args, 'log_features', False)
    
    if not hasattr(args, 'wandb_watch_grad'):
        setattr(args, 'wandb_watch_grad', False)
    
    if not hasattr(args, 'wandb_track_grad_flow'):
        setattr(args, 'wandb_track_grad_flow', False)
    
    if not hasattr(args, 'wandb_log_freq'):
        setattr(args, 'wandb_log_freq', 1)
    
    # 其他可能缺少的参数
    if not hasattr(args, 'year'):
        setattr(args, 'year', 0)
    
    if not hasattr(args, 'use_wandb_offline'):
        setattr(args, 'use_wandb_offline', False)
    
    if not hasattr(args, 'data_appendix'):
        setattr(args, 'data_appendix', None)
    
    if not hasattr(args, 'sample_size'):
        setattr(args, 'sample_size', 'all')
    
    if not hasattr(args, 'sortpool_k'):
        setattr(args, 'sortpool_k', 0.6)
    
    if not hasattr(args, 'wandb_entity'):
        setattr(args, 'wandb_entity', 'link-prediction')
    
    if not hasattr(args, 'wandb_project'):
        setattr(args, 'wandb_project', 'link-prediction')
    
    if not hasattr(args, 'wandb_group'):
        setattr(args, 'wandb_group', 'testing')
    
    if not hasattr(args, 'wandb_run_name'):
        setattr(args, 'wandb_run_name', None)
    
    if not hasattr(args, 'cache_subgraph_features'):
        setattr(args, 'cache_subgraph_features', True)
    
    # 将gnn_model参数映射到model参数
    if not hasattr(args, 'gnn_model') and hasattr(args, 'model'):
        setattr(args, 'gnn_model', args.model)
    elif hasattr(args, 'gnn_model') and not hasattr(args, 'model'):
        setattr(args, 'model', args.gnn_model)
    
    return args

# 首先导入必要的ElphHashes类及其依赖
LABEL_LOOKUP = {1: {0: (1, 1), 1: (0, 1), 2: (1, 0)},
                2: {0: (1, 1), 1: (2, 1), 2: (1, 2), 3: (2, 2), 4: (0, 1), 5: (1, 0), 6: (0, 2), 7: (2, 0)},
                3: {0: (1, 1), 1: (2, 1), 2: (1, 2), 3: (2, 2), 4: (3, 1), 5: (1, 3), 6: (3, 2), 7: (2, 3), 8: (3, 3),
                    9: (0, 1), 10: (1, 0), 11: (0, 2), 12: (2, 0), 13: (0, 3), 14: (3, 0)}}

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

class ElphHashes(object):
    """
    原始ElphHashes类的简化版本，用于存储哈希并检索子图特征
    """
    def __init__(self, args):
        assert args.max_hash_hops in {1, 2, 3}, f'哈希未针对{args.max_hash_hops}跳实现'
        self.max_hops = args.max_hash_hops
        self.floor_sf = getattr(args, 'floor_sf', False)
        
        # minhash参数
        self._mersenne_prime = np.uint64((1 << 61) - 1)
        self._max_minhash = np.uint64((1 << 32) - 1)
        self._minhash_range = (1 << 32)
        self.minhash_seed = 1
        self.num_perm = args.minhash_num_perm
        self.minhash_prop = MinhashPropagation()
        
        # hll参数
        self.p = args.hll_p
        self.m = 1 << self.p  # 2^p的位移方式
        self.use_zero_one = getattr(args, 'use_zero_one', False)
        self.label_lookup = LABEL_LOOKUP[self.max_hops]
        
        tmp = HyperLogLogPlusPlus(p=self.p)
        # 存储仅依赖p的共享值
        self.hll_hashfunc = tmp.hashfunc
        self.alpha = tmp.alpha
        self.max_rank = tmp.max_rank
        assert self.max_rank == 64 - self.p, '未使用64位进行hll++哈希'
        self.hll_size = len(tmp.reg)
        self.hll_threshold = hyperloglog_const._thresholds[self.p - 4]
        self.bias_vector = torch.tensor(hyperloglog_const._bias[self.p - 4], dtype=torch.float)
        self.estimate_vector = torch.tensor(hyperloglog_const._raw_estimate[self.p - 4], dtype=torch.float)
        self.hll_prop = HllPropagation()

    def _np_bit_length(self, bits):
        return np.ceil(np.log2(bits + 1)).astype(int)

    def _get_hll_rank(self, bits):
        bit_length = self._np_bit_length(bits)
        rank = self.max_rank - bit_length + 1
        if min(rank) <= 0:
            raise ValueError("哈希值溢出，最大大小为%d位" % self.max_rank)
        return rank

    def _init_permutations(self, num_perm):
        gen = np.random.RandomState(self.minhash_seed)
        return np.array([
            (gen.randint(1, self._mersenne_prime, dtype=np.uint64),
             gen.randint(0, self._mersenne_prime, dtype=np.uint64)) for
            _ in range(num_perm)
        ], dtype=np.uint64).T

    def initialise_minhash(self, n_nodes):
        init_hv = np.ones((n_nodes, self.num_perm), dtype=np.int64) * self._max_minhash
        a, b = self._init_permutations(self.num_perm)
        hv = hash_array(np.arange(1, n_nodes + 1))
        phv = np.bitwise_and((a * np.expand_dims(hv, 1) + b) % self._mersenne_prime, self._max_minhash)
        hv = np.minimum(phv, init_hv)
        return torch.tensor(hv, dtype=torch.int64)

    def initialise_hll(self, n_nodes):
        regs = np.zeros((n_nodes, self.m), dtype=np.int8)
        hv = hash_array(np.arange(1, n_nodes + 1))
        reg_index = hv & (self.m - 1)
        bits = hv >> self.p
        ranks = self._get_hll_rank(bits)
        regs[np.arange(n_nodes), reg_index] = np.maximum(regs[np.arange(n_nodes), reg_index], ranks)
        return torch.tensor(regs, dtype=torch.int8)

    def build_hash_tables(self, num_nodes, edge_index):
        """
        生成哈希表，允许在常数时间内估计两个节点K跳邻居的交集
        """
        hash_edge_index, _ = add_self_loops(edge_index)
        cards = torch.zeros((num_nodes, self.max_hops))
        node_hashings_table = {}
        
        for k in range(self.max_hops + 1):
            print(f"计算{k}跳哈希")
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
                
            print(f'{k}跳哈希生成耗时{time.time() - start_time}秒')
            
        return node_hashings_table, cards

    def _get_intersections(self, edge_list, hash_table):
        """
        提取交集作为jaccard * union
        """
        intersections = {}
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

    def _linearcounting(self, num_zero):
        return self.m * torch.log(self.m / num_zero)

    def _estimate_bias(self, e):
        nearest_neighbors = torch.argsort((e.unsqueeze(-1) - self.estimate_vector.to(e.device)) ** 2)[:, :6]
        return torch.mean(self.bias_vector.to(e.device)[nearest_neighbors], dim=1)

    def _refine_hll_count_estimate(self, estimate):
        idx = estimate <= 5 * self.m
        estimate_bias = self._estimate_bias(estimate)
        estimate[idx] = estimate[idx] - estimate_bias[idx]
        return estimate

    def hll_count(self, regs):
        """估计与regs相关的集合并集大小"""
        if regs.dim() == 1:
            regs = regs.unsqueeze(dim=0)
            
        retval = torch.ones(regs.shape[0], device=regs.device) * self.hll_threshold + 1
        num_zero = self.m - torch.count_nonzero(regs, dim=1)
        idx = num_zero > 0
        
        if torch.any(idx):
            lc = self._linearcounting(num_zero[idx])
            retval[idx] = lc
            
        # 仅保留lc值，lc <= self.hll_threshold，否则
        estimate_indices = retval > self.hll_threshold
        
        if torch.any(estimate_indices):
            # 使用HyperLogLog估计函数
            e = (self.alpha * self.m ** 2) / torch.sum(2.0 ** (-regs[estimate_indices]), dim=1)
            e = self._refine_hll_count_estimate(e)
            retval[estimate_indices] = e
            
        return retval

    def _hll_merge(self, src, dst):
        if src.shape != dst.shape:
            raise ValueError('源和目标寄存器形状必须相同')
        return torch.maximum(src, dst)

    def jaccard(self, src, dst):
        """获取minhash Jaccard估计"""
        if src.shape != dst.shape:
            raise ValueError('源和目标哈希值形状必须相同')
        return torch.count_nonzero(src == dst, dim=-1) / self.num_perm

    def get_subgraph_features(self, links, hash_table, cards, batch_size=11000000):
        """
        提取扮演与标记技巧特征类似角色的子图特征。
        这些可以被认为是源节点和目标节点的路径距离的近似值。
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
                features[:, 7] = cards1[:, 1] - features[:, 0] - torch.sum(features[:, 0:4], dim=1) - features[:, 5]  # (2, 0)
            elif self.max_hops == 3:
                # 3跳的特征计算（复杂度更高）
                features[:, 1] = intersections[(2, 1)] - features[:, 0]  # (2,1)
                features[:, 2] = intersections[(1, 2)] - features[:, 0]  # (1,2)
                features[:, 3] = intersections[(2, 2)] - features[:, 0] - features[:, 1] - features[:, 2]  # (2,2)
                features[:, 4] = intersections[(3, 1)] - features[:, 0] - features[:, 1]  # (3,1)
                features[:, 5] = intersections[(1, 3)] - features[:, 0] - features[:, 2]  # (1, 3)
                # ...更多3跳特征
            else:
                raise NotImplementedError("仅实现了1、2和3跳哈希")
                
            if not self.use_zero_one:
                if self.max_hops == 2:  # 对于两跳，距离u为1的任何正边必须距离v为2等。
                    features[:, 4] = 0
                    features[:, 5] = 0
                elif self.max_hops == 3:  # 此外，对于三跳，0,2是正边不可能的
                    features[:, 4] = 0
                    features[:, 5] = 0
                    features[:, 11] = 0
                    features[:, 12] = 0
                    
            if self.floor_sf:  # 应该更准确，但实际上没有区别
                features[features < 0] = 0
                
            all_features.append(features)
            
        features = torch.cat(all_features, dim=0)
        return features

class HashedDataset(Dataset):
    """处理BUDDY模型需要的哈希数据集类"""
    def __init__(self, links, labels, subgraph_features, dataset, degrees, RA=None):
        super(HashedDataset, self).__init__()
        self.links = links
        self.labels = labels
        self.subgraph_features = subgraph_features
        self.x = dataset.x
        self.edge_index = dataset.edge_index
        self.degrees = degrees
        self.max_hash_hops = getattr(dataset, 'max_hash_hops', 2)
        self.RA = RA
        self.use_RA = RA is not None
        # 分离正负样本边，与buddyrun保持一致
        if isinstance(labels, list):
            pos_mask = [l == 1 for l in labels]
            neg_mask = [l == 0 for l in labels]
        else:
            pos_mask = labels == 1
            neg_mask = labels == 0
        self.pos_edges = links[pos_mask]
        self.neg_edges = links[neg_mask]
        
    def len(self):
        return len(self.links)
        
    def get(self, idx):
        src, dst = self.links[idx]
        if self.use_RA:
            subgraph_features = self.subgraph_features[idx]
            node_features = torch.cat([self.x[src].unsqueeze(dim=0), self.x[dst].unsqueeze(dim=0)], dim=0)
            src_degree = self.degrees[src]
            dst_degree = self.degrees[dst]
            RA = self.RA[idx]
            y = self.labels[idx] if isinstance(self.labels, torch.Tensor) else self.labels[idx]
            return subgraph_features, node_features, src_degree, dst_degree, RA, y
        else:
            subgraph_features = self.subgraph_features[idx]
            node_features = torch.cat([self.x[src].unsqueeze(dim=0), self.x[dst].unsqueeze(dim=0)], dim=0)
            src_degree = self.degrees[src]
            dst_degree = self.degrees[dst]
            y = self.labels[idx] if isinstance(self.labels, torch.Tensor) else self.labels[idx]
            return subgraph_features, node_features, src_degree, dst_degree, -1, y

def get_hashed_train_val_test_datasets(dataset, train_edges, val_edges, test_edges, args, directed=False, elph_hashes=None):
    """
    创建BUDDY模型所需的哈希数据集
    
    使用原始buddyrun.py中的ElphHashes类计算真实的结构特征
    """
    # 确保args参数兼容性
    args = ensure_buddy_seal_args_compatibility(args)
    
    print("创建BUDDY的哈希数据集...")
    
    # 从边数据中提取链接和标签
    train_links = train_edges.edge_label_index.t()
    train_labels = train_edges.edge_label
    
    val_links = val_edges.edge_label_index.t()
    val_labels = val_edges.edge_label
    
    test_links = test_edges.edge_label_index.t()
    test_labels = test_edges.edge_label
    
    print(f"训练链接形状: {train_links.shape}, 标签形状: {train_labels.shape}")
    print(f"验证链接形状: {val_links.shape}, 标签形状: {val_labels.shape}")
    print(f"测试链接形状: {test_links.shape}, 标签形状: {test_labels.shape}")
    
    # 修改度数计算方式 - 使用单一值
    degrees = torch.zeros(dataset.num_nodes, dtype=torch.float)
    for i in range(dataset.edge_index.size(1)):
        src, dst = dataset.edge_index[0, i].item(), dataset.edge_index[1, i].item()
        degrees[src] += 1
        degrees[dst] += 1
    
    # 使用ElphHashes类计算真实的结构特征
    print("使用ElphHashes计算真实的子图结构特征")
    
    # 如果未提供ElphHashes对象，则创建一个新的
    if elph_hashes is None:
        elph_hashes = ElphHashes(args)
        
    # 构建哈希表
    hash_tables, cards = elph_hashes.build_hash_tables(dataset.num_nodes, dataset.edge_index)
    
    # 获取子图特征
    print("计算训练集子图特征...")
    train_sf = elph_hashes.get_subgraph_features(train_links, hash_tables, cards, 
                                               args.subgraph_feature_batch_size 
                                               if hasattr(args, 'subgraph_feature_batch_size') else 100000)
    
    print("计算验证集子图特征...")
    val_sf = elph_hashes.get_subgraph_features(val_links, hash_tables, cards,
                                             args.subgraph_feature_batch_size 
                                             if hasattr(args, 'subgraph_feature_batch_size') else 100000)
    
    print("计算测试集子图特征...")
    test_sf = elph_hashes.get_subgraph_features(test_links, hash_tables, cards,
                                              args.subgraph_feature_batch_size 
                                              if hasattr(args, 'subgraph_feature_batch_size') else 100000)
    
    # 创建数据集对象
    train_dataset = HashedDataset(train_links, train_labels, train_sf, dataset, degrees)
    val_dataset = HashedDataset(val_links, val_labels, val_sf, dataset, degrees)
    test_dataset = HashedDataset(test_links, test_labels, test_sf, dataset, degrees)
    
    # 如果需要资源分配特征
    if getattr(args, 'use_RA', False):
        print("计算资源分配特征...")
        # 准备邻接矩阵
        adj = SparseTensor.from_edge_index(dataset.edge_index, 
                                         sparse_sizes=(dataset.num_nodes, dataset.num_nodes))
        
        def compute_ra(links):
            """计算资源分配特征"""
            ra_values = []
            for u, v in links:
                u_int, v_int = u.item(), v.item()
                try:
                    # 获取u和v的邻居
                    u_neighbors = set(adj[u_int].storage.col().tolist())
                    v_neighbors = set(adj[v_int].storage.col().tolist())
                    
                    # 计算共同邻居
                    common_neighbors = u_neighbors.intersection(v_neighbors)
                    
                    # 计算资源分配指数
                    ra_value = sum(1.0 / degrees[w].item() for w in common_neighbors if degrees[w].item() > 0)
                    ra_values.append(ra_value)
                except Exception as e:
                    print(f"计算节点{u_int}, {v_int}的RA时出错: {e}")
                    ra_values.append(0.0)
            
            return torch.tensor(ra_values, dtype=torch.float)
        
        # 计算各数据集的RA值
        train_dataset.RA = compute_ra(train_links)
        val_dataset.RA = compute_ra(val_links)
        test_dataset.RA = compute_ra(test_links)
    
    print("哈希数据集创建成功")
    return train_dataset, val_dataset, test_dataset

def get_train_eval_subset(train_dataset, n_pos_samples=5000, negs_per_pos=1, args=None):
    """创建训练数据的子集用于评估，逻辑改为与buddyrun.py一致"""
    # 如果提供了args，确保参数兼容性
    if args is not None:
        args = ensure_buddy_seal_args_compatibility(args)
        
    # 使用pos_edges和neg_edges，而不是通过索引筛选
    pos_sample = train_dataset.pos_edges[:n_pos_samples]
    neg_sample = train_dataset.neg_edges[:n_pos_samples * negs_per_pos]
    
    # 拼接链接和标签
    links = torch.cat([pos_sample, neg_sample], 0)
    labels = [1] * pos_sample.size(0) + [0] * neg_sample.size(0)
    
    # 提取相应的特征
    pos_sf = train_dataset.subgraph_features[:n_pos_samples]
    n_pos_edges = len(train_dataset.pos_edges)
    neg_sf = train_dataset.subgraph_features[n_pos_edges:n_pos_edges + len(neg_sample)]
    subgraph_features = torch.cat([pos_sf, neg_sf], dim=0)
    
    # 处理RA特征
    if train_dataset.use_RA:
        pos_RA = train_dataset.RA[:n_pos_samples]
        neg_RA = train_dataset.RA[n_pos_edges:n_pos_edges + len(neg_sample)]
        RA = torch.cat([pos_RA, neg_RA], dim=0)
    else:
        RA = None
    
    # 创建子数据集
    class HashedTrainEvalDataset(Dataset):
        def __init__(self, links, labels, subgraph_features, RA, dataset):
            super(HashedTrainEvalDataset, self).__init__()
            self.links = links
            self.labels = labels
            self.edge_index = dataset.edge_index
            self.subgraph_features = subgraph_features
            self.x = dataset.x
            self.degrees = dataset.degrees
            self.RA = RA
            self.use_RA = RA is not None
        
        def len(self):
            return len(self.links)
        
        def get(self, idx):
            src, dst = self.links[idx]
            subgraph_features = self.subgraph_features[idx]
            node_features = torch.cat([self.x[src].unsqueeze(dim=0), self.x[dst].unsqueeze(dim=0)], dim=0)
            src_degree = self.degrees[src]
            dst_degree = self.degrees[dst]
            y = self.labels[idx] if isinstance(self.labels, torch.Tensor) else self.labels[idx]
            if self.use_RA:
                return subgraph_features, node_features, src_degree, dst_degree, self.RA[idx], y
            else:
                return subgraph_features, node_features, src_degree, dst_degree, -1, y
    
    return HashedTrainEvalDataset(links, labels, subgraph_features, RA, train_dataset) 