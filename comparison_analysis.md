# 两个文件的关键差异分析

## 文件对比
- **文件1**: `/home/robot/GCN/10.31/BUDDY_ANP4Link-main-main/syn_real/real_syn_automorphic_origin.py`
- **文件2**: `/home/robot/GCN/10.31/ANP4Link-main/ANP4Link-main/syn_real/real_syn_automorphic.py`

## 关键差异点

### 1. **`perturb_disjoint` 函数的实现差异** ⚠️ **最重要**

#### origin文件 (从syn_real_generator导入):
- **位置**: 第56行导入，第666行和第697行调用
- **实现**: 从 `syn_real_generator.py` 模块导入（第270-306行）
- **返回**: `(updated_graph_data, metrics_after)` - 返回2个值
- **特点**: 不添加star graph，只进行WL测试和计算metrics

```python
# 第56行: 从 syn_real_generator 导入
from syn_real_generator import extract_induced_subgraph, use_lcc, perturb_disjoint, generate_perturbed_graph

# perturb_disjoint 返回: (updated_graph_data, metrics_after)
# 不添加star graph
# 只进行WL测试和计算metrics
```

#### 另一个文件 (在当前文件中定义):
- **位置**: 第156-190行定义
- **关键差异**: 第182-184行添加了star graph！
- **返回**: `(updated_graph_data, metrics_after, intra_orbit_edges, inter_orbit_edges)` - 返回4个值

```python
# 第156-190行: 在当前文件中定义
def perturb_disjoint(graph_data, args, inter_ratio, intra_ratio, total_edges):
    # ... 添加随机边 ...
    # 第182-184行: 关键差异 - 添加了star graph！
    ig = random.choice(list(G.nodes))
    N = 20
    G_data, updated_graph_data, star_edges = attach_star_graph_with_features(G, updated_graph_data, N, ig)
    # ...
    return updated_graph_data, metrics_after, intra_orbit_edges, inter_orbit_edges
```

**影响**: 另一个文件会在图中添加一个20节点的star graph，这会显著改变图的结构和节点数量！这是导致结果不同的**最关键原因**。

### 2. **`run_training_pipeline` 中 `name_tag` 构建差异**

#### origin文件:
```python
args.name_tag = (
    f'{args.data_name}_'
    f'{args.gnn_model}_'
    f'inter{inter:.2f}_'
    f'intra{intra:.2f}_'
    f'total{total_edges:.0f}_'
    f'Orbits_{metrics["Number of Unique Groups (C_auto)"]:.2f}_'  # 使用metrics字典
    f'Norm_{metrics["A_r_norm_1"]:.2f}_'
    f'ArScore_{metrics["automorphism_score"]:.2f}'
)
```

#### 另一个文件:
```python
args.name_tag = (
    f'{args.data_name}_'
    f'Non_Edge_{metrics:.2f}_'  # metrics是数字，不是字典！
    f'ArScore_None'
    f'{args.gnn_model}_'
    f'{args.score_model}_'
    f'inter{inter:.2f}_'
    f'intra{intra:.2f}_'
    f'total{total_edges:.0f}_'
)
```

**影响**: `metrics` 参数类型不同，origin文件传入字典，另一个文件传入数字。

### 3. **`run_training_pipeline` 中 `batch_size` 和 `lr` 的硬编码差异** ⚠️ **重要**

#### origin文件:
- **位置**: 第519-653行
- **行为**: 使用命令行参数中的值，不修改
- **代码**: 没有硬编码覆盖，`args.batch_size` 和 `args.lr` 保持原值

```python
# 使用命令行参数中的值，不修改
# args.batch_size 和 args.lr 保持原值
```

#### 另一个文件:
- **位置**: 第621-629行
- **行为**: 根据 `data_name` 硬编码覆盖 `batch_size` 和 `lr`
- **影响**: 即使命令行传入 `--lr 0.01`，对于Cora数据集，会被覆盖为0.01（恰好相同），但对于其他数据集会不同

```python
# 第621-629行: 根据data_name硬编码覆盖
if args.data_name == 'Cora': 
    args.batch_size = 1024
    args.lr = 0.01
elif args.data_name == 'Citeseer':
    args.batch_size = 1024
    args.lr = 0.001
elif args.data_name == 'ogbl-ddi':
    args.batch_size = 2**5
    args.lr = 0.00001
```

**影响**: 即使命令行参数相同，另一个文件会覆盖这些值，导致训练参数不同！这是导致结果不同的**重要原因**。

### 4. **`get_metric_score` 函数签名差异**

#### origin文件:
```python
def get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_val_pred, neg_val_pred, pos_test_pred, neg_test_pred, args=None):
    # 接受可选的args参数
    if args is not None and hasattr(args, 'K'):
        custom_k = args.K
        # ...
```

#### 另一个文件:
```python
def get_metric_score(evaluator_hit, evaluator_mrr, pos_train_pred, pos_val_pred, neg_val_pred, pos_test_pred, neg_test_pred):
    # 不接受args参数
```

### 5. **Early stopping 条件差异**

#### origin文件:
```python
if kill_cnt >= args.kill_cnt:  # >=
    print("Early Stopping!!")
    break
```

#### 另一个文件:
```python
if kill_cnt > args.kill_cnt:  # >
    print("Early Stopping!!")
    break
```

**影响**: 早停触发条件不同，可能导致训练轮数不同。

### 6. **`main` 函数中调用 `run_training_pipeline` 的参数差异**

#### origin文件:
```python
disjoint_graph, metrics = perturb_disjoint(disjoint_graph, args, 0, 0, 0)
run_training_pipeline(disjoint_graph, metrics, 0, 0, 0, args)  # metrics是字典

data, metrics = perturb_disjoint(disjoint_graph, args, inter, intra, total_edges)
run_training_pipeline(data, metrics, inter, intra, total_edges, args)  # metrics是字典
```

#### 另一个文件:
```python
disjoint_graph, metrics, intra_orbit_edges, inter_orbit_edges = perturb_disjoint(disjoint_graph, args, 0, 0, 0)
run_training_pipeline(disjoint_graph, intra_orbit_edges+ inter_orbit_edges, 0, 0, 0, args)  # 传入数字

data, metrics, intra_orbit_edges, inter_orbit_edges = perturb_disjoint(disjoint_graph, args, inter, intra, total_edges)
run_training_pipeline(data, intra_orbit_edges+inter_orbit_edges, inter, intra, total_edges, args)  # 传入数字
```

### 7. **`test` 函数中 `batch_size` 参数差异**

#### origin文件:
- **位置**: 第614行
- **使用**: `args.test_batch_size` (默认值: 1024 * 64 = 65536)

```python
# 第614行
results_rank, score_emb = test(
    model, score_func, data, x,
    evaluator_hit, evaluator_mrr, args.test_batch_size  # 使用test_batch_size
)
```

#### 另一个文件:
- **位置**: 第676行
- **使用**: `args.batch_size` (对于Cora: 1024)

```python
# 第676行
results_rank, score_emb = test(
    model, score_func, data, x,
    evaluator_hit, evaluator_mrr, args.batch_size  # 使用batch_size
)
```

**影响**: 测试时的batch size不同（65536 vs 1024），可能影响结果的计算精度和速度。

### 8. **CSV保存文件名差异**

#### origin文件:
```python
mvari_str2csv(args.name_tag, save_dict, f'results/syn_{args.data_name}_{args.gnn_model}tuned_original.csv')
```

#### 另一个文件:
```python
mvari_str2csv(args.name_tag, save_dict, f'results/syn_{args.data_name}_{args.gnn_model}tuned.csv')
```

## 总结：导致结果不同的主要原因

1. **⭐ 最关键**: 另一个文件在 `perturb_disjoint` 中添加了star graph，改变了图结构
2. **⭐ 重要**: `batch_size` 和 `lr` 被硬编码覆盖，即使命令行参数相同也会不同
3. **重要**: `metrics` 参数类型不同（字典 vs 数字），导致 `name_tag` 构建不同
4. **次要**: `test` 函数使用的batch size不同
5. **次要**: Early stopping条件略有不同

## 建议修复

如果要让两个文件产生相同结果，需要：
1. 移除另一个文件中的 `attach_star_graph_with_features` 调用
2. 移除硬编码的 `batch_size` 和 `lr` 设置
3. 统一 `metrics` 参数类型
4. 统一 `test` 函数中的batch size参数
5. 统一early stopping条件

