# MySolver

PDE 数据集 one-step 预测训练仓库，包含 FNO baseline 与 Unisolver v1。

## Record

接入 MiniLM 离线 eq_embed


## 目录结构
train_fno.py  FNO 训练入口，按 dim 选择 1D 或 2D 模型
train_unisolver_v1.py  Unisolver v1 训练入口，统一 cond schema
models 目录包含 fno1d.py、fno2d.py、unisolver1d_v1.py
data 目录包含数据加载器与混合采样器
configs 目录包含训练配置文件
cond 目录包含条件注册表与 cond 代码
embeddings 目录包含 eq_embed 生成脚本与表文件
utils 目录包含配置解析、loss、日志
results 目录包含训练日志输出

## 数据集
默认数据路径为 datasets/...
1D Burgers  Advection   Diffusion-Sorption
2D NS   Shallow Water

## 训练方式
FNO
python train_fno.py --config configs/burgers1d_fno.yaml

Unisolver v1
python train_unisolver_v1.py --config configs/unisolver_v1.yaml

## 结果记录
FNO 1D Burgers results/burgers1d_fno_20251230_202703.log 最终与最优 test nRMSE 均为 0.015764（epoch 50）
FNO 1D Advection results/advection1d_fno_20251231_183336.log 最终与最优 test nRMSE 均为 0.005218（epoch 50）
FNO 1D Diffusion-Sorption results/ds1d_fno_20251231_160627.log 最优 test nRMSE 0.001074（epoch 46），最终 0.001292
FNO 2D Navier-Stokes results/ns2d_fno_20251231_160659.log 最优 test nRMSE 0.003859（epoch 45），最终 0.005395
FNO 2D Shallow Water results/sw2d_fno_20251231_160708.log 最终与最优 test nRMSE 均为 0.000988（epoch 50）
Unisolver v1 单 Burgers results/unisolver_v1_20251231_183111.log 最优 test nRMSE 0.013289（epoch 44），最终 0.013369
Unisolver v1 多数据集 results/unisolver_v1_20260112_220256.log 最优测试 nRMSE：burgers 0.017347（epoch 95），advection 0.004274（epoch 98），ds1d 0.001185（epoch 66）；最终 epoch 100：burgers 0.018885，advection 0.004649，ds1d 0.002227
结果简要分析 多数据集 Unisolver 在 advection 上优于 FNO 单数据集基线，但 burgers 与 ds1d 略弱且 ds1d 后期波动较大，说明联合训练带来的正负迁移并存
Unisolver v1 grid 最新运行 正在训练中 尚未分析
Unisolver v1 inr 最新运行 正在训练中 尚未分析

## 配置说明
所有训练入口使用 utils/read_configs.py 解析 YAML
常用字段包括 dataset 或 datasets、model、training、logging
多数据集训练时，每个数据集需要提供 loader、path、dim、n_res、timesteps、n_train_traj、n_test_traj、weight
条件由 cond/pde_conditions.yaml 自动生成，必要时可在数据集条目中覆盖 eq_id、bc_type、domain
decouple_cond 默认 true，可随时关闭
strict_cond 默认 true，要求数据加载器返回完整六字段条件
新增数据集时建议先在 cond/pde_conditions.yaml 中补规则
MiniLM eq_embed 由 embeddings/build_eq_embed_minilm.py 生成到 embeddings/eq_embed_minilm.npz
配置中 conditioning 的 eq_embed_path 指向该文件
INR 模式需将 model.decode_mode 设为 inr，同时在数据集条目中设置 task 为 inr 并指定 num_query
rollout 评估由 training.rollout_eval 控制，默认每隔 rollout_every 进行一次

## Cond Schema
Unisolver v1 使用统一 cond schema，包含 eq_id、bc_type、domain、domain_mask、point、point_mask、eq_embed、query_coords
eq_embed 当前来自 MiniLM 离线表，未生成时会回退为模型内部占位
