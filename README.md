# MySolver

PDE 数据集 one-step 预测训练仓库，包含 FNO baseline 与 Unisolver v1。

## Record
扩展更多数据集并统一多数据集训练策略
接入真实 LLM embedding
在配置中增加更多训练与输出控制开关

## 目录结构
train_fno.py  FNO 训练入口，按 dim 选择 1D 或 2D 模型
train_unisolver_v1.py  Unisolver v1 训练入口，统一 cond schema
models 目录包含 fno1d.py、fno2d.py、unisolver1d_v1.py
data 目录包含数据加载器与混合采样器
configs 目录包含训练配置文件
utils 目录包含配置解析、loss、cond schema、日志
results 目录包含训练日志输出

## 数据集
默认数据路径为 ../UPS/datasets/...
1D Burgers  Advection   Diffusion-Sorption
2D NS   Shallow Water

## 训练方式
FNO
python train_fno.py --config configs/burgers1d_fno.yaml

Unisolver v1
python train_unisolver_v1.py --config configs/unisolver_v1.yaml

## 配置说明
所有训练入口使用 utils/read_configs.py 解析 YAML
常用字段包括 dataset 或 datasets、model、training、logging
多数据集训练时，每个数据集需要提供 loader、path、dim、n_res、timesteps、n_train_traj、n_test_traj、weight
条件由 configs/pde_conditions.yaml 自动生成，必要时可在数据集条目中覆盖 eq_id、bc_type、domain 或 point_source
decouple_cond 默认 true，可随时关闭
strict_cond 默认 true，要求数据加载器返回完整六字段条件
新增数据集时建议先在 configs/pde_conditions.yaml 中补规则

## Cond Schema
Unisolver v1 使用统一 cond schema，包含 eq_id、bc_type、domain、point、point_mask、eq_embed
eq_embed 当前由模型内部小网络生成，用于替代 LLM embedding
