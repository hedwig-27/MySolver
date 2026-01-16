# MySolver

PDE 数据集 one-step 预测训练仓库，包含 FNO baseline 与 Unisolver v1。

## Record

接入 MiniLM 离线 eq_embed


## 目录结构
train_fno.py  FNO 训练入口，按 dim 选择 1D 或 2D 模型
train_unisolver_v1.py  Unisolver v1 训练入口，统一 cond schema
models 目录包含 fno1d.py、fno2d.py、unisolver1d_v1.py
dataloader 目录包含数据加载器与混合采样器
configs 目录包含训练配置文件
cond 目录包含条件注册表与 cond 代码
embeddings 目录包含 eq_embed 生成脚本与表文件
datasets_gen 目录包含数据生成与校验脚本
utils 目录包含配置解析、loss、日志
results 目录包含训练日志输出

## 数据集
默认数据路径为 datasets/UPS/...
生成数据路径为 datasets/generated/...
1D Burgers  Advection   Diffusion-Sorption
2D NS   Shallow Water

## 训练方式
FNO
python train_fno.py --config configs/burgers1d_fno.yaml

Unisolver v1
python train_unisolver_v1.py --config configs/unisolver_v1.yaml

生成数据
python datasets_gen/generate_advection1d.py
python datasets_gen/validate_advection1d.py
python datasets_gen/generate_burgers1d.py
python datasets_gen/validate_burgers1d.py
python datasets_gen/generate_diffusion1d.py
python datasets_gen/validate_diffusion1d.py

生成数据训练
python train_fno.py --config configs/gen_advection_fno.yaml
python train_fno.py --config configs/gen_burgers_fno.yaml
python train_fno.py --config configs/gen_diffusion_fno.yaml
python train_unisolver_v1.py --config configs/gen_multi_unisolver.yaml

## 结果记录
FNO 1D Burgers results/burgers1d_fno_20251230_202703/burgers1d_fno_20251230_202703.log 最终与最优 test nRMSE 均为 0.015764（epoch 50）
FNO 1D Advection results/advection1d_fno_20251231_183336/advection1d_fno_20251231_183336.log 最终与最优 test nRMSE 均为 0.005218（epoch 50）
FNO 1D Diffusion-Sorption results/ds1d_fno_20251231_160627/ds1d_fno_20251231_160627.log 最优 test nRMSE 0.001074（epoch 46），最终 0.001292
FNO 2D Navier-Stokes results/ns2d_fno_20251231_160659/ns2d_fno_20251231_160659.log 最优 test nRMSE 0.003859（epoch 45），最终 0.005395
FNO 2D Shallow Water results/sw2d_fno_20251231_160708/sw2d_fno_20251231_160708.log 最终与最优 test nRMSE 均为 0.000988（epoch 50）
Unisolver v1 单 Burgers results/unisolver_v1_20251231_183111/unisolver_v1_20251231_183111.log 最优 test nRMSE 0.013289（epoch 44），最终 0.013369
Unisolver v1 多数据集 results/unisolver_v1_20260112_220256/unisolver_v1_20260112_220256.log 最优测试 nRMSE：burgers 0.017347（epoch 95），advection 0.004274（epoch 98），ds1d 0.001185（epoch 66）；最终 epoch 100：burgers 0.018885，advection 0.004649，ds1d 0.002227
结果简要分析 多数据集 Unisolver 在 advection 上优于 FNO 单数据集基线，但 burgers 与 ds1d 略弱且 ds1d 后期波动较大，说明联合训练带来的正负迁移并存
Unisolver v1 grid 最新运行 正在训练中 尚未分析
Unisolver v1 inr 最新运行 正在训练中 尚未分析
生成数据 FNO Advection results/gen_advection_fno_20260115_145011/gen_advection_fno_20260115_145011.log 最优 test nRMSE 0.009324（epoch 32），最终 0.009858
生成数据 FNO Burgers results/gen_burgers_fno_20260115_170742/gen_burgers_fno_20260115_170742.log 最优 test nRMSE 0.001636（epoch 41），最终 0.001816
生成数据 FNO Diffusion results/gen_diffusion_fno_20260115_172546/gen_diffusion_fno_20260115_172546.log 最优 test nRMSE 0.003668（epoch 49），最终 0.003847
生成数据 多数据集 Unisolver results/gen_multi_unisolver_20260115_174357/gen_multi_unisolver_20260115_174357.log 最优测试 nRMSE：advection 0.005225（epoch 51），burgers 0.002619（epoch 29），diffusion 0.003373（epoch 37）；最终 epoch 51：advection 0.005225，burgers 0.003，diffusion 0.003728
生成数据简要分析 对比 FNO 单任务，多数据集 Unisolver 在 Advection 上更优，Burgers/Diffusion 略弱；多任务曲线稳定，说明联合训练可行但仍存在负迁移空间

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
训练会自动保存 best/last checkpoint，支持从 training.resume_path 继续训练

## Cond Schema
Unisolver v1 使用统一 cond schema，包含 eq_id、bc_type、domain、domain_mask、point、point_mask、eq_embed、query_coords
eq_embed 当前来自 MiniLM 离线表，未生成时会回退为模型内部占位
