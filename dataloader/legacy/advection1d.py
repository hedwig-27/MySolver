import h5py  # 导入 h5py 用于读取 HDF5 数据文件
import numpy as np  # 导入 numpy 以便进行数组运算和采样
import torch  # 导入 torch 以构造张量供模型使用
from torch.utils.data import Dataset, DataLoader  # 导入 Dataset 和 DataLoader 以定义数据集并构建迭代器
# 上面四行分别准备数据输入输出所需的依赖库
# 下面开始定义具体的数据集实现
class Advection1D(Dataset):  # 定义一维对流方程数据集类并继承自 PyTorch 的 Dataset
    # 该类提供与 UPS 设定一致的数据预处理流程（空间等距采样、时间降采样等）
    # 构造函数列出所有外部可配置参数
    def __init__(  # 构造函数用于加载数据并按照需求切分与归一化
        self,  # 实例自身引用，便于在方法中访问属性
        hdf5_path,  # 包含原始模拟数据的 HDF5 文件路径
        split="train",  # 指明当前实例是训练集还是测试集
        seed=0,  # 控制随机数生成器以保证划分可复现
        n_res=128,  # 空间分辨率（保留的网格点数量）
        timesteps=41,          # 经过时间降采样后保留的时间步数
        n_train_traj=4500,  # 训练轨迹数量
        n_test_traj=1000,  # 测试轨迹数量
        include_grid=True,  # 是否在输入中拼接空间坐标网格
        normalize=True,  # 是否执行归一化操作
        stats=None,  # 外部传入的均值方差统计量（若为 None 则内部计算）
    ):  # 结束参数列表
        super().__init__()  # 调用父类构造函数以初始化 Dataset 基类
        assert split in ("train", "test")  # 确保 split 参数只能取 train 或 test，避免非法值
        # 加载 HDF5 文件并读取原始数据
        with h5py.File(hdf5_path, "r") as f:  # 以只读方式打开 HDF5 文件并获取文件句柄
            u = np.asarray(f["tensor"], dtype=np.float32)   # 读取 (N,T,X) 形状的解序列并转为 float32 数组
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)  # 读取与空间维度对应的网格坐标
        # 对空间维度进行等距抽样
        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)  # 等间隔选取 n_res 个空间索引
        u = u[:, :, idx]  # 依据抽样索引提取对应的空间点数据
        xcoord = xcoord[idx]  # 同步裁剪空间坐标以匹配采样后的数据
        # 执行 UPS 规定的时间降采样
        reduced_resolution_t = 5  # UPS 设定的时间降采样步长（每隔五帧保留一帧）
        u = u[:, ::reduced_resolution_t, :]  # 沿时间维度按步长抽样，降低时间分辨率
        # 截取指定数量的时间步以保持一致性
        u = u[:, :timesteps, :]  # 限制时间长度为 timesteps，确保样本长度一致
        # 构造可复现的训练/测试划分
        rng = np.random.default_rng(seed)  # 创建带固定种子的随机数生成器
        perm = rng.permutation(len(u))  # 对所有轨迹索引进行随机排列
        train_ids = perm[:n_train_traj]  # 前 n_train_traj 个索引用作训练集
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]  # 随后 n_test_traj 个索引用作测试集
        ids = train_ids if split == "train" else test_ids  # 根据 split 选择本实例应使用的索引集合
        # 保存当前划分所需的数据和配置
        self.u = u[ids]  # 提取对应划分的轨迹数据保存为实例属性 (N_split, T, X)
        self.include_grid = include_grid  # 记录是否需要在输入中拼接网格坐标
        self.xcoord = xcoord  # 保存空间网格坐标以便后续使用
        # 根据参数确定是否进行归一化
        if normalize:  # 若启用归一化则计算或接收统计量
            if stats is None:  # 若未传入外部统计量则在内部计算
                mean = float(u[train_ids].mean())  # 以训练轨迹估计全局均值
                std = float(u[train_ids].std() + 1e-8)  # 以训练轨迹估计全局标准差并加上微小量防止除零
                self.stats = {"mean": mean, "std": std}  # 将统计量存为字典方便访问
            else:  # 若提供了 stats 则直接使用以保持一致
                self.stats = stats  # 将外部统计量保存到实例中
        else:  # 若不归一化则使用单位缩放
            self.stats = {"mean": 0.0, "std": 1.0}  # 设定均值零方差一以保持数据原值
        # 预先计算样本数量信息
        self.N, self.T, self.X = self.u.shape  # 记录样本数量、时间步数和空间网格数
        self.pairs_per_traj = self.T - 1  # 每条轨迹可生成的 (t,t+1) 配对数量
        self.length = self.N * self.pairs_per_traj  # 数据集中所有配对样本的总数
    # 实现 PyTorch 数据集必须的接口
    def __len__(self):  # 实现 Dataset 接口以返回样本总数
        return self.length  # 直接返回事先计算好的配对数量
    # 核心取样逻辑，根据索引返回单步监督对
    def __getitem__(self, idx):  # 根据索引获取单个样本对 (u_t, u_{t+1})
        traj_id = idx // self.pairs_per_traj  # 整数除获取该样本来源的轨迹编号
        t = idx % self.pairs_per_traj  # 取模得到在轨迹中的时间位置
        # 提取当前索引对应的两个时间片
        u_t = self.u[traj_id, t]  # 取出时间 t 的场值
        u_tp1 = self.u[traj_id, t + 1]  # 取出时间 t+1 的场值作为监督目标
        # 使用统一的统计量执行标准化
        m, s = self.stats["mean"], self.stats["std"]  # 读取归一化所需的均值与标准差
        u_t = (u_t - m) / s  # 对输入时刻进行标准化
        u_tp1 = (u_tp1 - m) / s  # 对目标时刻同样进行标准化
        # 将 numpy 数据转换成模型可用的 torch 张量
        x = torch.from_numpy(u_t).float().unsqueeze(-1)  # 将 numpy 数组转成 torch 张量并增加特征维度
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)  # 对目标帧做同样处理
        # 根据 include_grid 决定是否拼接空间坐标
        if self.include_grid:  # 若需要拼接网格坐标则执行以下操作
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)  # 将空间坐标转为 (X,1) 张量
            x = torch.cat([x, g], dim=-1)  # 在特征维度上拼接坐标信息，得到 (X,2)
        # 返回模型输入与监督目标
        return x, y  # 返回输入特征与监督目标张量
# 提供一个便捷函数，创建数据集并封装为 DataLoader
def load_Advection1D(  # 辅助函数用于同时构建训练集与测试集的数据加载器
    hdf5_path,  # 数据文件路径
    batch_size=32,  # 每个 batch 中的样本数量
    seed=0,  # 划分数据时使用的随机种子
    n_res=128,  # 空间采样分辨率
    timesteps=41,  # 时间步数
    n_train_traj=4500,  # 训练集轨迹数量
    n_test_traj=1000,  # 测试集轨迹数量
    include_grid=True,  # 是否在模型输入中附带网格坐标
    normalize=True,  # 是否对数据进行归一化
    num_workers=0,  # DataLoader 读取数据时使用的工作线程数
):  # 结束参数定义
    train_ds = Advection1D(  # 构建训练集 Dataset 实例
        hdf5_path, "train", seed,  # 传入路径、训练标识和随机种子
        n_res, timesteps,  # 传入空间和时间分辨率
        n_train_traj, n_test_traj,  # 传入训练与测试轨迹数量以便内部切分
        include_grid, normalize, None  # 训练集内部计算归一化统计量
    )  # 完成训练集实例化
    test_ds = Advection1D(  # 构建测试集 Dataset 实例
        hdf5_path, "test", seed,  # 传入路径、测试标识和随机种子
        n_res, timesteps,  # 保持与训练集一致的分辨率
        n_train_traj, n_test_traj,  # 传入相同的轨迹数量参数以保证切分一致
        include_grid, normalize, train_ds.stats  # 测试集复用训练集的统计量以确保尺度一致
    )  # 完成测试集实例化
    # 构建完数据集后返回相应的加载器与统计信息
    return (  # 返回训练加载器、测试加载器以及统计量
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True),  # 构建训练集 DataLoader 并启用随机打乱及丢弃末尾不足 batch 的样本
        DataLoader(test_ds, batch_size, shuffle=False),  # 构建测试集 DataLoader 并保持顺序
        train_ds.stats,  # 返回训练集统计量供外部复用
    )  # 结束返回元组
