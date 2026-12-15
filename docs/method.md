# A0 搜索与经验

独立实现参考 [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster/tree/432f04a120eb149f95ab5c344f81793a22ceed60) 的栈式公式和强化学习思想，以及 [Self-Evolving Trader](https://github.com/rosemarycox5334-debug/Self-Evolving_Trader/tree/e0e77cf0e5dd73d013dfba61a26d80399ae4a174) 的经验检索。仅参考方法，未复制源码、权重或提示词。

输入为 quant-math 的 9 个连续特征数组和训练布尔掩码。StackVM 读取后缀式。枚举单变量及两不同变量的加、减、乘、最小和最大值。训练只取 UTC 0/12 时收盘信号所在 K 线（时间戳为开盘时刻），每方向超过训练 80% 分位触发。回报为 12h 均值 bp 减 24 bp 往返近似成本、一个朴素标准误和每 token 0.6 bp，样本不足 100 记 −100。训练评分是筛选代理。回放改为每小时评估且按实际成交复利。精英按得分降序，训练二元信号绝对相关低于 0.65，取五个。search.csv 数值作展示，复跑从原数据重建全精度阈值。

小型分类策略在已枚举空间采样，种子 4131，每币 80 轮 × 64 次。REINFORCE 用策略期望作基线，学习率 2，显式加入 0.08 倍 Shannon 熵对 logits 的梯度。轨迹为更新前的轮次、期望奖励、熵和最大概率 ID。policy 使用最后一次记录。未训练 Transformer，也没有新增独立公式样本。

经验卡为冻结训练支撑事件的 12 维向量和正负标签，训练集标准化，80 个欧氏近邻距离加权投票。保留失败样本，不在线回填。完整训练向量由共同入口重建。尚未估计动作因果贡献或实现经验压缩。
