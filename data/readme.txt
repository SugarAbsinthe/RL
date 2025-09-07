论文实验数据说明
================

1. 原始任务日志 (raw/task_logs.csv)
   - 格式: CSV
   - 列说明:
        arrival_time: 任务到达时间(秒)
        compute_requirement: 计算需求(MI)
        data_size: 数据大小(KB)
        assigned_worker: 分配的服务器ID(1-12)
        proc_time: 处理时间(T_proc)
        trans_time: 传输时间(T_trans)
        wait_time: 等待时间(T_wait)
        completion_time: 总完成时间(T_j)

   - 数据生成参数:
        任务量: 2000个(10分钟仿真)
        到达率: λ=3.33 tasks/s(泊松分布)
        计算需求: 固定400 MI
        数据大小: 固定400 KB

2. 预处理状态 (processed/normalized_states.npy)
   - 格式: NumPy二进制数组
   - 维度: [2000, 7]
   - 状态向量元素 (按论文公式7顺序):
        [0] 服务器最大计算能力 (C_max)
        [1] 可用计算资源 (C_avail)
        [2] 可用带宽 (ABW)
        [3] 缓冲区长度 (B)
        [4] 历史平均完成时间 (T_avg)
        [5] 任务计算需求 (w_j)
        [6] 任务数据大小 (w_j')

   - 归一化方法: 每个特征除以其最大值

3. 训练日志 (logs/training_log.csv)
   - 记录每个训练步的详细指标
   - 指标计算方法严格遵循论文公式:
        T_j = T_proc + T_trans + T_wait (公式4)
        T_var = |T_j - T_avg| (公式5)
        Reward = -(1*T_j + 2*T_var) (公式6)

4. 结果图表 (figures/)
   - reward_comparison.png: 对应论文Fig.5
   - convergence_speed.png: 对应论文Fig.6