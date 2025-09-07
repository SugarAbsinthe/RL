import pandas as pd, numpy as np
from pathlib import Path

csv_path = Path("data/raw/task_logs.csv")
df = pd.read_csv(csv_path)

required = ["task_id","arrival_ms","data_size_mb","cpu_cycles_mcycles","deadline_ms"]
missing = [c for c in required if c not in df.columns]
assert not missing, f"缺少列: {missing}"

# 基础清洗
df = df.dropna(subset=required)
df = df[df["data_size_mb"] > 0]
df = df[df["cpu_cycles_mcycles"] > 0]
df = df[df["arrival_ms"] >= 0]
df = df.sort_values("arrival_ms", kind="mergesort")
df = df.drop_duplicates(subset=["task_id"])

# 简单异常检测
d_arr = np.diff(df["arrival_ms"].to_numpy())
if (d_arr < 0).any():
    raise ValueError("arrival_ms 非单调，请修正！")

# 粗略尺度提示
print("到达间隔(ms)均值/中位数:", float(np.mean(d_arr)) if len(d_arr)>0 else None,
      float(np.median(d_arr)) if len(d_arr)>0 else None)
print("data_size_mb 分布(1%,50%,99%):", df["data_size_mb"].quantile([.01,.5,.99]).to_dict())
print("cpu_cycles_mcycles 分布(1%,50%,99%):", df["cpu_cycles_mcycles"].quantile([.01,.5,.99]).to_dict())
print("deadline_ms 分布(1%,50%,99%):", df["deadline_ms"].quantile([.01,.5,.99]).to_dict())

# 轻度裁剪防极端值
for col, (q1, q99) in {
    "data_size_mb": (0.01, 0.99),
    "cpu_cycles_mcycles": (0.01, 0.99),
    "deadline_ms": (0.01, 0.99),
}.items():
    lo, hi = df[col].quantile([q1, q99]).tolist()
    df[col] = df[col].clip(lo, hi)

out = csv_path.with_name("task_logs.cleaned.csv")
df.to_csv(out, index=False)
print(f"已输出清洗后的文件: {out}")
