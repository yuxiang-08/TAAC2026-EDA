import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体，避免乱码
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("正在加载数据...")
print("=" * 60)

# 读取数据
df = pd.read_parquet("demo_1000.parquet")

print(f"✅ 样本总数: {len(df)}")
print(f"✅ 特征总数: {len(df.columns)}")

print("\n" + "=" * 60)
print("【1. 正负样本比例】")
print("=" * 60)
counts = df['label_type'].value_counts().sort_index()
for k, v in counts.items():
    print(f"  label_type={k}: {v} 条 ({v/len(df)*100:.2f}%)")

# 图1：正负样本分布
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
counts.plot(kind='bar', ax=ax[0], color=['#2ecc71', '#e74c3c'])
ax[0].set_title('正负样本数量')
ax[0].set_xlabel('Label Type')
ax[0].set_ylabel('样本数')
for i, v in enumerate(counts.values):
    ax[0].text(i, v + 5, str(v), ha='center')

counts.plot(kind='pie', ax=ax[1], autopct='%1.2f%%', colors=['#2ecc71', '#e74c3c'], explode=[0, 0.05])
ax[1].set_title('正负样本占比')
plt.tight_layout()
plt.savefig('01_label_distribution.png', dpi=150)
print("  ✅ 已生成: 01_label_distribution.png")

print("\n" + "=" * 60)
print("【2. 时间戳跨度】")
print("=" * 60)
df['time_dt'] = pd.to_datetime(df['timestamp'], unit='s')
print(f"  最早时间: {df['time_dt'].min()}")
print(f"  最晚时间: {df['time_dt'].max()}")
print(f"  时间跨度: {df['time_dt'].max() - df['time_dt'].min()}")

# 图2：时间分布
fig, ax = plt.subplots(figsize=(12, 4))
df['time_dt'].hist(bins=30, ax=ax, color='steelblue', edgecolor='white')
ax.set_title('样本时间分布')
ax.set_xlabel('时间')
ax.set_ylabel('样本数')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('02_time_distribution.png', dpi=150)
print("  ✅ 已生成: 02_time_distribution.png")

print("\n" + "=" * 60)
print("【3. 特征维度概览】")
print("=" * 60)
int_cols = [c for c in df.columns if 'int_feats' in c and df[c].dtype in ['int64', 'int32']]
seq_cols = [c for c in df.columns if 'seq_' in c]
list_cols = [c for c in df.columns if df[c].dtype == 'object']

print(f"  标量整数稀疏特征: {len(int_cols)} 列")
print(f"  数组/序列特征: {len(list_cols)} 列")
print(f"  领域行为序列: {len(seq_cols)} 列")

print("\n【4. 稀疏特征基数统计】")
card = {}
for col in int_cols:
    card[col] = df[col].nunique()
top = sorted(card.items(), key=lambda x: x[1], reverse=True)[:10]

print("  基数最高的前10个特征:")
for col, val in top[:10]:
    print(f"    {col}: {val} 个唯一值")

print(f"\n  基数分布统计:")
card_values = list(card.values())
print(f"    最小基数: {min(card_values)}")
print(f"    最大基数: {max(card_values)}")
print(f"    平均基数: {sum(card_values)/len(card_values):.1f}")

# 图3：基数分布
fig, ax = plt.subplots(figsize=(12, 5))
pd.Series(card).hist(bins=30, ax=ax, color='coral', edgecolor='white')
ax.set_title('稀疏特征基数分布')
ax.set_xlabel('唯一值数量（基数）')
ax.set_ylabel('特征数量')
plt.tight_layout()
plt.savefig('03_cardinality.png', dpi=150)
print("  ✅ 已生成: 03_cardinality.png")

print("\n【5. 序列特征长度分布】")
print("  （前5个序列特征）")
for col in seq_cols[:5]:
    lens = df[col].apply(lambda x: len(x) if isinstance(x, list) else 0)
    print(f"    {col}:")
    print(f"      平均长度={lens.mean():.1f}, 最大={lens.max()}, 空序列占比={(lens==0).mean()*100:.1f}%")

# 图4：序列长度分布
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for idx, col in enumerate(seq_cols[:6]):
    ax = axes[idx // 3, idx % 3]
    lens = df[col].apply(lambda x: len(x) if isinstance(x, list) else 0)
    lens = lens[lens > 0]
    if len(lens) > 0:
        lens.hist(bins=20, ax=ax, color='mediumseagreen', edgecolor='white')
        ax.set_title(f'{col}\n(有效样本: {len(lens)})')
        ax.set_xlabel('序列长度')
        ax.set_ylabel('频数')
    else:
        ax.set_title(f'{col}\n(全部为空)')
plt.tight_layout()
plt.savefig('04_seq_length.png', dpi=150)
print("  ✅ 已生成: 04_seq_length.png")

print("\n【6. 缺失值检查】")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_cols = missing_pct[missing_pct > 0]
if len(missing_cols) > 0:
    print(f"  发现 {len(missing_cols)} 列存在缺失值:")
    print(missing_cols.sort_values(ascending=False).head(10))
else:
    print("  ✅ 数据无缺失值（Null）")

print("\n" + "=" * 60)
print("🎉 EDA 分析完成！")
print("📊 生成了 4 张统计图：")
print("   01_label_distribution.png")
print("   02_time_distribution.png")
print("   03_cardinality.png")
print("   04_seq_length.png")
print("=" * 60)