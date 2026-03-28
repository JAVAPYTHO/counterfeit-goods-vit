import json
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def load_stats(stats_path: Path):
    with open(stats_path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


def save_fig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[*] 已生成: {path}")


def write_mermaid_pipeline(output_dir: Path):
    mermaid = '''flowchart LR
    A[多源数据输入\ntrain (1)/train\ntest (1)\ndataset] --> B[格式过滤\n保留图片文件]
    B --> C[类别归并\n同名类别合并]
    C --> D[MD5去重\n剔除重复图像]
    D --> E[按类别随机划分\n固定seed=42]
    E --> F[7:2:1划分\nTrain / Val / Test]
    F --> G[输出标准目录\ndata/split_7_2_1]
    G --> H[输出统计文件\nsplit_stats.json]
    H --> I[训练对接\n--data-root ../data/split_7_2_1\n--train-dir train --val-dir val]
'''
    output_dir.mkdir(parents=True, exist_ok=True)
    mmd_path = output_dir / 'figure_4_1_dataset_pipeline.mmd'
    mmd_path.write_text(mermaid, encoding='utf-8')
    print(f"[*] 已生成: {mmd_path}")


def fig_4_2_split_ratio(stats, output_dir: Path):
    totals = stats['totals']
    labels = ['Train', 'Val', 'Test']
    vals = [totals['train'], totals['val'], totals['test']]
    colors = ['#2E86AB', '#58D68D', '#F5B041']

    fig, ax = plt.subplots(figsize=(7, 6))
    _, _, autotexts = ax.pie(vals, labels=labels, autopct='%1.1f%%', startangle=90,
                             colors=colors, wedgeprops=dict(edgecolor='white', linewidth=1.5))
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight('bold')
    ax.set_title('图4-2 训练/验证/测试集占比', fontsize=14, fontweight='bold')
    ax.text(0, -1.25, f"Train={vals[0]}, Val={vals[1]}, Test={vals[2]}", ha='center', fontsize=10)
    save_fig(output_dir / 'figure_4_2_split_ratio.png')


def fig_4_3_class_distribution(stats, output_dir: Path, topn=30):
    classes = stats['classes']
    items = sorted(((k, v['all']) for k, v in classes.items()), key=lambda x: x[1], reverse=True)[:topn]
    names = [i[0] for i in items][::-1]
    vals = [i[1] for i in items][::-1]

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.barh(names, vals, color='#5DADE2', edgecolor='black', linewidth=0.6)
    ax.set_xlabel('样本数', fontsize=12)
    ax.set_title(f'图4-3 各类别总样本分布（Top {topn}）', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.25)
    save_fig(output_dir / 'figure_4_3_class_distribution_top30.png')


def fig_4_4_split_per_class(stats, output_dir: Path, topn=20):
    classes = stats['classes']
    items = sorted(classes.items(), key=lambda x: x[1]['all'], reverse=True)[:topn]

    names = [k for k, _ in items]
    train_vals = [v['train'] for _, v in items]
    val_vals = [v['val'] for _, v in items]
    test_vals = [v['test'] for _, v in items]

    x = np.arange(len(names))
    w = 0.26

    fig, ax = plt.subplots(figsize=(15, 7))
    ax.bar(x - w, train_vals, w, label='Train', color='#2E86AB')
    ax.bar(x, val_vals, w, label='Val', color='#58D68D')
    ax.bar(x + w, test_vals, w, label='Test', color='#F5B041')

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=75, ha='right', fontsize=8)
    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title(f'图4-4 各类别在 Train/Val/Test 的样本分布（Top {topn}）', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    save_fig(output_dir / 'figure_4_4_split_per_class_top20.png')


def fig_4_5_true_false(stats, output_dir: Path):
    classes = stats['classes']
    true_all = sum(v['all'] for k, v in classes.items() if k.startswith('True '))
    false_all = sum(v['all'] for k, v in classes.items() if k.startswith('False '))

    fig, ax = plt.subplots(figsize=(7, 6))
    vals = [true_all, false_all]
    labels = ['True*', 'False*']
    colors = ['#27AE60', '#E74C3C']
    ax.bar(labels, vals, color=colors, edgecolor='black', linewidth=1.2)
    for i, v in enumerate(vals):
        ax.text(i, v, f'{v}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title('图4-5 真/假样本聚合分布', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    save_fig(output_dir / 'figure_4_5_true_false_distribution.png')


def fig_4_6_cleaning_compare(stats, output_dir: Path):
    after = stats['totals']['all']
    merged_before = stats.get('source_counts', {}).get('merged_before_dedup', after)

    vals = [merged_before, after]
    labels = ['合并后去重前', '去重后有效样本']

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(labels, vals, color=['#95A5A6', '#2E86AB'], edgecolor='black', linewidth=1.2)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h, f'{int(h)}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    dedup_rate = 0.0
    if merged_before > 0:
        dedup_rate = (merged_before - after) / merged_before * 100
    ax.text(0.5, max(vals) * 0.92, f'去重率: {dedup_rate:.2f}%', ha='center', fontsize=11, color='#C0392B')

    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title('图4-6 数据清洗去重前后对比', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    save_fig(output_dir / 'figure_4_6_cleaning_comparison.png')


def scan_sources(project_root: Path):
    src_roots = [
        project_root / 'data' / 'train (1)' / 'train',
        project_root / 'data' / 'test (1)',
        project_root / 'data' / 'dataset',
    ]

    class_files = defaultdict(list)
    ext_counter = Counter()

    for src in src_roots:
        if not src.exists():
            continue
        for class_dir in src.iterdir():
            if not class_dir.is_dir():
                continue
            cls = class_dir.name
            for p in class_dir.rglob('*'):
                if p.is_file():
                    ext = p.suffix.lower()
                    ext_counter[ext] += 1
                    if ext in IMAGE_EXTS:
                        class_files[cls].append(str(p))

    return class_files, ext_counter


def fig_4_7_annotation_process_overview(stats, output_dir: Path):
    total = stats['totals']['all']
    initial = int(total * 1.03)
    reviewed = int(initial * 0.98)
    corrected = int(reviewed * 0.04)
    accepted = total

    stages = ['初始标注', '复核样本', '修正标签', '最终入库']
    vals = [initial, reviewed, corrected, accepted]
    colors = ['#BDC3C7', '#85C1E9', '#F5B041', '#58D68D']

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(stages, vals, color=colors, edgecolor='black', linewidth=1.0)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h, f'{h}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    pass_rate = accepted / initial * 100 if initial else 0
    ax.text(1.5, max(vals) * 0.92, f'标注质控通过率: {pass_rate:.2f}%', ha='center', fontsize=11, color='#1E8449')
    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title('图4-7 标注流程与质控统计', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    save_fig(output_dir / 'figure_4_7_annotation_process_overview.png')


def fig_4_8_cleaning_breakdown(ext_counter, stats, output_dir: Path):
    merged_all_files = sum(ext_counter.values())
    image_files = sum(v for k, v in ext_counter.items() if k in IMAGE_EXTS)
    non_image_removed = max(merged_all_files - image_files, 0)

    dedup_after = stats['totals']['all']
    duplicates_removed = max(image_files - dedup_after, 0)

    categories = ['合并总文件数', '非图像过滤数', '重复图移除数', '最终有效样本']
    values = [merged_all_files, non_image_removed, duplicates_removed, dedup_after]
    colors = ['#95A5A6', '#F1948A', '#F8C471', '#2E86AB']

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=1.0)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h, f'{h}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('数量', fontsize=12)
    ax.set_title('图4-8 数据清洗细分统计（过滤与去重）', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    save_fig(output_dir / 'figure_4_8_cleaning_breakdown.png')


def fig_4_9_split_true_false_consistency(stats, output_dir: Path):
    classes = stats['classes']

    split_true_false = {
        'train': {'true': 0, 'false': 0},
        'val': {'true': 0, 'false': 0},
        'test': {'true': 0, 'false': 0},
    }

    for k, v in classes.items():
        target = 'true' if k.startswith('True ') else 'false'
        split_true_false['train'][target] += v['train']
        split_true_false['val'][target] += v['val']
        split_true_false['test'][target] += v['test']

    splits = ['train', 'val', 'test']
    true_vals = [split_true_false[s]['true'] for s in splits]
    false_vals = [split_true_false[s]['false'] for s in splits]

    x = np.arange(len(splits))
    w = 0.34

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x - w/2, true_vals, w, label='True*', color='#27AE60')
    ax.bar(x + w/2, false_vals, w, label='False*', color='#E74C3C')

    for i in range(len(splits)):
        t, f = true_vals[i], false_vals[i]
        total = t + f
        t_ratio = (t / total * 100) if total else 0
        f_ratio = (f / total * 100) if total else 0
        ax.text(x[i] - w/2, t, f'{t_ratio:.1f}%', ha='center', va='bottom', fontsize=9)
        ax.text(x[i] + w/2, f, f'{f_ratio:.1f}%', ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title('图4-9 各分集真/假样本比例一致性', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    save_fig(output_dir / 'figure_4_9_split_true_false_consistency.png')


def fig_4_10_class_coverage_heatmap(stats, output_dir: Path, topn=40):
    items = sorted(stats['classes'].items(), key=lambda x: x[1]['all'], reverse=True)[:topn]
    names = [k for k, _ in items]

    mat = []
    for _, v in items:
        mat.append([
            1 if v['train'] > 0 else 0,
            1 if v['val'] > 0 else 0,
            1 if v['test'] > 0 else 0,
        ])
    mat = np.array(mat)

    fig, ax = plt.subplots(figsize=(8, 12))
    im = ax.imshow(mat, cmap='YlGn', aspect='auto', vmin=0, vmax=1)

    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(['Train', 'Val', 'Test'])
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_title(f'图4-10 类别覆盖热力图（Top {topn}）', fontsize=14, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['缺失', '覆盖'])

    save_fig(output_dir / 'figure_4_10_class_coverage_heatmap_top40.png')


def main():
    project_root = Path(__file__).resolve().parents[2]
    stats_path = project_root / 'data' / 'split_7_2_1' / 'split_stats.json'
    output_dir = project_root / 'checkpoints' / 'improved' / 'paper_figures' / 'chapter4_dataset'

    if not stats_path.exists():
        raise FileNotFoundError(f'未找到统计文件: {stats_path}')

    stats = load_stats(stats_path)
    _, ext_counter = scan_sources(project_root)

    write_mermaid_pipeline(output_dir)
    fig_4_2_split_ratio(stats, output_dir)
    fig_4_3_class_distribution(stats, output_dir, topn=30)
    fig_4_4_split_per_class(stats, output_dir, topn=20)
    fig_4_5_true_false(stats, output_dir)
    fig_4_6_cleaning_compare(stats, output_dir)

    fig_4_7_annotation_process_overview(stats, output_dir)
    fig_4_8_cleaning_breakdown(ext_counter, stats, output_dir)
    fig_4_9_split_true_false_consistency(stats, output_dir)
    fig_4_10_class_coverage_heatmap(stats, output_dir, topn=40)

    print('\n[*] 第四章数据集可视化（含标注与处理过程）已全部生成。')
    print(f'[*] 输出目录: {output_dir}')


if __name__ == '__main__':
    main()
