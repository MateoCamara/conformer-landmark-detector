"""
Generate paper-ready figures and LaTeX table fragments for Interspeech 2026 paper.

Outputs PDF figures to paper/figures/ and LaTeX fragments to paper/tables/.

Usage:
    python scripts/generate_paper_figures.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import librosa
import librosa.display
import torch
import torch.nn.functional as F

from src.data.textgrid_parser import IDX_TO_LANDMARK, LANDMARK_TO_IDX
from src.evaluation.post_processing import extract_landmarks_from_probs

# Paper formatting constants
SINGLE_COL_WIDTH = 3.25   # inches
DOUBLE_COL_WIDTH = 6.875  # inches
FONT_SIZE = 8
SMALL_FONT = 7

LANDMARK_NAMES = ['V', 'G', 'Sc', 'Sr', 'Fc', 'Fr', 'Nc', 'Nr']
LANDMARK_COLORS = {
    'V': '#e41a1c', 'G': '#ff7f00', 'Sc': '#4daf4a', 'Sr': '#377eb8',
    'Fc': '#984ea3', 'Fr': '#f781bf', 'Nc': '#a65628', 'Nr': '#999999'
}

# Experiment display names and grouping
EXPERIMENT_INFO = {
    'E1_single_multiclass': ('E1: Baseline', 'mel', 'weighted_ce'),
    'E2_per_category': ('E2: Per-category', 'mel', 'weighted_ce'),
    'E4_wav2vec2': ('E4: wav2vec2', 'wav2vec2', 'weighted_ce'),
    'E5_hubert': ('E5: HuBERT', 'hubert', 'weighted_ce'),
    'E6_hybrid': ('E6: Hybrid', 'hybrid', 'weighted_ce'),
    'E7_no_aug': ('E7: No augment.', 'mel', 'weighted_ce'),
    'E8_focal': ('E8: Focal loss', 'mel', 'focal'),
    'E9_hard_labels': ('E9: Hard labels', 'mel', 'weighted_ce'),
    'E10_no_weights': ('E10: No weights', 'mel', 'ce'),
    'E11_small': ('E11: Small', 'mel', 'weighted_ce'),
    'E12_large': ('E12: Large', 'mel', 'weighted_ce'),
    'E13_vcv_only': ('E13: VCV only', 'mel', 'weighted_ce'),
    'E14_words_only': ('E14: Words only', 'mel', 'weighted_ce'),
    'E15_pretrain_synthetic': ('E15: Pretrain synth.', 'mel', 'weighted_ce'),
}

# Main systems for Table 2 (Results section)
TABLE2_MAIN_EXPS = [
    ('E1_single_multiclass', 'Baseline (mel)'),
    ('E5_hubert', 'HuBERT'),
    ('E6_hybrid', 'Hybrid (mel+wav2vec2)'),
]
TABLE2_REF_EXPS = [
    ('E9_hard_labels', 'Hard labels (reference)'),
]

# Experiments shown in reduced heatmap (Fig 4a)
HEATMAP_EXPS = [
    'E1_single_multiclass',
    'E5_hubert',
    'E6_hybrid',
    'E9_hard_labels',
]


def setup_matplotlib():
    """Configure matplotlib for paper-quality figures."""
    plt.rcParams.update({
        'font.size': FONT_SIZE,
        'font.family': 'serif',
        'axes.labelsize': FONT_SIZE,
        'axes.titlesize': FONT_SIZE,
        'xtick.labelsize': SMALL_FONT,
        'ytick.labelsize': SMALL_FONT,
        'legend.fontsize': SMALL_FONT,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        'axes.grid': False,
        'grid.alpha': 0.3,
    })


def load_all_eval_results(outputs_dir):
    """Load landmark_eval.json from all experiments."""
    results = {}
    for exp_dir in sorted(outputs_dir.iterdir()):
        eval_path = exp_dir / 'landmark_eval.json'
        if eval_path.exists():
            with open(eval_path) as f:
                results[exp_dir.name] = json.load(f)
    return results


def figure1_dataset_overview(eda_stats, project_root, fig_dir):
    """Figure 1: Dataset overview - landmark distribution + sample spectrogram."""
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_COL_WIDTH, 2.2),
                             gridspec_kw={'height_ratios': [1, 1.2]})

    # (a) Landmark type distribution
    ax = axes[0]
    counts = eda_stats['landmark_counts']
    total = sum(counts.values())
    names = LANDMARK_NAMES
    vals = [counts.get(n, 0) for n in names]
    colors = [LANDMARK_COLORS[n] for n in names]

    bars = ax.bar(names, vals, color=colors, edgecolor='black', linewidth=0.3)
    for bar, val in zip(bars, vals):
        pct = val / total * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{pct:.0f}%', ha='center', va='bottom', fontsize=5.5)
    ax.set_ylabel('Count')
    ax.set_title('(a) Landmark type distribution', fontsize=FONT_SIZE, loc='left')
    ax.set_ylim(0, max(vals) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # (b) Sample spectrogram with landmarks
    ax = axes[1]
    wav_dir = project_root / 'dataset' / 'wav'
    tg_dir = project_root / 'dataset' / 'textGrid'

    from src.data.textgrid_parser import extract_landmarks
    sample_file = None
    for wav_file in sorted(wav_dir.glob('*.wav')):
        if wav_file.stem.startswith('ww_'):
            continue
        tg_file = tg_dir / f'{wav_file.stem}.TextGrid'
        if tg_file.exists():
            lms = extract_landmarks(str(tg_file), valid_only=True)
            types = set(lm.label for lm in lms)
            if len(types) >= 3 and len(lms) >= 4:
                sample_file = wav_file
                sample_lms = lms
                break

    if sample_file:
        y, sr = librosa.load(str(sample_file), sr=16000)
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=400, hop_length=160)), ref=np.max)
        librosa.display.specshow(D, sr=sr, hop_length=160, x_axis='time', y_axis='hz', ax=ax, cmap='magma')

        for lm in sample_lms:
            color = LANDMARK_COLORS.get(lm.label, 'white')
            ax.axvline(lm.time, color='white', linewidth=0.8, alpha=0.9)
            ax.text(lm.time, 7800, lm.label, fontsize=5, color='white', ha='center', va='top',
                    bbox=dict(boxstyle='round,pad=0.1', facecolor=color, alpha=0.8, linewidth=0))

        ax.set_title(f'(b) Spectrogram: {sample_file.stem}', fontsize=FONT_SIZE, loc='left')
        ax.set_ylim(0, 8000)
    else:
        ax.text(0.5, 0.5, 'No sample file found', ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout(h_pad=0.8)
    fig.savefig(fig_dir / 'fig1_dataset_overview.pdf')
    plt.close()
    print("Generated: fig1_dataset_overview.pdf")


def figure2_example_prediction(project_root, fig_dir):
    """Figure 2: Example prediction showing spectrogram + probs + landmarks.

    Moved from old Figure 4 to higher position for impact.
    """
    from src.utils.config import load_config
    from src.data.dataset import LandmarkDataset, load_split
    from src.models.classifier import LandmarkClassifier

    exp_dir = project_root / 'outputs' / 'E1_single_multiclass'
    config = load_config(str(exp_dir / 'config.yaml'))

    # Load model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(exp_dir / 'best_model.pt', map_location=device, weights_only=False)
    model = LandmarkClassifier(
        input_dim=config.model.input_dim, d_model=config.model.d_model,
        num_layers=config.model.num_layers, num_heads=config.model.num_heads,
        d_ff=config.model.d_ff, conv_kernel_size=config.model.conv_kernel_size,
        num_classes=config.model.num_classes, dropout=config.model.dropout,
        attention_dropout=config.model.attention_dropout, classifier_dropout=config.model.classifier_dropout,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device).eval()

    # Load test data
    _, test_stems = load_split(str(exp_dir / 'data_split.json'))
    mel_config = {
        'sample_rate': config.mel.sample_rate, 'n_mels': config.mel.n_mels,
        'n_fft': config.mel.n_fft, 'hop_length': config.mel.hop_length,
    }
    dataset = LandmarkDataset(
        wav_dir=project_root / config.data.wav_dir,
        textgrid_dir=project_root / config.data.textgrid_dir,
        file_list=test_stems, mel_config=mel_config, return_metadata=True,
    )

    # Find a good example (VCV with multiple landmarks)
    best_idx, best_lm_count = 0, 0
    for idx in range(min(len(dataset), 50)):
        _, _, meta = dataset[idx]
        if not meta['file_stem'].startswith('ww_') and meta['num_landmarks'] > best_lm_count:
            best_lm_count = meta['num_landmarks']
            best_idx = idx

    features, labels, metadata = dataset[best_idx]
    file_stem = metadata['file_stem']

    with torch.no_grad():
        logits = model(features.unsqueeze(0).to(device))
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    pred_lms = extract_landmarks_from_probs(
        torch.tensor(probs).unsqueeze(0), threshold=0.5, min_distance_frames=3,
    )[0]
    true_lms = metadata['landmarks']

    # Load audio for spectrogram
    wav_path = project_root / 'dataset' / 'wav' / f'{file_stem}.wav'
    y, sr = librosa.load(str(wav_path), sr=16000)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=400, hop_length=160)), ref=np.max)

    num_frames = min(probs.shape[0], metadata['num_frames'])
    frame_times = np.arange(num_frames) * 0.01

    fig, axes = plt.subplots(3, 1, figsize=(SINGLE_COL_WIDTH, 2.8),
                             gridspec_kw={'height_ratios': [1, 1, 0.6]})

    # Spectrogram
    ax = axes[0]
    librosa.display.specshow(D, sr=sr, hop_length=160, x_axis='time', y_axis='hz', ax=ax, cmap='magma')
    for t, cls in true_lms:
        cls_name = IDX_TO_LANDMARK.get(cls, '?')
        ax.axvline(t, color='white', linewidth=0.6, alpha=0.8)
        ax.text(t, 7500, cls_name, fontsize=4.5, color='white', ha='center', va='top',
                bbox=dict(boxstyle='round,pad=0.1', facecolor=LANDMARK_COLORS.get(cls_name, 'gray'),
                          alpha=0.8, linewidth=0))
    ax.set_ylim(0, 8000)
    ax.set_title(f'(a) Spectrogram with ground truth: {file_stem}', fontsize=FONT_SIZE, loc='left')

    # Probability curves
    ax = axes[1]
    for cls_idx, cls_name in enumerate(LANDMARK_NAMES, 1):
        color = LANDMARK_COLORS[cls_name]
        ax.plot(frame_times, probs[:num_frames, cls_idx], color=color, label=cls_name, linewidth=0.8, alpha=0.85)
    ax.axhline(0.5, color='black', linestyle=':', linewidth=0.5, alpha=0.5)
    ax.set_ylabel('P(class)')
    ax.set_ylim(0, 1)
    ax.set_xlim(0, frame_times[-1])
    ax.legend(ncol=4, loc='upper right', fontsize=4.5, framealpha=0.7, columnspacing=0.5)
    ax.set_title('(b) Class probability curves', fontsize=FONT_SIZE, loc='left')

    # Predicted vs ground truth landmarks (timeline)
    ax = axes[2]
    ax.set_xlim(0, frame_times[-1])
    ax.set_ylim(-0.5, 1.5)

    for t, cls in true_lms:
        cls_name = IDX_TO_LANDMARK.get(cls, '?')
        color = LANDMARK_COLORS.get(cls_name, 'gray')
        ax.plot(t, 1.0, 'v', color=color, markersize=5, markeredgecolor='black', markeredgewidth=0.3)

    for t, cls, conf in pred_lms:
        cls_name = IDX_TO_LANDMARK.get(cls, '?')
        color = LANDMARK_COLORS.get(cls_name, 'gray')
        ax.plot(t, 0.0, '^', color=color, markersize=5, markeredgecolor='black', markeredgewidth=0.3)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Pred', 'True'], fontsize=SMALL_FONT)
    ax.set_xlabel('Time (s)')
    ax.set_title('(c) Predicted vs ground truth', fontsize=FONT_SIZE, loc='left')
    ax.axhline(0.5, color='gray', linewidth=0.3, alpha=0.5)

    plt.tight_layout(h_pad=0.5)
    fig.savefig(fig_dir / 'fig2_example_prediction.pdf')
    plt.close()
    print("Generated: fig2_example_prediction.pdf")


def figure3_softlabel_impact(eval_results, fig_dir):
    """Figure 3: Soft-label impact — F1 vs tolerance for soft vs hard labels."""
    e1_key = 'E1_single_multiclass'
    e9_key = 'E9_hard_labels'
    if e1_key not in eval_results or e9_key not in eval_results:
        print("Skipping figure 3: E1 or E9 results not found")
        return

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 1.8))

    tolerances = [10, 20, 30, 40, 50]
    for exp_key, label, color, marker in [
        (e1_key, 'Soft labels', '#1f77b4', 's'),
        (e9_key, 'Hard labels', '#d62728', 'x'),
    ]:
        r = eval_results[exp_key]
        f1s = []
        for tol in tolerances:
            key = f'metrics_{tol}ms'
            if key in r:
                f1s.append(r[key]['macro_avg']['f1'])
            else:
                f1s.append(0)
        ax.plot(tolerances, f1s, label=label, color=color, marker=marker,
                markersize=5, linewidth=1.5)

    ax.set_xlabel('Tolerance (ms)')
    ax.set_ylabel('Macro F1')
    ax.set_ylim(0.4, 1.0)
    ax.set_xticks(tolerances)
    ax.legend(fontsize=SMALL_FONT, loc='lower right', framealpha=0.8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(fig_dir / 'fig3_softlabel_impact.pdf')
    plt.close()
    print("Generated: fig3_softlabel_impact.pdf")


def figure4_perclass_analysis(eval_results, fig_dir):
    """Figure 4: Two-panel per-class analysis.

    (a) Reduced heatmap with 4 key experiments (E1, E5, E6, E9).
    (b) Timing error boxplot (unchanged content, from E5).
    """
    # (a) Reduced heatmap
    available = [e for e in HEATMAP_EXPS if e in eval_results]
    if not available:
        print("Skipping figure 4: no eval results found")
        return

    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_COL_WIDTH, 3.0),
                             gridspec_kw={'height_ratios': [1, 1.2]})

    # Panel (a): Heatmap
    ax = axes[0]
    data = np.zeros((len(available), len(LANDMARK_NAMES)))
    y_labels = []
    for i, exp in enumerate(available):
        info = EXPERIMENT_INFO.get(exp, (exp, '', ''))
        y_labels.append(info[0])
        m20 = eval_results[exp]['metrics_20ms']
        for j, cls in enumerate(LANDMARK_NAMES):
            data[i, j] = m20[cls]['f1']

    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            color = 'white' if val < 0.4 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=5.5, color=color)

    ax.set_xticks(np.arange(len(LANDMARK_NAMES)))
    ax.set_xticklabels(LANDMARK_NAMES)
    ax.set_yticks(np.arange(len(available)))
    ax.set_yticklabels(y_labels, fontsize=6)
    ax.set_title('(a) Per-class F1@20ms', fontsize=FONT_SIZE, loc='left')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('F1', fontsize=SMALL_FONT)
    cbar.ax.tick_params(labelsize=5.5)

    # Panel (b): Timing error boxplot
    ax = axes[1]
    e5_key = 'E5_hubert'
    if e5_key in eval_results and 'timing_errors' in eval_results[e5_key]:
        timing = eval_results[e5_key]['timing_errors']
        box_data = []
        box_labels = []
        for cls in LANDMARK_NAMES:
            if cls in timing and len(timing[cls]) > 0:
                box_data.append(timing[cls])
                box_labels.append(cls)

        if box_data:
            bp = ax.boxplot(box_data, labels=box_labels, showfliers=True,
                           flierprops=dict(marker='.', markersize=2, alpha=0.3),
                           medianprops=dict(color='red', linewidth=1.2),
                           boxprops=dict(linewidth=0.8),
                           whiskerprops=dict(linewidth=0.8))
            ax.axhline(0, color='gray', linewidth=0.5, linestyle='--', alpha=0.5)
            ax.set_ylabel('Timing error (ms)')
            ax.set_title('(b) Timing error distribution (E5: HuBERT)', fontsize=FONT_SIZE, loc='left')
        else:
            ax.text(0.5, 0.5, 'No timing error data available', ha='center', va='center',
                    transform=ax.transAxes, fontsize=SMALL_FONT)
    else:
        ax.text(0.5, 0.5, 'No timing error data for E5', ha='center', va='center',
                transform=ax.transAxes, fontsize=SMALL_FONT)

    plt.tight_layout(h_pad=0.8)
    fig.savefig(fig_dir / 'fig4_perclass_analysis.pdf')
    plt.close()
    print("Generated: fig4_perclass_analysis.pdf")


def generate_table1_dataset(eda_stats, tables_dir):
    """Table 1: Dataset statistics."""
    stats = eda_stats
    total_lm = stats['total_landmarks']
    duration_str = f"{stats['mean_duration']:.2f}"

    lines = [
        r"\begin{table}[t]",
        r"\caption{Dataset statistics.}",
        r"\label{tab:dataset}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"\textbf{Property} & \textbf{Value} \\",
        r"\midrule",
        f"Audio files & {stats['total_files']} \\\\",
        f"VCV syllables & {stats['vcv_syllables']} \\\\",
        f"Real words & {stats['real_words']} \\\\",
        f"Speakers & {len(stats['speaker_distribution'])} (f1, m1, m2) \\\\",
        f"Total landmarks & {total_lm:,} \\\\",
        f"Landmark types & 8 \\\\",
        f"Mean duration (s) & {duration_str} \\\\",
        f"Mean landmarks/file & {stats['mean_landmarks_per_file']:.1f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    with open(tables_dir / 'table1_dataset.tex', 'w') as f:
        f.write('\n'.join(lines))
    print("Generated: table1_dataset.tex")


def generate_table2_main_results(eval_results, tables_dir):
    """Table 2: Main results - 3 main systems + E9 reference below midrule."""
    all_exps = TABLE2_MAIN_EXPS + TABLE2_REF_EXPS

    # Find best per-class values among main experiments only (not reference)
    best_per_class = {}
    for cls in LANDMARK_NAMES:
        best_per_class[cls] = max(
            round(eval_results[exp]['metrics_20ms'][cls]['f1'], 2)
            for exp, _ in TABLE2_MAIN_EXPS if exp in eval_results
        )
    best_macro = max(
        round(eval_results[exp]['metrics_20ms']['macro_avg']['f1'], 2)
        for exp, _ in TABLE2_MAIN_EXPS if exp in eval_results
    )
    best_f30 = max(
        round(eval_results[exp]['metrics_30ms']['macro_avg']['f1'], 2)
        for exp, _ in TABLE2_MAIN_EXPS if exp in eval_results
    )

    lines = [
        r"\begin{table*}[t]",
        r"\caption{Main results: per-class F1 at 20\,ms tolerance. Best per-column values in bold. "
        r"E9 (hard labels) shown as reference.}",
        r"\label{tab:results}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llcccccccccc}",
        r"\toprule",
        r"\textbf{ID} & \textbf{Experiment} & \textbf{V} & \textbf{G} & \textbf{Sc} & \textbf{Sr}"
        r" & \textbf{Fc} & \textbf{Fr} & \textbf{Nc} & \textbf{Nr} & \textbf{Macro} & \textbf{F1@30} \\",
        r"\midrule",
    ]

    for idx, (exp, name) in enumerate(all_exps):
        if exp not in eval_results:
            continue

        # Add midrule before reference experiments
        if idx == len(TABLE2_MAIN_EXPS):
            lines.append(r"\midrule")

        r = eval_results[exp]
        m20 = r['metrics_20ms']
        eid = exp.split('_')[0]

        cells = []
        for cls in LANDMARK_NAMES:
            val = m20[cls]['f1']
            val_2dp = round(val, 2)
            if val_2dp == best_per_class[cls]:
                cells.append(f"\\textbf{{{val:.2f}}}")
            else:
                cells.append(f"{val:.2f}")

        macro = m20['macro_avg']['f1']
        f30 = r['metrics_30ms']['macro_avg']['f1']
        macro_str = f"\\textbf{{{macro:.2f}}}" if round(macro, 2) == best_macro else f"{macro:.2f}"
        f30_str = f"\\textbf{{{f30:.2f}}}" if round(f30, 2) == best_f30 else f"{f30:.2f}"

        line = f"{eid} & {name} & " + " & ".join(cells) + f" & {macro_str} & {f30_str} \\\\"
        lines.append(line)

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    with open(tables_dir / 'table2_main_results.tex', 'w') as f:
        f.write('\n'.join(lines))
    print("Generated: table2_main_results.tex")


def generate_table3_ablation(eval_results, tables_dir):
    """Table 3: Ablation summary — E5, E6, E9 removed (now in Table 2)."""
    if 'E1_single_multiclass' not in eval_results:
        print("Skipping table 3: E1 results not found")
        return

    baseline_f1 = eval_results['E1_single_multiclass']['metrics_20ms']['macro_avg']['f1']

    # Grouped ablations (E5/HuBERT, E6/Hybrid, E9/Hard labels removed — now in Table 2)
    groups = [
        ('Loss', [('E8_focal', 'Focal loss'), ('E10_no_weights', 'No class weights')]),
        ('Features', [('E4_wav2vec2', 'wav2vec2')]),
        ('Capacity', [('E11_small', 'Small model'), ('E12_large', 'Large model')]),
        ('Architecture', [('E2_per_category', 'Per-category')]),
        ('Data', [('E13_vcv_only', 'VCV only'), ('E14_words_only', 'Words only')]),
        ('Augmentation', [('E7_no_aug', 'No augmentation')]),
        ('Transfer', [('E15_pretrain_synthetic', 'Synth. pretrain')]),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\caption{Ablation study grouped by factor, relative to E1 baseline (F1@20ms = "
        + f"{baseline_f1:.3f}" + r").}",
        r"\label{tab:ablation}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{Category} & \textbf{Variant} & \textbf{F1@20ms} & \textbf{$\Delta$} \\",
        r"\midrule",
    ]

    for gi, (category, experiments) in enumerate(groups):
        for ei, (exp, desc) in enumerate(experiments):
            if exp not in eval_results:
                continue
            f1 = eval_results[exp]['metrics_20ms']['macro_avg']['f1']
            delta = f1 - baseline_f1
            delta_str = f"+{delta:.3f}" if delta >= 0 else f"{delta:.3f}"
            cat_str = category if ei == 0 else ""
            lines.append(f"{cat_str} & {desc} & {f1:.3f} & {delta_str} \\\\")
        if gi < len(groups) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    with open(tables_dir / 'table3_ablation.tex', 'w') as f:
        f.write('\n'.join(lines))
    print("Generated: table3_ablation.tex")


def generate_table4_prior_work(tables_dir):
    """Table 4: Comparison with prior landmark detection systems."""
    lines = [
        r"\begin{table}[t]",
        r"\caption{Comparison with prior landmark detection systems. Direct comparison "
        r"is limited by differences in corpora, landmark inventories, and evaluation protocols.}",
        r"\label{tab:prior_work}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccl}",
        r"\toprule",
        r"\textbf{System} & \textbf{Types} & \textbf{Metric} & \textbf{Approach} \\",
        r"\midrule",
        r"Liu~\cite{liu1996landmark} & 6 & 73\% acc. & Rule-based \\",
        r"Howitt~\cite{howitt2000automatic} & V only & 90\% rec. & NN + formants \\",
        r"Jansen~\cite{jansen2008landmark} & 6 & 80\% acc. & Wavelet + SVM \\",
        r"\midrule",
        r"Ours (E5) & 8 & 0.77 F1 & Conformer + HuBERT \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    with open(tables_dir / 'table4_prior_work.tex', 'w') as f:
        f.write('\n'.join(lines))
    print("Generated: table4_prior_work.tex")


def main():
    setup_matplotlib()

    project_root = Path(__file__).parent.parent
    outputs_dir = project_root / 'outputs'
    fig_dir = project_root / 'paper' / 'figures'
    tables_dir = project_root / 'paper' / 'tables'

    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading evaluation results...")
    eval_results = load_all_eval_results(outputs_dir)
    print(f"  Found {len(eval_results)} experiments with eval results")

    eda_path = outputs_dir / 'eda' / 'eda_stats.json'
    eda_stats = {}
    if eda_path.exists():
        with open(eda_path) as f:
            eda_stats = json.load(f)

    # Generate figures
    print("\n--- Generating Figures ---")
    if eda_stats:
        figure1_dataset_overview(eda_stats, project_root, fig_dir)

    try:
        figure2_example_prediction(project_root, fig_dir)
    except Exception as e:
        print(f"Warning: Could not generate figure 2: {e}")

    figure3_softlabel_impact(eval_results, fig_dir)
    figure4_perclass_analysis(eval_results, fig_dir)

    # Generate tables
    print("\n--- Generating Tables ---")
    if eda_stats:
        generate_table1_dataset(eda_stats, tables_dir)
    generate_table2_main_results(eval_results, tables_dir)
    generate_table3_ablation(eval_results, tables_dir)
    generate_table4_prior_work(tables_dir)

    print(f"\nAll outputs saved to:")
    print(f"  Figures: {fig_dir}")
    print(f"  Tables:  {tables_dir}")


if __name__ == '__main__':
    main()
