"""
Exploratory Data Analysis for Acoustic Landmark Detection Dataset.

Generates statistics and visualizations for the landmark dataset.
Outputs are saved to outputs/eda/
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from tqdm import tqdm
import json

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    print("Warning: librosa not installed. Audio analysis will be skipped.")

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

from src.data.textgrid_parser import (
    extract_landmarks,
    extract_word_info,
    get_duration,
    parse_filename,
    VALID_LANDMARKS,
    LANDMARK_CATEGORIES
)


def setup_output_dir(output_dir: Path):
    """Create output directory if it doesn't exist."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_audio_info(wav_path: Path) -> dict:
    """Get audio file information."""
    info = {
        'duration': None,
        'sample_rate': None,
        'channels': None
    }

    if SOUNDFILE_AVAILABLE:
        try:
            with sf.SoundFile(str(wav_path)) as f:
                info['duration'] = len(f) / f.samplerate
                info['sample_rate'] = f.samplerate
                info['channels'] = f.channels
        except Exception as e:
            print(f"Error reading {wav_path}: {e}")

    return info


def analyze_landmarks(textgrid_dir: Path) -> dict:
    """Analyze landmark distribution across all files."""
    print("\n=== Analyzing Landmarks ===")

    textgrid_files = list(textgrid_dir.glob("*.TextGrid"))
    print(f"Found {len(textgrid_files)} TextGrid files")

    stats = {
        'total_files': len(textgrid_files),
        'files_with_landmarks': 0,
        'total_landmarks': 0,
        'landmark_counts': {lm: 0 for lm in VALID_LANDMARKS},
        'landmarks_per_file': [],
        'landmarks_per_file_by_type': defaultdict(list),
        'unknown_landmarks': defaultdict(int),
        'speaker_distribution': defaultdict(int),
        'utterance_types': defaultdict(int),
        'real_words': 0,
        'vcv_syllables': 0,
        'landmark_sequences': [],
        'inter_landmark_times': [],
        'landmark_times': {lm: [] for lm in VALID_LANDMARKS},
        'file_durations': []
    }

    for tg_file in tqdm(textgrid_files, desc="Processing TextGrid files"):
        try:
            # Extract landmarks
            landmarks = extract_landmarks(str(tg_file), valid_only=True)

            # Parse filename
            file_info = parse_filename(tg_file.name)

            # Update speaker/utterance stats
            if file_info['speaker']:
                stats['speaker_distribution'][file_info['speaker']] += 1
            if file_info['is_real_word']:
                stats['real_words'] += 1
            else:
                stats['vcv_syllables'] += 1

            if file_info['utterance']:
                stats['utterance_types'][file_info['utterance']] += 1

            # Get duration
            duration = get_duration(str(tg_file))
            if duration > 0:
                stats['file_durations'].append(duration)

            # Landmark statistics
            if landmarks:
                stats['files_with_landmarks'] += 1
                stats['total_landmarks'] += len(landmarks)
                stats['landmarks_per_file'].append(len(landmarks))

                # Sequence of landmarks
                sequence = [lm.label for lm in landmarks]
                stats['landmark_sequences'].append(tuple(sequence))

                # Per-landmark stats
                landmark_count_this_file = defaultdict(int)
                for lm in landmarks:
                    stats['landmark_counts'][lm.label] += 1
                    landmark_count_this_file[lm.label] += 1
                    stats['landmark_times'][lm.label].append(lm.time)

                for lm_type, count in landmark_count_this_file.items():
                    stats['landmarks_per_file_by_type'][lm_type].append(count)

                # Inter-landmark times
                for i in range(1, len(landmarks)):
                    time_diff = landmarks[i].time - landmarks[i-1].time
                    stats['inter_landmark_times'].append(time_diff)

            # Check for unknown landmarks
            all_landmarks = extract_landmarks(str(tg_file), valid_only=False)
            for lm in all_landmarks:
                if lm.label not in VALID_LANDMARKS:
                    stats['unknown_landmarks'][lm.label] += 1

        except Exception as e:
            print(f"Error processing {tg_file}: {e}")
            continue

    return stats


def analyze_audio(wav_dir: Path, sample_size: int = 100) -> dict:
    """Analyze audio file characteristics."""
    print("\n=== Analyzing Audio Files ===")

    wav_files = list(wav_dir.glob("*.wav"))
    print(f"Found {len(wav_files)} WAV files")

    stats = {
        'total_files': len(wav_files),
        'durations': [],
        'sample_rates': set(),
        'channels': set()
    }

    # Sample for detailed analysis
    sample_files = wav_files[:sample_size] if len(wav_files) > sample_size else wav_files

    for wav_file in tqdm(sample_files, desc="Analyzing audio samples"):
        info = get_audio_info(wav_file)
        if info['duration']:
            stats['durations'].append(info['duration'])
        if info['sample_rate']:
            stats['sample_rates'].add(info['sample_rate'])
        if info['channels']:
            stats['channels'].add(info['channels'])

    return stats


def plot_landmark_distribution(stats: dict, output_dir: Path):
    """Plot landmark type distribution."""
    plt.figure(figsize=(12, 6))

    landmarks = list(VALID_LANDMARKS)
    counts = [stats['landmark_counts'][lm] for lm in landmarks]

    # Sort by count
    sorted_pairs = sorted(zip(landmarks, counts), key=lambda x: x[1], reverse=True)
    landmarks, counts = zip(*sorted_pairs)

    colors = plt.cm.Set3(np.linspace(0, 1, len(landmarks)))

    bars = plt.bar(landmarks, counts, color=colors, edgecolor='black')

    plt.xlabel('Landmark Type', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Landmark Distribution Across Dataset', fontsize=14)

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 str(count), ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'landmark_distribution.png', dpi=150)
    plt.close()
    print(f"Saved: landmark_distribution.png")


def plot_landmarks_per_file(stats: dict, output_dir: Path):
    """Plot histogram of landmarks per file."""
    plt.figure(figsize=(10, 6))

    plt.hist(stats['landmarks_per_file'], bins=20, color='steelblue',
             edgecolor='black', alpha=0.7)

    plt.xlabel('Number of Landmarks per File', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Landmarks per File', fontsize=14)

    mean_val = np.mean(stats['landmarks_per_file'])
    plt.axvline(mean_val, color='red', linestyle='--',
                label=f'Mean: {mean_val:.1f}')
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'landmarks_per_file.png', dpi=150)
    plt.close()
    print(f"Saved: landmarks_per_file.png")


def plot_speaker_distribution(stats: dict, output_dir: Path):
    """Plot speaker distribution."""
    if not stats['speaker_distribution']:
        return

    plt.figure(figsize=(8, 6))

    speakers = list(stats['speaker_distribution'].keys())
    counts = [stats['speaker_distribution'][s] for s in speakers]

    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'][:len(speakers)]

    plt.pie(counts, labels=speakers, autopct='%1.1f%%', colors=colors,
            explode=[0.02]*len(speakers))
    plt.title('Speaker Distribution (VCV Syllables)', fontsize=14)

    plt.tight_layout()
    plt.savefig(output_dir / 'speaker_distribution.png', dpi=150)
    plt.close()
    print(f"Saved: speaker_distribution.png")


def plot_file_type_distribution(stats: dict, output_dir: Path):
    """Plot real words vs VCV syllables distribution."""
    plt.figure(figsize=(8, 6))

    labels = ['VCV Syllables', 'Real Words']
    counts = [stats['vcv_syllables'], stats['real_words']]
    colors = ['#66b3ff', '#ff9999']

    plt.pie(counts, labels=labels, autopct='%1.1f%%', colors=colors,
            explode=[0.02, 0.02])
    plt.title('File Type Distribution', fontsize=14)

    plt.tight_layout()
    plt.savefig(output_dir / 'file_type_distribution.png', dpi=150)
    plt.close()
    print(f"Saved: file_type_distribution.png")


def plot_duration_histogram(stats: dict, output_dir: Path):
    """Plot audio duration histogram."""
    if not stats['file_durations']:
        return

    plt.figure(figsize=(10, 6))

    plt.hist(stats['file_durations'], bins=30, color='forestgreen',
             edgecolor='black', alpha=0.7)

    plt.xlabel('Duration (seconds)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Audio Duration Distribution', fontsize=14)

    mean_dur = np.mean(stats['file_durations'])
    plt.axvline(mean_dur, color='red', linestyle='--',
                label=f'Mean: {mean_dur:.2f}s')
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'duration_histogram.png', dpi=150)
    plt.close()
    print(f"Saved: duration_histogram.png")


def plot_inter_landmark_times(stats: dict, output_dir: Path):
    """Plot distribution of time gaps between consecutive landmarks."""
    if not stats['inter_landmark_times']:
        return

    plt.figure(figsize=(10, 6))

    times_ms = [t * 1000 for t in stats['inter_landmark_times']]  # Convert to ms

    plt.hist(times_ms, bins=50, color='coral', edgecolor='black', alpha=0.7)

    plt.xlabel('Time Between Landmarks (ms)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Inter-Landmark Time Distribution', fontsize=14)

    mean_time = np.mean(times_ms)
    plt.axvline(mean_time, color='red', linestyle='--',
                label=f'Mean: {mean_time:.1f}ms')
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'inter_landmark_times.png', dpi=150)
    plt.close()
    print(f"Saved: inter_landmark_times.png")


def plot_landmark_cooccurrence(stats: dict, output_dir: Path):
    """Plot co-occurrence matrix of landmarks appearing in same file."""
    landmarks = sorted(VALID_LANDMARKS)
    n = len(landmarks)
    cooccurrence = np.zeros((n, n))

    # Count co-occurrences from sequences
    for seq in stats['landmark_sequences']:
        unique_in_seq = set(seq)
        for i, lm1 in enumerate(landmarks):
            for j, lm2 in enumerate(landmarks):
                if lm1 in unique_in_seq and lm2 in unique_in_seq:
                    cooccurrence[i, j] += 1

    # Normalize by diagonal (self-occurrence)
    diag = np.diag(cooccurrence).copy()
    diag[diag == 0] = 1  # Avoid division by zero
    cooccurrence_norm = cooccurrence / diag[:, np.newaxis]

    plt.figure(figsize=(10, 8))

    sns.heatmap(cooccurrence_norm, annot=True, fmt='.2f',
                xticklabels=landmarks, yticklabels=landmarks,
                cmap='YlOrRd', vmin=0, vmax=1)

    plt.title('Landmark Co-occurrence Matrix (Normalized)', fontsize=14)
    plt.xlabel('Landmark Type', fontsize=12)
    plt.ylabel('Landmark Type', fontsize=12)

    plt.tight_layout()
    plt.savefig(output_dir / 'landmark_cooccurrence.png', dpi=150)
    plt.close()
    print(f"Saved: landmark_cooccurrence.png")


def plot_category_distribution(stats: dict, output_dir: Path):
    """Plot landmark counts by category (V, G, S, F, N)."""
    plt.figure(figsize=(10, 6))

    categories = []
    counts = []

    for cat_name, cat_landmarks in LANDMARK_CATEGORIES.items():
        cat_count = sum(stats['landmark_counts'].get(lm, 0) for lm in cat_landmarks)
        categories.append(cat_name.capitalize())
        counts.append(cat_count)

    colors = plt.cm.Pastel1(np.linspace(0, 1, len(categories)))

    bars = plt.bar(categories, counts, color=colors, edgecolor='black')

    plt.xlabel('Landmark Category', fontsize=12)
    plt.ylabel('Total Count', fontsize=12)
    plt.title('Landmark Counts by Category', fontsize=14)

    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                 str(count), ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / 'category_distribution.png', dpi=150)
    plt.close()
    print(f"Saved: category_distribution.png")


def plot_sample_spectrogram_with_landmarks(wav_dir: Path, textgrid_dir: Path,
                                            output_dir: Path, num_samples: int = 3):
    """Plot sample spectrograms with landmark overlays."""
    if not LIBROSA_AVAILABLE:
        print("Skipping spectrogram plots (librosa not installed)")
        return

    wav_files = list(wav_dir.glob("*.wav"))

    # Select diverse samples
    samples = []
    for wav_file in wav_files:
        tg_file = textgrid_dir / (wav_file.stem + '.TextGrid')
        if tg_file.exists():
            landmarks = extract_landmarks(str(tg_file))
            if len(landmarks) >= 3:  # Files with multiple landmarks
                samples.append((wav_file, tg_file, landmarks))
                if len(samples) >= num_samples:
                    break

    for idx, (wav_file, tg_file, landmarks) in enumerate(samples):
        try:
            # Load audio
            y, sr = librosa.load(str(wav_file), sr=16000)

            # Compute spectrogram
            D = librosa.amplitude_to_db(
                np.abs(librosa.stft(y, n_fft=400, hop_length=160)),
                ref=np.max
            )

            fig, axes = plt.subplots(2, 1, figsize=(14, 8))

            # Waveform
            times = np.arange(len(y)) / sr
            axes[0].plot(times, y, color='steelblue', linewidth=0.5)
            axes[0].set_xlabel('Time (s)')
            axes[0].set_ylabel('Amplitude')
            axes[0].set_title(f'Waveform: {wav_file.stem}')

            # Add landmark markers to waveform
            colors = {'V': 'red', 'G': 'orange', 'Sc': 'green', 'Sr': 'lime',
                      'Fc': 'blue', 'Fr': 'cyan', 'Nc': 'purple', 'Nr': 'magenta'}

            for lm in landmarks:
                axes[0].axvline(lm.time, color=colors.get(lm.label, 'gray'),
                               linestyle='--', linewidth=1.5, alpha=0.8)
                axes[0].text(lm.time, axes[0].get_ylim()[1] * 0.9, lm.label,
                            fontsize=9, ha='center', color=colors.get(lm.label, 'gray'))

            # Spectrogram
            img = librosa.display.specshow(D, sr=sr, hop_length=160,
                                           x_axis='time', y_axis='hz', ax=axes[1])
            axes[1].set_title('Mel Spectrogram with Landmarks')

            # Add landmark markers to spectrogram
            for lm in landmarks:
                axes[1].axvline(lm.time, color='white', linestyle='--',
                               linewidth=1.5, alpha=0.8)
                axes[1].text(lm.time, axes[1].get_ylim()[1] * 0.95, lm.label,
                            fontsize=9, ha='center', color='white',
                            bbox=dict(boxstyle='round', facecolor=colors.get(lm.label, 'gray'),
                                     alpha=0.7))

            fig.colorbar(img, ax=axes[1], format='%+2.0f dB')

            plt.tight_layout()
            plt.savefig(output_dir / f'sample_spectrogram_{idx+1}.png', dpi=150)
            plt.close()
            print(f"Saved: sample_spectrogram_{idx+1}.png")

        except Exception as e:
            print(f"Error plotting {wav_file}: {e}")
            continue


def generate_summary_report(stats: dict, audio_stats: dict, output_dir: Path):
    """Generate a text summary report."""
    report_lines = [
        "=" * 60,
        "ACOUSTIC LANDMARK DETECTION - DATASET SUMMARY",
        "=" * 60,
        "",
        "## File Statistics",
        f"Total TextGrid files: {stats['total_files']}",
        f"Files with valid landmarks: {stats['files_with_landmarks']}",
        f"VCV syllables: {stats['vcv_syllables']}",
        f"Real words: {stats['real_words']}",
        "",
        "## Landmark Statistics",
        f"Total landmarks: {stats['total_landmarks']}",
        f"Average landmarks per file: {np.mean(stats['landmarks_per_file']):.2f}",
        f"Min landmarks per file: {min(stats['landmarks_per_file'])}",
        f"Max landmarks per file: {max(stats['landmarks_per_file'])}",
        "",
        "## Landmark Counts by Type",
    ]

    for lm in sorted(VALID_LANDMARKS):
        count = stats['landmark_counts'][lm]
        pct = count / stats['total_landmarks'] * 100 if stats['total_landmarks'] > 0 else 0
        report_lines.append(f"  {lm}: {count} ({pct:.1f}%)")

    report_lines.extend([
        "",
        "## Landmark Counts by Category",
    ])

    for cat_name, cat_landmarks in LANDMARK_CATEGORIES.items():
        cat_count = sum(stats['landmark_counts'].get(lm, 0) for lm in cat_landmarks)
        pct = cat_count / stats['total_landmarks'] * 100 if stats['total_landmarks'] > 0 else 0
        report_lines.append(f"  {cat_name.capitalize()}: {cat_count} ({pct:.1f}%)")

    if stats['speaker_distribution']:
        report_lines.extend([
            "",
            "## Speaker Distribution (VCV only)",
        ])
        for speaker, count in sorted(stats['speaker_distribution'].items()):
            report_lines.append(f"  {speaker}: {count}")

    if stats['file_durations']:
        report_lines.extend([
            "",
            "## Duration Statistics",
            f"Mean duration: {np.mean(stats['file_durations']):.3f}s",
            f"Min duration: {min(stats['file_durations']):.3f}s",
            f"Max duration: {max(stats['file_durations']):.3f}s",
            f"Std duration: {np.std(stats['file_durations']):.3f}s",
        ])

    if stats['inter_landmark_times']:
        mean_inter = np.mean(stats['inter_landmark_times']) * 1000
        report_lines.extend([
            "",
            "## Inter-Landmark Timing",
            f"Mean time between landmarks: {mean_inter:.1f}ms",
            f"Min time between landmarks: {min(stats['inter_landmark_times'])*1000:.1f}ms",
            f"Max time between landmarks: {max(stats['inter_landmark_times'])*1000:.1f}ms",
        ])

    if stats['unknown_landmarks']:
        report_lines.extend([
            "",
            "## Unknown Landmarks Found",
        ])
        for lm, count in sorted(stats['unknown_landmarks'].items(), key=lambda x: -x[1]):
            report_lines.append(f"  '{lm}': {count}")

    report_lines.extend([
        "",
        "=" * 60,
    ])

    # Write report
    report_path = output_dir / 'eda_summary.txt'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))

    print(f"\nSaved: eda_summary.txt")

    # Also print to console
    print('\n'.join(report_lines))

    # Save stats as JSON for later use
    json_stats = {
        'total_files': stats['total_files'],
        'files_with_landmarks': stats['files_with_landmarks'],
        'total_landmarks': stats['total_landmarks'],
        'landmark_counts': stats['landmark_counts'],
        'speaker_distribution': dict(stats['speaker_distribution']),
        'vcv_syllables': stats['vcv_syllables'],
        'real_words': stats['real_words'],
        'mean_landmarks_per_file': float(np.mean(stats['landmarks_per_file'])),
        'mean_duration': float(np.mean(stats['file_durations'])) if stats['file_durations'] else None,
        'unknown_landmarks': dict(stats['unknown_landmarks'])
    }

    with open(output_dir / 'eda_stats.json', 'w') as f:
        json.dump(json_stats, f, indent=2)

    print(f"Saved: eda_stats.json")


def main():
    # Setup paths
    project_root = Path(__file__).parent.parent
    dataset_dir = project_root / 'dataset'
    textgrid_dir = dataset_dir / 'textGrid'
    wav_dir = dataset_dir / 'wav'
    output_dir = setup_output_dir(project_root / 'outputs' / 'eda')

    print("=" * 60)
    print("ACOUSTIC LANDMARK DETECTION - EDA")
    print("=" * 60)
    print(f"TextGrid directory: {textgrid_dir}")
    print(f"WAV directory: {wav_dir}")
    print(f"Output directory: {output_dir}")

    # Analyze landmarks
    landmark_stats = analyze_landmarks(textgrid_dir)

    # Analyze audio (sample only for efficiency)
    audio_stats = analyze_audio(wav_dir, sample_size=200)

    # Generate plots
    print("\n=== Generating Plots ===")

    plot_landmark_distribution(landmark_stats, output_dir)
    plot_landmarks_per_file(landmark_stats, output_dir)
    plot_speaker_distribution(landmark_stats, output_dir)
    plot_file_type_distribution(landmark_stats, output_dir)
    plot_duration_histogram(landmark_stats, output_dir)
    plot_inter_landmark_times(landmark_stats, output_dir)
    plot_landmark_cooccurrence(landmark_stats, output_dir)
    plot_category_distribution(landmark_stats, output_dir)

    # Plot sample spectrograms
    plot_sample_spectrogram_with_landmarks(wav_dir, textgrid_dir, output_dir, num_samples=3)

    # Generate summary report
    generate_summary_report(landmark_stats, audio_stats, output_dir)

    print("\n" + "=" * 60)
    print("EDA COMPLETE")
    print(f"All outputs saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
