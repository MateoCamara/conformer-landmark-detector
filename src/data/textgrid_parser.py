"""
TextGrid parser for extracting acoustic landmark annotations.

Parses Praat TextGrid files and extracts landmark information from
'predLM' or 'LM' tiers.
"""

import re
from pathlib import Path
from typing import List, Tuple, Dict, Optional, NamedTuple


class Landmark(NamedTuple):
    """A single landmark annotation."""
    time: float  # Time in seconds
    label: str   # Landmark type (V, G, Sc, Sr, Fc, Fr, Nc, Nr)


# Valid landmark types according to Stevens' theory
VALID_LANDMARKS = {'V', 'G', 'Sc', 'Sr', 'Fc', 'Fr', 'Nc', 'Nr'}

# Landmark categories for per-category model experiments
LANDMARK_CATEGORIES = {
    'vowel': ['V'],
    'glide': ['G'],
    'stop': ['Sc', 'Sr'],
    'fricative': ['Fc', 'Fr'],
    'nasal': ['Nc', 'Nr']
}

# Class indices for multi-class model (0 = background)
LANDMARK_TO_IDX = {
    'background': 0,
    'V': 1,
    'G': 2,
    'Sc': 3,
    'Sr': 4,
    'Fc': 5,
    'Fr': 6,
    'Nc': 7,
    'Nr': 8
}

IDX_TO_LANDMARK = {v: k for k, v in LANDMARK_TO_IDX.items()}


def parse_textgrid(filepath: str) -> Dict:
    """
    Parse a Praat TextGrid file and return its structure.

    Args:
        filepath: Path to the TextGrid file

    Returns:
        Dictionary containing file metadata and tier information
    """
    filepath = Path(filepath)

    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    result = {
        'filename': filepath.name,
        'xmin': None,
        'xmax': None,
        'tiers': []
    }

    # Parse file header
    xmin_match = re.search(r'xmin\s*=\s*([\d.]+)', content)
    xmax_match = re.search(r'xmax\s*=\s*([\d.]+)', content)

    if xmin_match:
        result['xmin'] = float(xmin_match.group(1))
    if xmax_match:
        result['xmax'] = float(xmax_match.group(1))

    # Parse tiers
    tier_pattern = r'item\s*\[(\d+)\]:\s*class\s*=\s*"([^"]+)"\s*name\s*=\s*"([^"]+)"'
    tier_matches = re.finditer(tier_pattern, content)

    for match in tier_matches:
        tier_idx = int(match.group(1))
        tier_class = match.group(2)
        tier_name = match.group(3)

        tier_info = {
            'index': tier_idx,
            'class': tier_class,
            'name': tier_name,
            'points': [] if tier_class == 'TextTier' else [],
            'intervals': [] if tier_class == 'IntervalTier' else []
        }

        result['tiers'].append(tier_info)

    # Parse TextTier points (for landmark tiers)
    # Find all point annotations
    point_pattern = r'points\s*\[(\d+)\]:\s*number\s*=\s*([\d.]+)\s*mark\s*=\s*"([^"]*)"'

    # We need to associate points with their tiers
    # Split content by tier items and parse each
    tier_sections = re.split(r'item\s*\[\d+\]:', content)[1:]  # Skip header

    for i, section in enumerate(tier_sections):
        if i >= len(result['tiers']):
            break

        tier = result['tiers'][i]

        if tier['class'] == 'TextTier':
            point_matches = re.finditer(point_pattern, section)
            for pm in point_matches:
                point = {
                    'number': float(pm.group(2)),
                    'mark': pm.group(3)
                }
                tier['points'].append(point)

        elif tier['class'] == 'IntervalTier':
            interval_pattern = r'intervals\s*\[(\d+)\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)\s*text\s*=\s*"([^"]*)"'
            interval_matches = re.finditer(interval_pattern, section)
            for im in interval_matches:
                interval = {
                    'xmin': float(im.group(2)),
                    'xmax': float(im.group(3)),
                    'text': im.group(4)
                }
                tier['intervals'].append(interval)

    return result


def extract_landmarks(filepath: str, valid_only: bool = True) -> List[Landmark]:
    """
    Extract landmark annotations from a TextGrid file.

    Looks for landmarks in 'predLM' or 'LM' tiers.

    Args:
        filepath: Path to the TextGrid file
        valid_only: If True, only return landmarks in VALID_LANDMARKS set

    Returns:
        List of Landmark objects sorted by time
    """
    parsed = parse_textgrid(filepath)
    landmarks = []

    # Find the landmark tier (predLM or LM)
    landmark_tier = None
    for tier in parsed['tiers']:
        if tier['name'] in ('predLM', 'LM'):
            landmark_tier = tier
            break

    if landmark_tier is None:
        return landmarks

    # Extract points from the landmark tier
    for point in landmark_tier.get('points', []):
        label = point['mark'].strip()
        time = point['number']

        if valid_only:
            if label in VALID_LANDMARKS:
                landmarks.append(Landmark(time=time, label=label))
        else:
            if label:  # Skip empty marks
                landmarks.append(Landmark(time=time, label=label))

    # Sort by time
    landmarks.sort(key=lambda x: x.time)

    return landmarks


def extract_word_info(filepath: str) -> Dict:
    """
    Extract word-level information from a TextGrid file.

    Args:
        filepath: Path to the TextGrid file

    Returns:
        Dictionary with word text and boundaries
    """
    parsed = parse_textgrid(filepath)

    result = {
        'word': None,
        'start': None,
        'end': None
    }

    # Find the words tier
    for tier in parsed['tiers']:
        if tier['name'] == 'words':
            for interval in tier.get('intervals', []):
                text = interval['text'].strip()
                if text and text not in ('', '  '):
                    result['word'] = text
                    result['start'] = interval['xmin']
                    result['end'] = interval['xmax']
                    break
            break

    return result


def get_duration(filepath: str) -> float:
    """Get the total duration of the audio from TextGrid metadata."""
    parsed = parse_textgrid(filepath)
    return parsed['xmax'] - parsed['xmin'] if parsed['xmax'] else 0.0


def get_landmark_statistics(filepaths: List[str]) -> Dict:
    """
    Compute statistics about landmarks across multiple files.

    Args:
        filepaths: List of paths to TextGrid files

    Returns:
        Dictionary with landmark counts and statistics
    """
    stats = {
        'total_files': len(filepaths),
        'files_with_landmarks': 0,
        'total_landmarks': 0,
        'landmark_counts': {lm: 0 for lm in VALID_LANDMARKS},
        'landmarks_per_file': [],
        'unknown_landmarks': {}
    }

    for fp in filepaths:
        try:
            # Get all landmarks (including unknown)
            all_landmarks = extract_landmarks(fp, valid_only=False)
            valid_landmarks = extract_landmarks(fp, valid_only=True)

            if valid_landmarks:
                stats['files_with_landmarks'] += 1
                stats['landmarks_per_file'].append(len(valid_landmarks))
                stats['total_landmarks'] += len(valid_landmarks)

                for lm in valid_landmarks:
                    stats['landmark_counts'][lm.label] += 1

            # Track unknown landmarks
            for lm in all_landmarks:
                if lm.label not in VALID_LANDMARKS:
                    stats['unknown_landmarks'][lm.label] = \
                        stats['unknown_landmarks'].get(lm.label, 0) + 1

        except Exception as e:
            print(f"Error parsing {fp}: {e}")
            continue

    return stats


def parse_filename(filename: str) -> Dict:
    """
    Parse information from the filename.

    Filename patterns:
    - VCV syllables: {utterance}_{speaker}_{take}.TextGrid (e.g., aabaa_f1_1.TextGrid)
    - Real words: ww_{word}.TextGrid (e.g., ww_work.TextGrid)

    Args:
        filename: The filename (with or without path)

    Returns:
        Dictionary with parsed information
    """
    filename = Path(filename).stem  # Remove extension and path

    result = {
        'utterance': None,
        'speaker': None,
        'take': None,
        'is_real_word': False
    }

    if filename.startswith('ww_'):
        # Real word format
        result['utterance'] = filename[3:]  # Remove 'ww_' prefix
        result['is_real_word'] = True
    else:
        # VCV syllable format
        parts = filename.split('_')
        if len(parts) >= 3:
            result['utterance'] = parts[0]
            result['speaker'] = parts[1]
            result['take'] = int(parts[2]) if parts[2].isdigit() else parts[2]
        elif len(parts) == 2:
            result['utterance'] = parts[0]
            result['speaker'] = parts[1]

    return result


if __name__ == '__main__':
    # Test the parser
    import sys

    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        print(f"Parsing: {filepath}")

        landmarks = extract_landmarks(filepath)
        print(f"\nFound {len(landmarks)} landmarks:")
        for lm in landmarks:
            print(f"  {lm.time:.3f}s: {lm.label}")

        word_info = extract_word_info(filepath)
        print(f"\nWord info: {word_info}")

        file_info = parse_filename(filepath)
        print(f"\nFile info: {file_info}")
