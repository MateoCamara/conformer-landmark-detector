"""
Precompute log-mel features for the synthetic pretraining corpora.

Sources:
  pt  = mcamara/all-words-in-english-with-pink-trombone (FLAC 44.1kHz, HF dataset)
  vtl = mcamara/vtl-speech-landmarks (WAV 48kHz, HF repo with folder layout)

Output layout (out-dir, default data/synthetic_mel):
  shard_XXXXX.npy        float16 array (total_frames_in_shard, n_mels), samples concatenated
  shard_XXXXX.index.json per-shard index rows (also enables resume)
  index.parquet          global index: sample_id, source, split, shard, offset,
                         num_frames, landmarks_json
  stats.json             per-split landmark/frame counts (input for class weights)

Features are stored exactly as MelSpectrogramExtractor.extract produces them
(log + per-utterance normalization), so real and synthetic pipelines match.
Labels are NOT precomputed: they are generated at train time with
create_soft_labels, the same implementation used for the real dataset.

Usage:
    python scripts/precompute_synthetic_features.py --source all
    python scripts/precompute_synthetic_features.py --source pt --limit 500   # quick gate
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter

import numpy as np

from src.data.textgrid_parser import VALID_LANDMARKS

# Module-level config for worker processes (set by _worker_init)
_WORKER = {}


def safe_literal_eval(s: str):
    """literal_eval that tolerates nan/inf/true/false/null tokens."""
    return eval(  # noqa: S307 - restricted namespace, data is our own dataset
        s,
        {'__builtins__': {}},
        {'nan': float('nan'), 'inf': float('inf'),
         'true': True, 'false': False, 'null': None,
         'True': True, 'False': False, 'None': None}
    )


def parse_pt_landmarks(raw: str):
    """
    Parse the Pink Trombone 'landmarks' field.

    It is doubly serialized: a string holding a dict
    {version, sampleRate, duration, landmarks} whose 'landmarks' value is
    ANOTHER string holding the list [{'type','time','name'}] (time in seconds).
    """
    outer = safe_literal_eval(raw)
    inner = outer.get('landmarks', []) if isinstance(outer, dict) else outer
    if isinstance(inner, str):
        inner = safe_literal_eval(inner)
    result = []
    for lm in inner:
        if not isinstance(lm, dict):
            continue
        t = lm.get('time')
        typ = lm.get('type')
        if typ in VALID_LANDMARKS and isinstance(t, (int, float)) and math.isfinite(t) and t >= 0:
            result.append((float(t), typ))
    result.sort()
    return result


def parse_vtl_landmarks(json_path: Path, confidence_threshold=None):
    """Parse a VTL *_landmarks.json file. Times are in MILLISECONDS."""
    with open(json_path, encoding='utf-8') as f:
        d = json.load(f)
    result = []
    for lm in d.get('landmarks', []):
        typ = lm.get('type')
        t_ms = lm.get('time_ms')
        if typ not in VALID_LANDMARKS:
            continue
        if not isinstance(t_ms, (int, float)) or not math.isfinite(t_ms) or t_ms < 0:
            continue
        if confidence_threshold is not None and lm.get('confidence', 1.0) < confidence_threshold:
            continue
        result.append((float(t_ms) / 1000.0, typ))
    result.sort()
    return result


def assign_split(split_key: str) -> str:
    """
    Deterministic 90/5/5 split by MD5 hash of the WORD (not word+voice), so a
    word never straddles splits across voices/speakers/sources.
    """
    bucket = int(hashlib.md5(split_key.encode()).hexdigest(), 16) % 1000
    if bucket < 900:
        return 'train'
    elif bucket < 950:
        return 'val'
    return 'test'


def _worker_init(mel_config: dict, pt_needed: bool, max_duration_sec: float):
    """Initialize per-process state: mel extractor and (optionally) the HF dataset."""
    import torch
    torch.set_num_threads(1)
    from src.data.preprocessing import MelSpectrogramExtractor

    _WORKER['mel'] = MelSpectrogramExtractor(**mel_config)
    _WORKER['max_samples'] = int(max_duration_sec * mel_config.get('sample_rate', 16000))
    _WORKER['resamplers'] = {}
    if pt_needed:
        from datasets import load_dataset, Audio
        ds = load_dataset("mcamara/all-words-in-english-with-pink-trombone", split="train")
        _WORKER['pt'] = ds.cast_column("audio", Audio(decode=False))


def _mel_from_waveform(data: np.ndarray, orig_sr: int) -> np.ndarray:
    """Mono-ize, resample and extract normalized log-mel; returns float16 (frames, n_mels)."""
    import torch
    import torchaudio.transforms as T

    extractor = _WORKER['mel']
    if data.ndim > 1:
        data = data.mean(axis=1)
    waveform = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)).unsqueeze(0)
    if orig_sr != extractor.sample_rate:
        if orig_sr not in _WORKER['resamplers']:
            _WORKER['resamplers'][orig_sr] = T.Resample(orig_sr, extractor.sample_rate)
        waveform = _WORKER['resamplers'][orig_sr](waveform)
    if waveform.shape[1] > _WORKER['max_samples']:
        waveform = waveform[:, :_WORKER['max_samples']]
    mel = extractor.extract(waveform)  # (frames, n_mels), log + normalized
    return mel.numpy().astype(np.float16)


def _process_shard(task: dict):
    """
    Process one shard worth of samples: decode audio, compute mel, write
    shard_XXXXX.npy + shard_XXXXX.index.json. Returns the shard's index rows.
    """
    import io
    import soundfile as sf

    out_dir = Path(task['out_dir'])
    shard_name = task['shard_name']
    npy_path = out_dir / f"{shard_name}.npy"
    idx_path = out_dir / f"{shard_name}.index.json"

    if npy_path.exists() and idx_path.exists():
        with open(idx_path, encoding='utf-8') as f:
            return json.load(f)

    rows = []
    arrays = []
    offset = 0

    for item in task['items']:
        try:
            if item['source'] == 'pt':
                ex = _WORKER['pt'][item['ds_index']]
                audio_bytes = ex['audio']['bytes']
                data, sr = sf.read(io.BytesIO(audio_bytes), dtype='float32')
                landmarks = parse_pt_landmarks(ex['landmarks'])
                sample_id = item['sample_id']
            else:  # vtl
                data, sr = sf.read(item['wav_path'], dtype='float32')
                landmarks = parse_vtl_landmarks(
                    Path(item['landmarks_path']), item.get('confidence_threshold')
                )
                sample_id = item['sample_id']

            if len(data) < 400:  # shorter than one analysis window
                continue
            mel = _mel_from_waveform(data, sr)
            num_frames = mel.shape[0]
            if num_frames < 2 or not landmarks:
                continue

            arrays.append(mel)
            rows.append({
                'sample_id': sample_id,
                'source': item['source'],
                'split': assign_split(item['split_key']),
                'shard': shard_name,
                'offset': offset,
                'num_frames': num_frames,
                'landmarks_json': json.dumps(landmarks)
            })
            offset += num_frames
        except Exception as e:  # skip corrupt samples, keep going
            rows_skipped = task.setdefault('_skipped', [])
            rows_skipped.append(f"{item.get('sample_id')}: {type(e).__name__}: {e}")

    if arrays:
        np.save(npy_path, np.concatenate(arrays, axis=0))
    else:
        np.save(npy_path, np.zeros((0, 80), dtype=np.float16))
    with open(idx_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f)

    skipped = task.get('_skipped', [])
    if skipped:
        with open(out_dir / f"{shard_name}.skipped.json", 'w', encoding='utf-8') as f:
            json.dump(skipped, f, indent=1)
    return rows


def build_pt_tasks(limit=None):
    """One item per Pink Trombone row (audio decoded inside the worker)."""
    from datasets import load_dataset
    ds = load_dataset("mcamara/all-words-in-english-with-pink-trombone", split="train")
    n = len(ds) if limit is None else min(limit, len(ds))
    ids = ds['id']
    sexes = ds['sex']
    items = []
    for i in range(n):
        items.append({
            'source': 'pt',
            'ds_index': i,
            'sample_id': f"pt/{ids[i]}_{sexes[i]}",
            'split_key': str(ids[i]).lower()
        })
    return items


def build_vtl_tasks(vtl_dir: Path, confidence_threshold=None, limit=None):
    """One item per VTL wav∩landmarks pair, across both speakers."""
    items = []
    for speaker in ('female', 'male'):
        wav_dir = vtl_dir / speaker / 'wav'
        lm_dir = vtl_dir / speaker / 'landmarks'
        if not wav_dir.is_dir() or not lm_dir.is_dir():
            print(f"Warning: missing VTL dirs for speaker '{speaker}' under {vtl_dir}")
            continue
        wav_words = {p.stem: p for p in wav_dir.glob('*.wav')}
        for lm_path in sorted(lm_dir.glob('*_landmarks.json')):
            word = lm_path.stem[:-len('_landmarks')]
            wav_path = wav_words.get(word)
            if wav_path is None:
                continue
            items.append({
                'source': 'vtl',
                'wav_path': str(wav_path),
                'landmarks_path': str(lm_path),
                'sample_id': f"vtl/{speaker}/{word}",
                'split_key': word.lower(),
                'confidence_threshold': confidence_threshold
            })
    if limit is not None:
        items = items[:limit]
    return items


def main():
    parser = argparse.ArgumentParser(description='Precompute synthetic mel features')
    parser.add_argument('--source', choices=['pt', 'vtl', 'all'], default='all')
    parser.add_argument('--out-dir', type=str, default='data/synthetic_mel')
    parser.add_argument('--vtl-dir', type=str, default=None,
                        help='Local VTL snapshot dir (default: snapshot_download)')
    parser.add_argument('--max-duration', type=float, default=3.0)
    parser.add_argument('--shard-size', type=int, default=4096)
    parser.add_argument('--num-workers', type=int, default=10)
    parser.add_argument('--limit', type=int, default=None, help='Per-source sample limit (debug)')
    parser.add_argument('--confidence-threshold', type=float, default=None,
                        help='Min VTL landmark confidence (default: no filtering)')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mel_config = {
        'sample_rate': 16000, 'n_mels': 80, 'n_fft': 400, 'hop_length': 160,
        'f_min': 0.0, 'f_max': 8000.0, 'normalize': True
    }

    # Build the item list
    items = []
    if args.source in ('pt', 'all'):
        print("Listing Pink Trombone samples...")
        items += build_pt_tasks(limit=args.limit)
    if args.source in ('vtl', 'all'):
        vtl_dir = args.vtl_dir
        if vtl_dir is None:
            print("Downloading VTL dataset snapshot (wav + landmarks only)...")
            from huggingface_hub import snapshot_download
            vtl_dir = snapshot_download(
                "mcamara/vtl-speech-landmarks", repo_type="dataset",
                allow_patterns=["*/wav/*", "*/landmarks/*"]
            )
        items += build_vtl_tasks(Path(vtl_dir), args.confidence_threshold, limit=args.limit)

    print(f"Total samples to process: {len(items)}")
    pt_needed = any(it['source'] == 'pt' for it in items)

    # Shard tasks: numbered per source so runs over different source subsets
    # remain resume-safe and composable
    tasks = []
    for source in ('pt', 'vtl'):
        source_items = [it for it in items if it['source'] == source]
        for shard_id, start in enumerate(range(0, len(source_items), args.shard_size)):
            tasks.append({
                'shard_name': f"{source}_shard_{shard_id:05d}",
                'out_dir': str(out_dir),
                'items': source_items[start:start + args.shard_size]
            })
    print(f"Shards: {len(tasks)} (size {args.shard_size})")

    all_rows = []
    with ProcessPoolExecutor(
        max_workers=args.num_workers,
        initializer=_worker_init,
        initargs=(mel_config, pt_needed, args.max_duration)
    ) as pool:
        futures = {pool.submit(_process_shard, t): t['shard_name'] for t in tasks}
        done = 0
        for fut in as_completed(futures):
            rows = fut.result()
            all_rows.extend(rows)
            done += 1
            print(f"  {futures[fut]} done ({done}/{len(tasks)}, "
                  f"{len(rows)} samples)", flush=True)

    # Global index
    import pandas as pd
    df = pd.DataFrame(all_rows)
    df.to_parquet(out_dir / 'index.parquet', index=False)
    print(f"\nIndex written: {out_dir / 'index.parquet'} ({len(df)} samples)")

    # Stats: landmark counts and frames per split (input for class weights)
    stats = {}
    for split, group in df.groupby('split'):
        counts = Counter()
        for lj in group['landmarks_json']:
            for _, typ in json.loads(lj):
                counts[typ] += 1
        stats[split] = {
            'num_samples': int(len(group)),
            'total_frames': int(group['num_frames'].sum()),
            'landmark_counts': dict(counts)
        }
    by_source = df.groupby(['source', 'split']).size().unstack(fill_value=0)
    print("\nSamples by source/split:")
    print(by_source)
    print("\nPer-split stats:")
    for split, s in sorted(stats.items()):
        print(f"  {split}: {s['num_samples']} samples, {s['total_frames']} frames, "
              f"landmarks: {s['landmark_counts']}")
    with open(out_dir / 'stats.json', 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f"\nStats written: {out_dir / 'stats.json'}")


if __name__ == '__main__':
    main()
