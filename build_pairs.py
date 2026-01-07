#!/usr/bin/env python3
"""
LibriTTS kNN-VC Pair Generation Pipeline

Generates similarity-based and coverage-based source→target reference pairing lists
for kNN-VC using the LibriTTS dataset.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional

import numpy as np
import pandas as pd
import soundfile as sf
from phonemizer import phonemize
from phonemizer.backend import EspeakBackend


# Configuration constants
N_SOURCE_SPK = 5
N_TARGET_SPK = 5
UTTS_PER_SPK = 5
REF_BUDGET_SEC = 8.0
K_PER_BIN = 1
RANDOM_BASELINES = 3
DEFAULT_SEED = 42

MIN_DURATION = 2.0
MAX_DURATION = 12.0

SIMILARITY_BINS = {
    'LOW': (0.0, 0.2),
    'MID': (0.2, 0.5),
    'HIGH': (0.5, 1.0)
}

COVERAGE_TARGETS = [0.1, 0.3, 0.6, 0.9]


def index_utterances(libritts_root: Path, out_dir: Path) -> pd.DataFrame:
    """
    Scan LibriTTS directory structure and build utterance index.
    
    Returns DataFrame with columns: utt_id, path, speaker_id, chapter_id, text, duration_sec
    """
    print("Indexing utterances...")
    utterances = []
    
    # Find all subset directories (dev-clean, test-clean, etc.)
    for subset_dir in libritts_root.iterdir():
        if not subset_dir.is_dir() or subset_dir.name.startswith('.'):
            continue
        
        # Scan speaker directories
        for speaker_dir in subset_dir.iterdir():
            if not speaker_dir.is_dir():
                continue
            
            speaker_id = speaker_dir.name
            
            # Scan chapter directories
            for chapter_dir in speaker_dir.iterdir():
                if not chapter_dir.is_dir():
                    continue
                
                chapter_id = chapter_dir.name
                
                # Find all .wav files
                for wav_file in chapter_dir.glob('*.wav'):
                    utt_id = wav_file.stem
                    normalized_txt = chapter_dir / f"{utt_id}.normalized.txt"
                    
                    # Check if normalized text exists
                    if not normalized_txt.exists():
                        continue
                    
                    # Read text
                    try:
                        with open(normalized_txt, 'r', encoding='utf-8') as f:
                            text = f.read().strip()
                    except Exception as e:
                        print(f"Warning: Could not read {normalized_txt}: {e}")
                        continue
                    
                    # Skip empty transcripts
                    if not text:
                        continue
                    
                    # Compute duration
                    try:
                        info = sf.info(wav_file)
                        duration_sec = info.duration
                    except Exception as e:
                        print(f"Warning: Could not read audio {wav_file}: {e}")
                        continue
                    
                    # Build relative path from libritts_root
                    rel_path = wav_file.relative_to(libritts_root)
                    
                    utterances.append({
                        'utt_id': utt_id,
                        'path': str(rel_path),
                        'speaker_id': speaker_id,
                        'chapter_id': chapter_id,
                        'text': text,
                        'duration_sec': duration_sec
                    })
    
    df = pd.DataFrame(utterances)
    print(f"Indexed {len(df)} utterances from {df['speaker_id'].nunique()} speakers")
    
    # Save to CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / 'utterances.csv', index=False)
    
    return df


def normalize_phonemes(phoneme_str: str) -> str:
    """
    Normalize phonemes: remove stress markers and join with spaces.
    """
    # Remove stress markers (ˈ, ˌ, etc.)
    phoneme_str = phoneme_str.replace('ˈ', '').replace('ˌ', '')
    # Split by whitespace and rejoin
    phones = phoneme_str.split()
    return ' '.join(phones)


def phonemize_utterances(df: pd.DataFrame, libritts_root: Path, out_dir: Path, 
                         cache_file: Path) -> pd.DataFrame:
    """
    Phonemize all utterances and add phoneme metadata.
    
    Returns DataFrame with added columns: phonemes, unique_phones_json, phone_counts_json
    """
    print("Phonemizing utterances...")
    
    # Load cache if exists
    cache = {}
    if cache_file.exists():
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            print(f"Loaded {len(cache)} cached phonemizations")
        except Exception as e:
            print(f"Warning: Could not load cache: {e}")
    
    
    phonemes_list = []
    unique_phones_list = []
    phone_counts_list = []
    
    for idx, row in df.iterrows():
        utt_id = row['utt_id']
        text = row['text']
        
        # Check cache
        if utt_id in cache:
            phonemes = cache[utt_id]['phonemes']
            unique_phones = cache[utt_id]['unique_phones']
            phone_counts = cache[utt_id]['phone_counts']
        else:
            # Phonemize
            try:
                
                phoneme_str = phonemize(
                    text,
                    backend='espeak',
                    language='en-us',
                    strip=True,
                    preserve_punctuation=False,
                    with_stress=False
                )
                
                # Normalize
                phonemes = normalize_phonemes(phoneme_str)
                
                # Compute metadata
                # Properly split phonemes into a list of phoneme tokens
                phone_list = []
                for phone in phonemes.split():
                    if len(phone) > 0:
                        phone_list.extend([p for p in phone if p]) 
                    else:
                        phone_list.append(phone)

                unique_phones = sorted(set(phone_list))
                phone_counts = {phone: phone_list.count(phone) for phone in unique_phones}
                
                # Cache
                cache[utt_id] = {
                    'phonemes': phonemes,
                    'unique_phones': unique_phones,
                    'phone_counts': phone_counts
                }
            except Exception as e:
                print(f"Warning: Could not phonemize {utt_id}: {e}")
                phonemes = ''
                unique_phones = []
                phone_counts = {}
        
        phonemes_list.append(phonemes)
        unique_phones_list.append(json.dumps(unique_phones))
        phone_counts_list.append(json.dumps(phone_counts))
    
    # Add columns to dataframe
    df['phonemes'] = phonemes_list
    df['unique_phones_json'] = unique_phones_list
    df['phone_counts_json'] = phone_counts_list
    
    # Save cache
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    
    # Save phonemized utterances
    df.to_csv(out_dir / 'utterances_phon.csv', index=False)
    
    print(f"Phonemized {len(df)} utterances")
    
    return df


def select_speakers(df: pd.DataFrame, seed: int) -> Tuple[Set[str], Set[str], Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Select source and target speakers, and sample utterances.
    
    Returns:
        source_speakers: Set of source speaker IDs
        target_speakers: Set of target speaker IDs
        source_utts: Dict mapping speaker_id to list of utterance IDs for eval
        ref_pools: Dict mapping target_speaker_id to list of utterance IDs for reference
    """
    print("Selecting speakers and utterances...")
    
    rng = random.Random(seed)
    
    # Get all unique speakers
    all_speakers = sorted(df['speaker_id'].unique())
    
    # Select source speakers
    source_speakers = set(rng.sample(all_speakers, min(N_SOURCE_SPK, len(all_speakers))))
    
    # Select target speakers (disjoint from source)
    remaining_speakers = [s for s in all_speakers if s not in source_speakers]
    target_speakers = set(rng.sample(remaining_speakers, min(N_TARGET_SPK, len(remaining_speakers))))
    
    print(f"Selected {len(source_speakers)} source speakers and {len(target_speakers)} target speakers")
    
    # Sample utterances for each source speaker
    source_utts = {}
    for speaker_id in source_speakers:
        speaker_utts = df[df['speaker_id'] == speaker_id]['utt_id'].tolist()
        sampled = rng.sample(speaker_utts, min(UTTS_PER_SPK, len(speaker_utts)))
        source_utts[speaker_id] = sampled
    
    # Build ref_pools for target speakers
    ref_pools = {}
    for speaker_id in target_speakers:
        # Get all utterances for this speaker
        speaker_df = df[df['speaker_id'] == speaker_id]
        
        # Filter by duration
        filtered = speaker_df[
            (speaker_df['duration_sec'] >= MIN_DURATION) &
            (speaker_df['duration_sec'] <= MAX_DURATION)
        ]
        
        # Exclude source eval utterances (if this speaker was also selected as source)
        if speaker_id in source_utts:
            eval_utts = set(source_utts[speaker_id])
            filtered = filtered[~filtered['utt_id'].isin(eval_utts)]
        
        ref_pools[speaker_id] = filtered['utt_id'].tolist()
    
    print(f"Sampled {sum(len(utts) for utts in source_utts.values())} source utterances")
    print(f"Built ref pools with {sum(len(utts) for utts in ref_pools.values())} reference utterances")
    
    return source_speakers, target_speakers, source_utts, ref_pools


def jaccard_similarity(set1: Set[str], set2: Set[str]) -> float:
    """Compute Jaccard similarity between two sets."""
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    if union == 0:
        return 0.0
    return intersection / union


def get_similarity_bin(sim_score: float) -> Optional[str]:
    """Get similarity bin for a given score."""
    if sim_score < 0.2:
        return 'LOW'
    elif sim_score < 0.5:
        return 'MID'
    else:
        return 'HIGH'


def generate_similarity_pairs(df: pd.DataFrame, source_speakers: Set[str], 
                              target_speakers: Set[str], source_utts: Dict[str, List[str]],
                              ref_pools: Dict[str, List[str]], seed: int) -> pd.DataFrame:
    """
    Generate similarity-based pairs.
    
    Returns DataFrame with columns: pair_id, source_utt_id, source_path, target_speaker_id,
    ref_utt_ids_json, ref_paths_json, ref_total_sec, sim_metric, sim_score, sim_bin
    """
    print("Generating similarity pairs...")
    
    rng = random.Random(seed)
    
    # Build lookup dictionaries
    utt_to_phones = {}
    utt_to_path = {}
    utt_to_duration = {}
    
    for _, row in df.iterrows():
        utt_id = row['utt_id']
        phones_str = row['phonemes']
        phones_set = set(phones_str.split()) if phones_str else set()
        utt_to_phones[utt_id] = phones_set
        utt_to_path[utt_id] = row['path']
        utt_to_duration[utt_id] = row['duration_sec']
    
    pairs = []
    pair_id = 0
    
    # For each source utterance
    for source_speaker_id, source_utt_ids in source_utts.items():
        for source_utt_id in source_utt_ids:
            source_phones = utt_to_phones.get(source_utt_id, set())
            if not source_phones:
                continue
            
            # For each target speaker
            for target_speaker_id in target_speakers:
                ref_pool = ref_pools.get(target_speaker_id, [])
                if not ref_pool:
                    continue
                
                # Compute similarities for all ref candidates
                ref_similarities = []
                for ref_utt_id in ref_pool:
                    ref_phones = utt_to_phones.get(ref_utt_id, set())
                    if not ref_phones:
                        continue
                    sim = jaccard_similarity(source_phones, ref_phones)
                    bin_name = get_similarity_bin(sim)
                    ref_similarities.append((ref_utt_id, sim, bin_name))
                
                # Group by bin
                bin_candidates = defaultdict(list)
                for ref_utt_id, sim, bin_name in ref_similarities:
                    bin_candidates[bin_name].append((ref_utt_id, sim))
                
                # Sample from each bin
                for bin_name in ['LOW', 'MID', 'HIGH']:
                    candidates = bin_candidates.get(bin_name, [])
                    if not candidates:
                        continue
                    
                    # Try to get K_PER_BIN references that fit budget
                    selected_refs = []
                    total_duration = 0.0
                    target_duration = REF_BUDGET_SEC
                    tolerance = 0.5
                    
                    # Sample one reference
                    if candidates:
                        sampled = rng.sample(candidates, min(K_PER_BIN, len(candidates)))
                        for ref_utt_id, sim in sampled:
                            ref_dur = utt_to_duration.get(ref_utt_id, 0.0)
                            if total_duration + ref_dur <= target_duration + tolerance:
                                selected_refs.append((ref_utt_id, sim))
                                total_duration += ref_dur
                    
                    # If we need more to reach budget, greedily add more from same bin
                    if total_duration < target_duration - tolerance:
                        remaining_candidates = [(uid, s) for uid, s in candidates 
                                               if uid not in [r[0] for r in selected_refs]]
                        # Sort by duration (ascending) to fill budget efficiently
                        remaining_candidates.sort(key=lambda x: utt_to_duration.get(x[0], 0.0))
                        
                        for ref_utt_id, sim in remaining_candidates:
                            ref_dur = utt_to_duration.get(ref_utt_id, 0.0)
                            if total_duration + ref_dur <= target_duration + tolerance:
                                selected_refs.append((ref_utt_id, sim))
                                total_duration += ref_dur
                                if total_duration >= target_duration - tolerance:
                                    break
                    
                    if selected_refs:
                        ref_utt_ids = [r[0] for r in selected_refs]
                        ref_paths = [utt_to_path[uid] for uid in ref_utt_ids]
                        
                        # Compute similarity with union of ref phone sets
                        ref_phones_union = set()
                        for ref_utt_id in ref_utt_ids:
                            ref_phones_union.update(utt_to_phones.get(ref_utt_id, set()))
                        sim_score = jaccard_similarity(source_phones, ref_phones_union)
                        sim_bin = get_similarity_bin(sim_score)
                        
                        pairs.append({
                            'pair_id': pair_id,
                            'source_utt_id': source_utt_id,
                            'source_path': utt_to_path[source_utt_id],
                            'target_speaker_id': target_speaker_id,
                            'ref_utt_ids_json': json.dumps(ref_utt_ids),
                            'ref_paths_json': json.dumps(ref_paths),
                            'ref_total_sec': total_duration,
                            'sim_metric': 'jaccard_types',
                            'sim_score': sim_score,
                            'sim_bin': sim_bin
                        })
                        pair_id += 1
    
    df_pairs = pd.DataFrame(pairs)
    print(f"Generated {len(df_pairs)} similarity pairs")
    
    return df_pairs


def build_inventory(df: pd.DataFrame, out_dir: Path) -> Set[str]:
    """
    Build English phoneme inventory from all utterances.
    
    Returns set of unique phones and saves to file.
    """
    print("Building phoneme inventory...")
    
    all_phones = set()
    for _, row in df.iterrows():
        phones_str = row['phonemes']
        if phones_str:
            phones = phones_str.split()
            all_phones.update(phones)
    
    inventory = sorted(all_phones)
    
    # Save inventory
    inventory_dir = out_dir / 'inventories'
    inventory_dir.mkdir(parents=True, exist_ok=True)
    inventory_file = inventory_dir / 'en_libritts_inventory_v1.txt'
    
    with open(inventory_file, 'w', encoding='utf-8') as f:
        for phone in inventory:
            f.write(f"{phone}\n")
    
    print(f"Built inventory with {len(inventory)} unique phones")
    
    return set(inventory)


def compute_coverage(ref_phones: Set[str], inventory: Set[str]) -> float:
    """Compute coverage: |ref_phones ∩ inventory| / |inventory|"""
    if not inventory:
        return 0.0
    intersection = len(ref_phones & inventory)
    return intersection / len(inventory)


def greedy_coverage_selection(ref_pool: List[str], df: pd.DataFrame, 
                              inventory: Set[str], target_duration: float,
                              tolerance: float = 0.5) -> Tuple[List[str], float]:
    """
    Greedily select references to maximize phone coverage per second.
    
    Returns (selected_utt_ids, total_duration, coverage_achieved)
    """
    selected = []
    accumulated_phones = set()
    total_dur = 0.0
    
    # Build lookup
    utt_to_phones = {}
    utt_to_duration = {}
    for _, row in df.iterrows():
        utt_id = row['utt_id']
        phones_str = row['phonemes']
        phones_set = set(phones_str.split()) if phones_str else set()
        utt_to_phones[utt_id] = phones_set
        utt_to_duration[utt_id] = row['duration_sec']
    
    remaining = ref_pool.copy()
    
    while remaining and total_dur < target_duration + tolerance:
        best_score = -1
        best_utt_id = None
        
        for utt_id in remaining:
            if utt_id not in utt_to_phones:
                continue
            
            candidate_phones = utt_to_phones[utt_id]
            new_phones = candidate_phones - accumulated_phones
            dur = utt_to_duration[utt_id]
            
            if dur > 0:
                score = len(new_phones) / dur
                if score > best_score:
                    best_score = score
                    best_utt_id = utt_id
        
        if best_utt_id is None:
            break
        
        # Check if adding this would exceed budget
        dur = utt_to_duration[best_utt_id]
        if total_dur + dur > target_duration + tolerance:
            break
        
        selected.append(best_utt_id)
        accumulated_phones.update(utt_to_phones[best_utt_id])
        total_dur += dur
        remaining.remove(best_utt_id)
    
    return selected, total_dur


def random_coverage_selection(ref_pool: List[str], df: pd.DataFrame,
                              target_duration: float, seed: int,
                              tolerance: float = 0.5) -> Tuple[List[str], float]:
    """
    Randomly select references to reach duration budget.
    
    Returns (selected_utt_ids, total_duration)
    """
    rng = random.Random(seed)
    
    # Build lookup
    utt_to_duration = {}
    for _, row in df.iterrows():
        utt_id = row['utt_id']
        utt_to_duration[utt_id] = row['duration_sec']
    
    selected = []
    total_dur = 0.0
    remaining = ref_pool.copy()
    rng.shuffle(remaining)
    
    for utt_id in remaining:
        dur = utt_to_duration.get(utt_id, 0.0)
        if total_dur + dur <= target_duration + tolerance:
            selected.append(utt_id)
            total_dur += dur
            if total_dur >= target_duration - tolerance:
                break
    
    return selected, total_dur


def generate_coverage_pairs(df: pd.DataFrame, source_speakers: Set[str],
                            target_speakers: Set[str], source_utts: Dict[str, List[str]],
                            ref_pools: Dict[str, List[str]], inventory: Set[str],
                            seed: int) -> pd.DataFrame:
    """
    Generate coverage-based pairs.
    
    Returns DataFrame with columns: pair_id, source_utt_id, source_path, target_speaker_id,
    ref_utt_ids_json, ref_paths_json, ref_total_sec, inventory_id, coverage_target,
    coverage_achieved, selection_method, seed
    """
    print("Generating coverage pairs...")
    
    # Build lookup dictionaries
    utt_to_phones = {}
    utt_to_path = {}
    utt_to_duration = {}
    
    for _, row in df.iterrows():
        utt_id = row['utt_id']
        phones_str = row['phonemes']
        phones_set = set(phones_str.split()) if phones_str else set()
        utt_to_phones[utt_id] = phones_set
        utt_to_path[utt_id] = row['path']
        utt_to_duration[utt_id] = row['duration_sec']
    
    pairs = []
    pair_id = 0
    
    # For each target speaker, build reference sets
    target_ref_sets = {}  # (target_speaker_id, coverage_target, method, seed) -> (ref_utt_ids, ref_phones_set)
    
    for target_speaker_id in target_speakers:
        ref_pool = ref_pools.get(target_speaker_id, [])
        if not ref_pool:
            continue
        
        for coverage_target in COVERAGE_TARGETS:
            # Greedy selection
            greedy_refs, greedy_dur = greedy_coverage_selection(
                ref_pool, df, inventory, REF_BUDGET_SEC
            )
            if greedy_refs:
                greedy_phones = set()
                for ref_id in greedy_refs:
                    greedy_phones.update(utt_to_phones.get(ref_id, set()))
                target_ref_sets[(target_speaker_id, coverage_target, 'greedy', seed)] = (
                    greedy_refs, greedy_phones
                )
            
            # Random baselines
            for baseline_idx in range(RANDOM_BASELINES):
                baseline_seed = seed + baseline_idx + 1
                random_refs, random_dur = random_coverage_selection(
                    ref_pool, df, REF_BUDGET_SEC, baseline_seed
                )
                if random_refs:
                    random_phones = set()
                    for ref_id in random_refs:
                        random_phones.update(utt_to_phones.get(ref_id, set()))
                    target_ref_sets[(target_speaker_id, coverage_target, 'random', baseline_seed)] = (
                        random_refs, random_phones
                    )
    
    # Pair each source utterance with each target reference set
    for source_speaker_id, source_utt_ids in source_utts.items():
        for source_utt_id in source_utt_ids:
            for (target_speaker_id, coverage_target, method, set_seed), (ref_utt_ids, ref_phones) in target_ref_sets.items():
                coverage_achieved = compute_coverage(ref_phones, inventory)
                
                ref_paths = [utt_to_path[uid] for uid in ref_utt_ids]
                ref_total_sec = sum(utt_to_duration.get(uid, 0.0) for uid in ref_utt_ids)
                
                pairs.append({
                    'pair_id': pair_id,
                    'source_utt_id': source_utt_id,
                    'source_path': utt_to_path[source_utt_id],
                    'target_speaker_id': target_speaker_id,
                    'ref_utt_ids_json': json.dumps(ref_utt_ids),
                    'ref_paths_json': json.dumps(ref_paths),
                    'ref_total_sec': ref_total_sec,
                    'inventory_id': 'en_libritts_inventory_v1',
                    'coverage_target': coverage_target,
                    'coverage_achieved': coverage_achieved,
                    'selection_method': method,
                    'seed': set_seed
                })
                pair_id += 1
    
    df_pairs = pd.DataFrame(pairs)
    print(f"Generated {len(df_pairs)} coverage pairs")
    
    return df_pairs


def print_summary_stats(df_utterances: pd.DataFrame, df_phon: pd.DataFrame,
                        df_sim: pd.DataFrame, df_cov: pd.DataFrame, inventory: Set[str]):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    print(f"\nUtterances indexed:")
    print(f"  Total utterances: {len(df_utterances)}")
    print(f"  Unique speakers: {df_utterances['speaker_id'].nunique()}")
    print(f"  Unique chapters: {df_utterances['chapter_id'].nunique()}")
    print(f"  Total duration: {df_utterances['duration_sec'].sum():.2f} seconds ({df_utterances['duration_sec'].sum()/3600:.2f} hours)")
    
    print(f"\nPhoneme inventory:")
    print(f"  Unique phones: {len(inventory)}")
    
    print(f"\nSimilarity pairs:")
    print(f"  Total pairs: {len(df_sim)}")
    if len(df_sim) > 0:
        print(f"  By bin:")
        for bin_name in ['LOW', 'MID', 'HIGH']:
            count = len(df_sim[df_sim['sim_bin'] == bin_name])
            print(f"    {bin_name}: {count}")
        print(f"  Average similarity score: {df_sim['sim_score'].mean():.3f}")
        print(f"  Average reference duration: {df_sim['ref_total_sec'].mean():.2f} seconds")
    
    print(f"\nCoverage pairs:")
    print(f"  Total pairs: {len(df_cov)}")
    if len(df_cov) > 0:
        print(f"  By selection method:")
        for method in df_cov['selection_method'].unique():
            count = len(df_cov[df_cov['selection_method'] == method])
            print(f"    {method}: {count}")
        print(f"  By coverage target:")
        for target in sorted(df_cov['coverage_target'].unique()):
            target_df = df_cov[df_cov['coverage_target'] == target]
            print(f"    {target:.1f}: {len(target_df)} pairs, "
                  f"achieved coverage: {target_df['coverage_achieved'].mean():.3f} "
                  f"(min={target_df['coverage_achieved'].min():.3f}, "
                  f"max={target_df['coverage_achieved'].max():.3f})")
        print(f"  Overall achieved coverage: "
              f"mean={df_cov['coverage_achieved'].mean():.3f}, "
              f"min={df_cov['coverage_achieved'].min():.3f}, "
              f"max={df_cov['coverage_achieved'].max():.3f}")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Generate kNN-VC pairing lists from LibriTTS dataset'
    )
    parser.add_argument(
        '--libritts_root',
        type=str,
        required=True,
        help='Path to LibriTTS root directory'
    )
    parser.add_argument(
        '--out_dir',
        type=str,
        default='outputs',
        help='Output directory (default: outputs)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help=f'Random seed (default: {DEFAULT_SEED})'
    )
    
    args = parser.parse_args()
    
    libritts_root = Path(args.libritts_root)
    out_dir = Path(args.out_dir)
    seed = args.seed
    
    # Set random seed for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    
    if not libritts_root.exists():
        raise ValueError(f"LibriTTS root directory does not exist: {libritts_root}")
    
    print(f"LibriTTS root: {libritts_root}")
    print(f"Output directory: {out_dir}")
    print(f"Seed: {seed}\n")
    
    # Phase 1: Index utterances
    df_utterances = index_utterances(libritts_root, out_dir)
    
    # Phase 2: Phonemize
    cache_file = out_dir / '.phoneme_cache.json'
    df_phon = phonemize_utterances(df_utterances, libritts_root, out_dir, cache_file)
    
    # Phase 3: Select speakers
    source_speakers, target_speakers, source_utts, ref_pools = select_speakers(df_phon, seed)
    
    # Phase 4: Build inventory
    inventory = build_inventory(df_phon, out_dir)
    
    # Phase 5: Generate similarity pairs
    df_sim = generate_similarity_pairs(
        df_phon, source_speakers, target_speakers, source_utts, ref_pools, seed
    )
    df_sim.to_csv(out_dir / 'pairs_similarity.csv', index=False)
    
    # Phase 6: Generate coverage pairs
    df_cov = generate_coverage_pairs(
        df_phon, source_speakers, target_speakers, source_utts, ref_pools, inventory, seed
    )
    df_cov.to_csv(out_dir / 'pairs_coverage.csv', index=False)
    
    # Phase 7: Print summary
    print_summary_stats(df_utterances, df_phon, df_sim, df_cov, inventory)
    
    print("Pipeline completed successfully!")


if __name__ == '__main__':
    main()

