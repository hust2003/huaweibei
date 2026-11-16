#!/usr/bin/env python3
"""
Visualize alignment quality: before (truncate-pad) vs after (forced alignment).
"""
from __future__ import annotations
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.gridspec import GridSpec


def load_features(pkl_path: str) -> dict:
    """Load feature pickle."""
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def visualize_alignment_comparison(
    old_pkl: str,
    new_pkl: str,
    sample_idx: int,
    output_dir: str
):
    """
    Compare old vs new alignment for a single sample.
    
    Shows:
    1. Old method: truncate-and-pad (no temporal correspondence)
    2. New method: word-level forced alignment (temporal correspondence)
    """
    old_data = load_features(old_pkl)
    new_data = load_features(new_pkl)
    
    # Get test split
    old_split = old_data.get('test', next(iter(old_data.values())))
    new_split = new_data.get('test', next(iter(new_data.values())))
    
    sample_id = old_split['id'][sample_idx]
    
    # Extract features
    old_text = old_split['text'][sample_idx]
    old_audio = old_split['audio'][sample_idx]
    old_vision = old_split['vision'][sample_idx]
    
    new_text = new_split['text'][sample_idx]
    new_audio = new_split['audio'][sample_idx]
    new_vision = new_split['vision'][sample_idx]
    
    # Get words (only in new method)
    words = new_split.get('words', [None] * 50)[sample_idx]
    
    # Create figure
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    # Left column: old method
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[2, 0])
    
    # Right column: new method
    ax4 = fig.add_subplot(gs[0, 1])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[2, 1])
    
    # Plot old method (truncate-pad)
    plot_features(ax1, old_text.T, "Text (BERT 768-d)", cmap='viridis')
    plot_features(ax2, old_audio.T, "Audio (openSMILE 25-d)", cmap='plasma')
    plot_features(ax3, old_vision.T, "Vision (OpenFace 171-d)", cmap='cividis')
    
    ax1.set_title("OLD: Truncate-and-Pad\n(No temporal correspondence)", fontweight='bold')
    
    # Plot new method (forced alignment)
    plot_features(ax4, new_text.T, "Text (BERT 768-d)", cmap='viridis')
    plot_features(ax5, new_audio.T, "Audio (openSMILE 25-d)", cmap='plasma')
    plot_features(ax6, new_vision.T, "Vision (OpenFace 171-d)", cmap='cividis')
    
    ax4.set_title("NEW: Word-Level Forced Alignment\n(Frame i = same word)", fontweight='bold', color='green')
    
    # Add word labels to new method
    if words and words[0] != '<ERROR>':
        # Show word boundaries
        word_positions = []
        current_word = None
        for i, word in enumerate(words[:50]):
            if word != current_word and word != '<PAD>':
                word_positions.append((i, word))
                current_word = word
        
        # Add vertical lines at word boundaries
        for pos, word in word_positions[:10]:  # Show first 10 words
            for ax in [ax4, ax5, ax6]:
                ax.axvline(pos, color='white', linestyle='--', alpha=0.5, linewidth=0.8)
    
    # Add sample ID
    fig.suptitle(f"Sample: {sample_id}", fontsize=14, fontweight='bold', y=0.98)
    
    # Save
    output_path = Path(output_dir) / f"alignment_comparison_{sample_idx}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ Saved: {output_path}")


def plot_features(ax, features, title, cmap='viridis'):
    """Plot feature heatmap."""
    im = ax.imshow(features, aspect='auto', cmap=cmap, interpolation='nearest')
    ax.set_xlabel("Temporal Position (0-49)", fontsize=10)
    ax.set_ylabel("Feature Dimension", fontsize=10)
    ax.set_title(title, fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def compute_alignment_metrics(
    old_pkl: str,
    new_pkl: str,
    output_csv: str
):
    """
    Compute quantitative metrics comparing old vs new alignment.
    
    Metrics:
    1. Temporal consistency: variance of feature norms across frames
    2. Word-level synchrony: correlation between modalities at word boundaries
    3. Effective length utilization
    """
    import pandas as pd
    
    old_data = load_features(old_pkl)
    new_data = load_features(new_pkl)
    
    old_split = old_data.get('test', next(iter(old_data.values())))
    new_split = new_data.get('test', next(iter(new_data.values())))
    
    records = []
    N = len(old_split['id'])
    
    for i in range(N):
        sample_id = old_split['id'][i]
        
        # Old method stats
        old_audio = old_split['audio'][i]
        old_vision = old_split['vision'][i]
        old_text = old_split['text'][i]
        
        old_audio_norm = np.linalg.norm(old_audio, axis=1)
        old_vision_norm = np.linalg.norm(old_vision, axis=1)
        
        old_temporal_var = (old_audio_norm.var() + old_vision_norm.var()) / 2
        old_av_corr = np.corrcoef(old_audio_norm, old_vision_norm)[0, 1]
        
        # New method stats
        new_audio = new_split['audio'][i]
        new_vision = new_split['vision'][i]
        new_text = new_split['text'][i]
        
        new_audio_norm = np.linalg.norm(new_audio, axis=1)
        new_vision_norm = np.linalg.norm(new_vision, axis=1)
        
        new_temporal_var = (new_audio_norm.var() + new_vision_norm.var()) / 2
        new_av_corr = np.corrcoef(new_audio_norm, new_vision_norm)[0, 1]
        
        # Has timestamp mapping
        has_timestamp = new_split.get('words', [['<ERROR>']]*N)[i][0] != '<ERROR>'
        
        records.append({
            'sample_id': sample_id,
            'old_temporal_variance': old_temporal_var,
            'new_temporal_variance': new_temporal_var,
            'old_audio_vision_corr': old_av_corr,
            'new_audio_vision_corr': new_av_corr,
            'has_word_timestamps': has_timestamp,
            'improvement': 'better' if new_av_corr > old_av_corr else 'worse'
        })
    
    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    
    print(f"\n✓ Alignment metrics saved: {output_csv}")
    print(f"  Mean old A-V corr: {df['old_audio_vision_corr'].mean():.3f}")
    print(f"  Mean new A-V corr: {df['new_audio_vision_corr'].mean():.3f}")
    print(f"  Samples with timestamps: {df['has_word_timestamps'].sum()}/{len(df)}")


if __name__ == '__main__':
    import argparse
    
    ap = argparse.ArgumentParser(description="Compare old vs new alignment")
    ap.add_argument('--old', required=True, help='Old features (truncate-pad)')
    ap.add_argument('--new', required=True, help='New features (forced alignment)')
    ap.add_argument('--output-dir', required=True, help='Output directory')
    ap.add_argument('--sample-indices', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                    help='Sample indices to visualize')
    args = ap.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Visualize selected samples
    for idx in args.sample_indices:
        visualize_alignment_comparison(
            args.old, args.new, idx, str(output_dir)
        )
    
    # Compute metrics
    compute_alignment_metrics(
        args.old, args.new, str(output_dir / 'alignment_metrics.csv')
    )
    
    print(f"\n✓ All visualizations saved to {output_dir}")
