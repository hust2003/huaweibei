from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import list_pkls, load_single_sample


def _content_mask(batch):
    valid = batch['valid_mask'][0].numpy().astype(bool)
    if batch.get('text_bert') is not None:
        ids = batch['text_bert'][0, 0].numpy()
        valid &= (ids != 0) & (ids != 101) & (ids != 102)
    return valid


def _runs(mask: np.ndarray) -> list[int]:
    mask = np.asarray(mask, bool)
    out = []
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < len(mask) and mask[j]:
            j += 1
        out.append(j - i)
        i = j
    return out


def _jaccard(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def main():
    ap = argparse.ArgumentParser(description='Descriptive Attachment-3 missingness audit. Never used for model fitting.')
    ap.add_argument('--folder', required=True)
    ap.add_argument('--result-dir', default=str(ROOT / 'result/result2'))
    args = ap.parse_args()

    out = Path(args.result_dir)
    figdir = out / 'figures' / 'attachment3_input_audit'
    figdir.mkdir(parents=True, exist_ok=True)

    rows = []
    block_lengths = {'text': [], 'audio': [], 'vision': []}
    matrices = {'text': [], 'audio': [], 'vision': []}

    for p in list_pkls(args.folder):
        b = load_single_sample(p)
        content = _content_mask(b)
        masks = {
            'text': content & ~b['obs_text'][0].numpy().astype(bool),
            'audio': content & ~b['obs_audio'][0].numpy().astype(bool),
            'vision': content & ~b['obs_vision'][0].numpy().astype(bool),
        }
        n = max(1, int(content.sum()))
        rec = {'id': b['id'][0], 'content_length': int(content.sum())}
        for m in masks:
            idx = np.where(masks[m])[0]
            rec[f'{m}_missing_count'] = int(len(idx))
            rec[f'{m}_missing_rate'] = float(len(idx) / n)
            rec[f'{m}_missing_positions'] = ';'.join(map(str, idx.tolist()))
            runs = _runs(masks[m])
            rec[f'{m}_num_blocks'] = len(runs)
            rec[f'{m}_max_block_length'] = max(runs) if runs else 0
            block_lengths[m].extend(runs)
            matrices[m].append(masks[m].astype(int))
        rec['text_audio_exact'] = bool(np.array_equal(masks['text'], masks['audio']))
        rec['text_vision_exact'] = bool(np.array_equal(masks['text'], masks['vision']))
        rec['audio_vision_exact'] = bool(np.array_equal(masks['audio'], masks['vision']))
        rec['triple_exact'] = bool(rec['text_audio_exact'] and rec['text_vision_exact'])
        rec['jaccard_text_audio'] = _jaccard(masks['text'], masks['audio'])
        rec['jaccard_text_vision'] = _jaccard(masks['text'], masks['vision'])
        rec['jaccard_audio_vision'] = _jaccard(masks['audio'], masks['vision'])
        rows.append(rec)

    df = pd.DataFrame(rows).sort_values('id')
    df.to_csv(out / 'attachment3_missingness_audit.csv', index=False)

    summary = {
        'purpose': 'descriptive input audit only; not used for training, hyperparameter selection, threshold tuning, or pseudo-labeling',
        'n_samples': int(len(df)),
        'samples_with_text_missing': int((df.text_missing_count > 0).sum()),
        'samples_with_audio_missing': int((df.audio_missing_count > 0).sum()),
        'samples_with_vision_missing': int((df.vision_missing_count > 0).sum()),
        'text_audio_exact_count': int(df.text_audio_exact.sum()),
        'text_vision_exact_count': int(df.text_vision_exact.sum()),
        'audio_vision_exact_count': int(df.audio_vision_exact.sum()),
        'triple_exact_count': int(df.triple_exact.sum()),
        'mean_missing_rate': {m: float(df[f'{m}_missing_rate'].mean()) for m in ['text','audio','vision']},
        'mean_pairwise_jaccard': {
            'text_audio': float(df.jaccard_text_audio.mean()),
            'text_vision': float(df.jaccard_text_vision.mean()),
            'audio_vision': float(df.jaccard_audio_vision.mean()),
        },
        'block_length_counts': {m: {str(k): int(v) for k, v in sorted(Counter(block_lengths[m]).items())} for m in block_lengths},
    }
    with open(out / 'attachment3_missingness_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 1) Missing-rate comparison per sample.
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    ax.plot(x, df.text_missing_rate, marker='o', label='Text')
    ax.plot(x, df.audio_missing_rate, marker='o', label='Audio')
    ax.plot(x, df.vision_missing_rate, marker='o', label='Vision')
    ax.set(xlabel='Attachment 3 sample index', ylabel='Local missing rate', title='Attachment 3 input missingness by modality')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(figdir / 'missing_rate_by_sample.png', dpi=220); plt.close(fig)

    # 2) Pairwise synchronization / Jaccard distribution.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([df.jaccard_text_audio, df.jaccard_text_vision, df.jaccard_audio_vision], tick_labels=['T-A','T-V','A-V'])
    ax.set(ylabel='Jaccard overlap of missing positions', title='Pairwise synchronization of local missingness')
    ax.set_ylim(0, 1.02); ax.grid(axis='y', alpha=.2); fig.tight_layout(); fig.savefig(figdir / 'missing_position_jaccard.png', dpi=220); plt.close(fig)

    # 3) Block-length distribution.
    all_lengths = sorted(set(sum(block_lengths.values(), [])))
    if all_lengths:
        fig, ax = plt.subplots(figsize=(9, 5))
        width = .25
        for j, m in enumerate(['text','audio','vision']):
            c = Counter(block_lengths[m]); vals = [c.get(k, 0) for k in all_lengths]
            ax.bar(np.arange(len(all_lengths)) + (j-1)*width, vals, width=width, label=m.title())
        ax.set_xticks(np.arange(len(all_lengths)), all_lengths)
        ax.set(xlabel='Contiguous missing-block length', ylabel='Number of blocks', title='Local missing-block length distribution')
        ax.legend(); fig.tight_layout(); fig.savefig(figdir / 'block_length_distribution.png', dpi=220); plt.close(fig)

    # 4-6) Position heatmaps.
    for m in ['text','audio','vision']:
        mat = np.stack(matrices[m], axis=0) if matrices[m] else np.zeros((0,50))
        fig, ax = plt.subplots(figsize=(11, 6))
        im = ax.imshow(mat, aspect='auto', interpolation='nearest')
        ax.set(xlabel='Aligned sequence position', ylabel='Attachment 3 sample', title=f'{m.title()} local missing-position map')
        fig.colorbar(im, ax=ax, label='Missing indicator'); fig.tight_layout(); fig.savefig(figdir / f'{m}_missing_position_heatmap.png', dpi=220); plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Saved descriptive audit to', out)


if __name__ == '__main__':
    main()
