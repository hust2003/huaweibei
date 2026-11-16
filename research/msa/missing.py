from __future__ import annotations

import random
import hashlib
from typing import Dict, Iterable, Optional, Sequence

import torch

MODALITIES = ('text', 'audio', 'vision')
_CODE_TO_NAME = {'T': 'text', 'A': 'audio', 'V': 'vision'}


def _clone_batch(batch):
    return {
        k: (v.clone() if torch.is_tensor(v) else list(v) if isinstance(v, list) else v)
        for k, v in batch.items()
    }


def _weighted_choice(choices: Sequence[str], weights: Optional[Dict[str, float]] = None) -> str:
    if not weights:
        return random.choice(list(choices))
    ws = [max(0.0, float(weights.get(c, 0.0))) for c in choices]
    if sum(ws) <= 0:
        return random.choice(list(choices))
    return random.choices(list(choices), weights=ws, k=1)[0]


def _positive_composition(total: int, parts: int) -> list[int]:
    """Random positive integer composition of ``total`` into ``parts`` pieces."""
    total = int(total)
    parts = max(1, min(int(parts), total))
    out = [1] * parts
    for _ in range(total - parts):
        out[random.randrange(parts)] += 1
    return out


def _nonnegative_composition(total: int, parts: int) -> list[int]:
    """Random non-negative integer composition; sizes are tiny (<=50), so unit allocation is fine."""
    total = max(0, int(total))
    parts = max(1, int(parts))
    out = [0] * parts
    for _ in range(total):
        out[random.randrange(parts)] += 1
    return out


def _content_indices(batch, b: int) -> torch.Tensor:
    """Return aligned content positions eligible for synthetic corruption.

    We keep BERT special tokens ([CLS]=101, [SEP]=102) and padding untouched. This matters
    because aligned MOSEI audio/vision commonly contain structural zeros at those special positions,
    which must not be confused with artificial missingness.
    """
    mask = batch['content_mask'][b].clone()
    tb = batch.get('text_bert')
    if tb is not None:
        ids = tb[b, 0]
        mask &= (ids != 0) & (ids != 101) & (ids != 102)
    return torch.where(mask)[0]


def _single_block(valid_idx: torch.Tensor, target_n: int, position: str = 'random') -> torch.Tensor:
    n = int(valid_idx.numel())
    if n == 0:
        return valid_idx
    target_n = max(1, min(int(target_n), n))
    if position == 'begin':
        st = 0
    elif position == 'middle':
        st = max(0, (n - target_n) // 2)
    elif position == 'end':
        st = max(0, n - target_n)
    else:
        st = random.randint(0, max(0, n - target_n))
    return valid_idx[st:st + target_n]


def _multi_blocks(valid_idx: torch.Tensor, target_n: int, n_blocks: int) -> torch.Tensor:
    """Generate several non-overlapping contiguous blocks with exactly target_n positions.

    The blocks are contiguous in the aligned *content* sequence. This includes one-position
    blocks, which are still valid continuous intervals and are important for short local failures.
    """
    n = int(valid_idx.numel())
    if n == 0:
        return valid_idx
    target_n = max(1, min(int(target_n), n))
    n_blocks = max(1, min(int(n_blocks), target_n))
    lengths = _positive_composition(target_n, n_blocks)
    gap_total = n - target_n
    # When space allows, reserve at least one observed position between adjacent blocks
    # so a requested multi-block corruption is genuinely separated.
    if n_blocks > 1 and gap_total >= n_blocks - 1:
        gaps = [0] * (n_blocks + 1)
        for j in range(1, n_blocks): gaps[j] = 1
        extra = _nonnegative_composition(gap_total - (n_blocks - 1), n_blocks + 1)
        gaps = [a + b for a, b in zip(gaps, extra)]
    else:
        gaps = _nonnegative_composition(gap_total, n_blocks + 1)
    chosen = []
    cursor = gaps[0]
    for j, bl in enumerate(lengths):
        chosen.append(valid_idx[cursor:cursor + bl])
        cursor += bl + gaps[j + 1]
    return torch.cat(chosen) if chosen else valid_idx[:0]


def _sample_indices(valid_idx: torch.Tensor, target_n: int, *, position: Optional[str],
                    multiblock_prob: float, min_blocks: int, max_blocks: int) -> torch.Tensor:
    if position == 'random_positions':
        # Python RNG is seeded per sample by apply_fixed_missing, independent of torch/dropout RNG.
        return valid_idx[sorted(random.sample(range(int(valid_idx.numel())),int(target_n)))]
    # For controlled position experiments, use exactly one block so 'begin/middle/end' is interpretable.
    if position is not None:
        return _single_block(valid_idx, target_n, position)
    if random.random() >= float(multiblock_prob):
        return _single_block(valid_idx, target_n, 'random')
    max_b = min(max(1, int(max_blocks)), int(target_n))
    min_b = min(max(1, int(min_blocks)), max_b)
    k = random.randint(min_b, max_b)
    return _multi_blocks(valid_idx, target_n, k)


def _apply_one_modality(out, b: int, name: str, inds: torch.Tensor):
    if inds.numel() == 0:
        return
    out[f'requested_missing_{name}'][b, inds] = True
    original=out[f'original_obs_{name}'][b, inds]
    out[f'synthetic_missing_{name}'][b, inds] = original & out['content_mask'][b, inds]
    out[f'obs_{name}'][b, inds] = False
    if name == 'text':
        if out.get('text_bert') is not None:
            # Attachment 3 encodes missing text using BERT [UNK] id=100 rather than all zeros.
            out['text_bert'][b, 0, inds] = 100
            out['text_bert'][b, 1, inds] = 1
        if 'text' in out:
            out['text'][b, inds] = 0
    elif name == 'audio':
        out['audio'][b, inds] = 0
    elif name == 'vision':
        out['vision'][b, inds] = 0


def apply_block_missing(
    batch,
    prob: float = 0.9,
    min_rate: float = 0.05,
    max_rate: float = 0.5,
    synchronous_prob: float = 0.9,
    pattern_choices: Optional[Sequence[str]] = None,
    pattern_weights: Optional[Dict[str, float]] = None,
    fixed_rate: Optional[float] = None,
    fixed_pattern: Optional[str] = None,
    fixed_position: Optional[str] = None,
    multiblock_prob: float = 0.8,
    min_blocks: int = 1,
    max_blocks: int = 5,
    extra_independent_prob: float = 0.08,
):
    """Apply local missingness while preserving the Attachment-3 input convention.

    Key design points:
    - local rather than whole-modality deletion;
    - supports multiple short contiguous blocks in one sample;
    - multi-modal blocks can be highly synchronized across modalities;
    - text corruption is represented by BERT [UNK]=100, audio/vision by all-zero vectors;
    - [CLS]/[SEP]/padding are protected from synthetic corruption.

    ``fixed_position`` is intended for report-grade robustness experiments and forces one block.
    Training should leave it as None to enable multi-block augmentation.
    """
    out = _clone_batch(batch)
    if fixed_rate is not None and not 0 <= float(fixed_rate) <= 1:
        raise ValueError('fixed_rate must be in [0,1]')
    if not 0 <= float(min_rate) <= float(max_rate) <= 1:
        raise ValueError('expected 0 <= min_rate <= max_rate <= 1')
    B, L = batch['valid_mask'].shape
    device = batch['valid_mask'].device
    for m in MODALITIES:
        out[f'synthetic_missing_{m}'] = torch.zeros((B, L), dtype=torch.bool, device=device)
        out[f'requested_missing_{m}'] = torch.zeros((B, L), dtype=torch.bool, device=device)
        out[f'original_obs_{m}'] = batch.get(f'original_obs_{m}',batch[f'obs_{m}']).clone()

    choices = list(pattern_choices or ['T', 'A', 'V', 'TA', 'TV', 'AV', 'TAV'])
    sampled_patterns = []
    sampled_rates = []

    for b in range(B):
        if fixed_pattern is None and random.random() > float(prob):
            sampled_patterns.append('NONE')
            sampled_rates.append(0.0)
            continue

        valid_idx = _content_indices(batch, b)
        n = int(valid_idx.numel())
        if n <= 0:
            sampled_patterns.append('NONE')
            sampled_rates.append(0.0)
            continue

        rate = float(fixed_rate if fixed_rate is not None else random.uniform(float(min_rate), float(max_rate)))
        # Floor matches the stated protocol, including an exact no-op at rate zero.
        target_n = min(n, int(n * rate))
        pat = fixed_pattern or _weighted_choice(choices, pattern_weights)
        sampled_patterns.append(pat)
        sampled_rates.append(target_n / max(n, 1))
        if target_n == 0:
            continue

        common = _sample_indices(
            valid_idx, target_n,
            position=fixed_position,
            multiblock_prob=multiblock_prob,
            min_blocks=min_blocks,
            max_blocks=max_blocks,
        )

        active = [c for c in ('T', 'A', 'V') if c in pat]
        masks = {}
        for c in active:
            if len(active) > 1 and random.random() < float(synchronous_prob):
                inds = common
            else:
                inds = _sample_indices(
                    valid_idx, target_n,
                    position=fixed_position,
                    multiblock_prob=multiblock_prob,
                    min_blocks=min_blocks,
                    max_blocks=max_blocks,
                )
            masks[c] = inds

        # Small modality-specific extra corruption keeps the model robust to imperfect synchronization
        # without turning the primary augmentation into whole-modality dropout.
        if fixed_position is None and active and random.random() < float(extra_independent_prob):
            c = random.choice(active)
            extra_n = max(1, min(3, target_n, n))
            extra = _single_block(valid_idx, extra_n, 'random')
            masks[c] = torch.unique(torch.cat([masks[c], extra]), sorted=True)

        for c, inds in masks.items():
            _apply_one_modality(out, b, _CODE_TO_NAME[c], inds)

    out['synthetic_pattern'] = sampled_patterns
    out['synthetic_rate'] = torch.tensor(sampled_rates, dtype=torch.float32, device=device)
    denom=out['content_mask'].sum(1).clamp_min(1)
    for m in MODALITIES:
        out[f'requested_rate_{m}']=out[f'requested_missing_{m}'].sum(1)/denom
        out[f'new_missing_rate_{m}']=out[f'synthetic_missing_{m}'].sum(1)/denom
        out[f'final_missing_rate_{m}']=(out['content_mask'] & ~out[f'obs_{m}']).sum(1)/denom
    return out


def apply_fixed_missing(batch,*,mask_seed,**kwargs):
    """Evaluation perturbations depend on sample ID, condition and mask seed, never batching."""
    rows=[]
    state=random.getstate()
    try:
        for i,sid in enumerate(batch['id']):
            row={k:v[i:i+1] if torch.is_tensor(v) or isinstance(v,list) else v for k,v in batch.items()}
            signature=f'{mask_seed}|{sid}|{sorted(kwargs.items())}'
            random.seed(int.from_bytes(hashlib.sha256(signature.encode()).digest()[:8],'big'))
            rows.append(apply_block_missing(row,**kwargs))
    finally:
        random.setstate(state)
    return {k:torch.cat([r[k] for r in rows],0) if torch.is_tensor(rows[0][k]) else
            [v for r in rows for v in r[k]] if isinstance(rows[0][k],list) else rows[0][k]
            for k in rows[0]}
