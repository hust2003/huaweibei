#!/usr/bin/env python3
"""
Auto-generate case studies from real Attachment4 predictions and explanations.
Prevents manual fabrication of examples.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def select_representative_cases(csv_path: Path, n_cases: int = 5):
    """
    Automatically select representative cases from real predictions.
    Ensures all selected sample IDs are unique.
    
    Selection criteria:
    1. High-confidence Positive (p_positive > 0.75)
    2. High-confidence Negative (p_negative > 0.75)
    3. Neutral (pred_class == 1)
    4. Vision-dominant (contribution_vision > 0.5)
    5. Text-dominant (contribution_text > 0.6)
    """
    df = pd.read_csv(csv_path)
    
    cases = {}
    used_ids = set()
    
    # 1. High-confidence positive
    pos_candidates = df[(df['pred_class'] == 2) & (df['p_positive'] > 0.75)]
    pos_candidates = pos_candidates[~pos_candidates['id'].isin(used_ids)]
    if len(pos_candidates) > 0:
        selected = pos_candidates.iloc[0]
        cases['high_conf_positive'] = selected
        used_ids.add(selected['id'])
    
    # 2. High-confidence negative
    neg_candidates = df[(df['pred_class'] == 0) & (df['p_negative'] > 0.75)]
    neg_candidates = neg_candidates[~neg_candidates['id'].isin(used_ids)]
    if len(neg_candidates) > 0:
        selected = neg_candidates.iloc[0]
        cases['high_conf_negative'] = selected
        used_ids.add(selected['id'])
    
    # 3. Neutral
    neutral_candidates = df[df['pred_class'] == 1]
    neutral_candidates = neutral_candidates[~neutral_candidates['id'].isin(used_ids)]
    if len(neutral_candidates) > 0:
        selected = neutral_candidates.iloc[0]
        cases['neutral'] = selected
        used_ids.add(selected['id'])
    
    # 4. Vision-dominant
    vision_candidates = df[df['contribution_vision'] > 0.5].sort_values('contribution_vision', ascending=False)
    vision_candidates = vision_candidates[~vision_candidates['id'].isin(used_ids)]
    if len(vision_candidates) > 0:
        selected = vision_candidates.iloc[0]
        cases['vision_dominant'] = selected
        used_ids.add(selected['id'])
    
    # 5. Text-dominant
    text_candidates = df[df['contribution_text'] > 0.6].sort_values('contribution_text', ascending=False)
    text_candidates = text_candidates[~text_candidates['id'].isin(used_ids)]
    if len(text_candidates) > 0:
        selected = text_candidates.iloc[0]
        cases['text_dominant'] = selected
        used_ids.add(selected['id'])
    
    # Verify uniqueness
    case_ids = [row['id'] for row in cases.values()]
    assert len(case_ids) == len(set(case_ids)), "ERROR: Duplicate sample IDs found in cases!"
    
    return cases


def format_case_markdown(case_type: str, row: pd.Series) -> str:
    """Format a single case as markdown."""
    md = f"\n### Case {row['id']}: {case_type.replace('_', ' ').title()}\n\n"
    
    md += f"**Predicted Sentiment**: {row['pred_label']} (Class {row['pred_class']})\n\n"
    md += f"**Confidence**: Negative={row['p_negative']:.3f}, Neutral={row['p_neutral']:.3f}, Positive={row['p_positive']:.3f}\n\n"
    md += f"**Predicted Intensity**: {row['pred_regression']:.3f}\n\n"
    
    md += f"**Raw Text**: \"{row['raw_text']}\"\n\n"
    
    md += f"**Video Duration**: {row['video_duration_sec']:.2f} seconds\n\n"
    
    md += "**Modality Contributions (Shapley)**:\n\n"
    md += f"- Text: {row['contribution_text']:.3f} (Shapley: {row['shapley_text']:.4f})\n"
    md += f"- Audio: {row['contribution_audio']:.3f} (Shapley: {row['shapley_audio']:.4f})\n"
    md += f"- Vision: {row['contribution_vision']:.3f} (Shapley: {row['shapley_vision']:.4f})\n"
    md += f"- **Main Modality**: {row['main_modality']}\n\n"
    
    if pd.notna(row.get('key_text_tokens')):
        md += f"**Key Text Tokens**: {row['key_text_tokens']}\n\n"
    
    if pd.notna(row.get('text_top_time_sec_approx')):
        md += f"**Text Key Position**: ~{row['text_top_time_sec_approx']:.2f}s ({row['text_top_time_start_sec_approx']:.2f}-{row['text_top_time_end_sec_approx']:.2f}s)\n\n"
    
    if pd.notna(row.get('audio_top_time_sec_approx')):
        md += f"**Audio Key Position**: ~{row['audio_top_time_sec_approx']:.2f}s ({row['audio_top_time_start_sec_approx']:.2f}-{row['audio_top_time_end_sec_approx']:.2f}s)\n\n"
    
    if pd.notna(row.get('vision_top_time_sec_approx')):
        md += f"**Vision Key Position**: ~{row['vision_top_time_sec_approx']:.2f}s ({row['vision_top_time_start_sec_approx']:.2f}-{row['vision_top_time_end_sec_approx']:.2f}s)\n\n"
    
    if pd.notna(row.get('keyframe_path')) and row['keyframe_path']:
        md += f"**Key Frame**: `{row['keyframe_path']}`\n\n"
    
    md += f"**Time Mapping Note**: {row.get('time_note', 'Approximate proportional mapping')}\n\n"
    
    md += "---\n"
    
    return md


def main():
    csv_path = ROOT / 'result/result3/attachment4_predictions_and_explanations.csv'
    output_path = ROOT / 'result/result3/case_studies.md'
    
    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        return
    
    cases = select_representative_cases(csv_path)
    
    md = "# Problem 3: Representative Case Studies\n\n"
    md += "**Generated from**: `result/result3/attachment4_predictions_and_explanations.csv`\n\n"
    md += "**Selection Criteria**: Automatically selected based on confidence, modality dominance, and sentiment distribution.\n\n"
    md += f"**Total Cases Selected**: {len(cases)}\n\n"
    md += "⚠️ **IMPORTANT**: All case information below is extracted from real predictions. "
    md += "DO NOT manually edit or fabricate examples.\n\n"
    md += "="*80 + "\n"
    
    for case_type, row in cases.items():
        md += format_case_markdown(case_type, row)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md, encoding='utf-8')
    
    print(f"✅ Generated {len(cases)} case studies")
    print(f"📄 Saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("CASE SUMMARY")
    print("="*80)
    for case_type, row in cases.items():
        print(f"\n{case_type.upper()}:")
        print(f"  ID: {row['id']}")
        print(f"  Sentiment: {row['pred_label']}")
        print(f"  Main Modality: {row['main_modality']}")
        print(f"  Text: \"{row['raw_text'][:60]}...\"")


if __name__ == '__main__':
    main()
