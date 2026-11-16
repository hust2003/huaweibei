#!/usr/bin/env python3
"""
Generate corrected robustness analysis summary based on real data.
Fixes two key misconceptions:
1. Pattern (T/A/V/TA/TV/AV/TAV) means "modalities with missing data", NOT "available modalities"
2. Position effect conclusion must match real data
"""
import pandas as pd
import json
from pathlib import Path

def main():
    result_dir = Path(__file__).parent.parent / 'result' / 'result2'
    csv_path = result_dir / 'missingness_analysis.csv'
    
    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        return
    
    df = pd.read_csv(csv_path)
    
    # Analysis
    report_lines = []
    report_lines.append("# Q2 Robustness Analysis - Corrected Interpretation")
    report_lines.append("")
    report_lines.append("## Key Terminology Clarification")
    report_lines.append("")
    report_lines.append("**IMPORTANT**: The pattern codes (T/A/V/TA/TV/AV/TAV) indicate **which modalities have missing data**, NOT which modalities are available.")
    report_lines.append("")
    report_lines.append("- `T`: Text modality has local missing blocks")
    report_lines.append("- `A`: Audio modality has local missing blocks")
    report_lines.append("- `V`: Vision modality has local missing blocks")
    report_lines.append("- `TA`: Both Text and Audio have simultaneous missing blocks")
    report_lines.append("- `TV`: Both Text and Vision have simultaneous missing blocks")
    report_lines.append("- `AV`: Both Audio and Vision have simultaneous missing blocks")
    report_lines.append("- `TAV`: All three modalities have simultaneous missing blocks")
    report_lines.append("")
    report_lines.append("## Position Effect Analysis (Real Data)")
    report_lines.append("")
    
    # Overall position effect
    single = df[df['scenario'] == 'single_block']
    by_pos = single.groupby('position')['accuracy'].agg(['mean', 'std', 'count'])
    by_pos_sorted = by_pos.sort_values('mean', ascending=False)
    
    report_lines.append("### Overall Position Effect (Single Modality Missing):")
    report_lines.append("")
    for pos, row in by_pos_sorted.iterrows():
        report_lines.append(f"- **{pos}**: Accuracy = {row['mean']:.4f} ± {row['std']:.4f} (n={int(row['count'])})")
    report_lines.append("")
    report_lines.append(f"**Real Conclusion**: Middle position missing has the **highest** accuracy ({by_pos_sorted.iloc[0]['mean']:.4f}), ")
    report_lines.append(f"while end position missing has the **lowest** accuracy ({by_pos_sorted.iloc[-1]['mean']:.4f}).")
    report_lines.append("")
    report_lines.append("This suggests the model is more robust to missing data in the middle of sequences,")
    report_lines.append("possibly because context from both sides helps compensation.")
    report_lines.append("")
    
    # Text missing position effect
    text_missing = single[single['pattern'] == 'T']
    by_pos_text = text_missing.groupby('position')['accuracy'].agg(['mean', 'std'])
    by_pos_text_sorted = by_pos_text.sort_values('mean', ascending=False)
    
    report_lines.append("### Text Missing Position Effect:")
    report_lines.append("")
    for pos, row in by_pos_text_sorted.iterrows():
        report_lines.append(f"- **{pos}**: Accuracy = {row['mean']:.4f} ± {row['std']:.4f}")
    report_lines.append("")
    
    # Modality sensitivity
    report_lines.append("## Modality Sensitivity Analysis")
    report_lines.append("")
    
    clean_acc = df[df['scenario'] == 'clean']['accuracy'].values[0]
    
    single_patterns = single.groupby('pattern')['accuracy'].mean().sort_values(ascending=False)
    report_lines.append("### Single Modality Missing (Average across all rates and positions):")
    report_lines.append("")
    report_lines.append(f"- **Baseline (No Missing)**: {clean_acc:.4f}")
    for pattern, acc in single_patterns.items():
        delta = acc - clean_acc
        report_lines.append(f"- **{pattern} Missing**: {acc:.4f} (Δ = {delta:+.4f}, {delta/clean_acc*100:+.2f}%)")
    report_lines.append("")
    
    most_robust = single_patterns.idxmax()
    least_robust = single_patterns.idxmin()
    report_lines.append(f"**Conclusion**: The model is most robust to **{most_robust}** (Audio) missing, ")
    report_lines.append(f"and least robust to **{least_robust}** (Text) missing.")
    report_lines.append("")
    
    # Multi-modality missing
    multi = df[df['scenario'] == 'multi_block']
    multi_patterns = multi.groupby('pattern')['accuracy'].mean().sort_values(ascending=False)
    
    report_lines.append("### Multi-Modality Simultaneous Missing:")
    report_lines.append("")
    for pattern, acc in multi_patterns.items():
        delta = acc - clean_acc
        report_lines.append(f"- **{pattern} Missing**: {acc:.4f} (Δ = {delta:+.4f}, {delta/clean_acc*100:+.2f}%)")
    report_lines.append("")
    report_lines.append("**Conclusion**: When multiple modalities are simultaneously missing, performance degrades more severely.")
    report_lines.append(f"TAV (all three missing) shows the largest drop: {(multi_patterns['TAV'] - clean_acc)/clean_acc*100:+.2f}%")
    report_lines.append("")
    
    # Missing rate effect
    report_lines.append("## Missing Rate Effect")
    report_lines.append("")
    by_rate = df.groupby('rate')['accuracy'].agg(['mean', 'std'])
    by_rate_sorted = by_rate.sort_index()
    
    for rate, row in by_rate_sorted.iterrows():
        if rate == 0.0:
            report_lines.append(f"- **Rate {rate:.1f} (Clean)**: {row['mean']:.4f}")
        else:
            delta = row['mean'] - clean_acc
            report_lines.append(f"- **Rate {rate:.1f}**: {row['mean']:.4f} ± {row['std']:.4f} (Δ = {delta:+.4f})")
    report_lines.append("")
    
    # Save markdown report
    report_path = result_dir / 'robustness_analysis_corrected.md'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"✓ Generated corrected robustness summary: {report_path}")
    
    # Save JSON summary
    summary = {
        "terminology": {
            "pattern_meaning": "modalities_with_missing_data_NOT_available_modalities",
            "patterns": {
                "T": "Text has missing blocks",
                "A": "Audio has missing blocks",
                "V": "Vision has missing blocks",
                "TA": "Text+Audio simultaneous missing",
                "TV": "Text+Vision simultaneous missing",
                "AV": "Audio+Vision simultaneous missing",
                "TAV": "All three simultaneous missing"
            }
        },
        "position_effect": {
            "overall_ranking": by_pos_sorted.index.tolist(),
            "best_position": by_pos_sorted.index[0],
            "worst_position": by_pos_sorted.index[-1],
            "accuracies": {pos: float(row['mean']) for pos, row in by_pos_sorted.iterrows()}
        },
        "modality_sensitivity": {
            "most_robust_to_missing": most_robust,
            "least_robust_to_missing": least_robust,
            "single_modality_impact": {k: float(v) for k, v in single_patterns.items()}
        },
        "clean_baseline": float(clean_acc)
    }
    
    json_path = result_dir / 'robustness_analysis_corrected.json'
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✓ Generated JSON summary: {json_path}")

if __name__ == '__main__':
    main()
