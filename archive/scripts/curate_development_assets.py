"""Copy verified development plots/tables with hashes; never label them final test."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    integrity=json.loads((args.source/'integrity.json').read_text())
    files={**{f'validation_robustness.{ext}':f'figures/development_foundation_robustness.{ext}' for ext in ['png','pdf','svg']},
        'scope_mean_std.csv':'tables/development_foundation_scope_mean_std.csv',
        'scope_by_seed.csv':'tables/development_foundation_scope_by_seed.csv',
        'paired_by_seed.csv':'tables/development_foundation_paired_by_seed.csv',
        'model_registry.csv':'tables/development_foundation_model_registry.csv',
        'integrity.json':'tables/development_foundation_integrity.json',
        'development_comparison.md':'tables/development_foundation_report.md'}
    # First verify all inputs before copying anything.
    for src in files:
        if not (args.source/src).is_file(): raise FileNotFoundError(args.source/src)
    manifest_path=ROOT/'paper/asset_manifest.json'; manifest=json.loads(manifest_path.read_text())
    added=[]
    for src,dst in files.items():
        origin=args.source/src; target=ROOT/'paper'/dst
        digest=hashlib.sha256(origin.read_bytes()).hexdigest()
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Refusing to overwrite a different curated asset: {target}')
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(origin,target)
        row={'path':dst,'source':str(origin.resolve()),'sha256':digest,
            'status':'validation_development_only_not_final_test','source_audit':str((args.source/'integrity.json').resolve())}
        manifest=[x for x in manifest if x['path']!=dst]; manifest.append(row); added.append(row)
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    caption=ROOT/'paper/figures/development_foundation_robustness.caption.md'
    caption.write_text('Development comparison on the official MOSI validation split (229 samples). '
        'Each curve point averages seven missing-modality patterns and three training seeds; '
        'the shaded region is one sample standard deviation across training seeds, not a confidence interval. '
        'All methods share the same evaluation masks and the same sample-keyed requested training masks. '
        'Rates indicate requested fractions of content positions; natural missing positions are never reconstruction targets. '
        'TEXT is the text-only predictor, LF is observed-pooling late fusion, and P0 is the pointwise-completion/expert reference. '
        'These are model-development results; test data, external-baseline tuning and cross-dataset validation remain pending.\n')
    row={'path':str(caption.relative_to(ROOT/'paper')),'source':'authored_from_verified_development_protocol',
        'sha256':hashlib.sha256(caption.read_bytes()).hexdigest(),'status':'validation_development_only_not_final_test'}
    manifest=[x for x in manifest if x['path']!=row['path']]+[row]
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (args.output/'curated_assets.json').write_text(json.dumps({'assets':added+[row],'source_integrity':integrity},indent=2))
    print(f'Curated {len(added)+1} development assets with explicit status and source hashes.',flush=True)


if __name__=='__main__': main()
