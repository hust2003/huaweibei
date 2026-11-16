from __future__ import annotations
import argparse, sys, math, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import AlignedDataset, collate_batch
from src.model import HighAccuracyMSA
from src.losses import supervised_loss, consistency_imputation_loss
from src.metrics import compute_metrics, joint_score
from src.utils import seed_everything, move_to_device, save_json, load_json, get_device, human_params
from src.missing import apply_block_missing
from src.visualization import plot_history, plot_validation_predictions


def class_weights_from_dataset(ds):
    ys = np.array([int(np.asarray(ds.d['classification_labels'][i]).reshape(-1)[0]) for i in range(len(ds))])
    cnt = np.bincount(ys, minlength=3).astype(float)
    w = cnt.sum() / (3 * np.maximum(cnt, 1))
    return torch.tensor(w, dtype=torch.float32), cnt


@torch.no_grad()
def predict(model, loader, device, desc='Validating'):
    model.eval()
    rows = []
    routers = []
    
    pbar = tqdm(loader, desc=f'  {desc}', leave=False, unit='batch')
    for b in pbar:
        ids = b['id']
        y = b.get('classification')
        r = b.get('regression')
        b = move_to_device(b, device)
        o = model(b)
        p = o['probs'].detach().cpu().numpy()
        rr = o['regression'].detach().cpu().numpy()
        rt = o['router'].detach().cpu().numpy()
        
        for i, sid in enumerate(ids):
            row = {
                'id': sid,
                'pred_class': int(p[i].argmax()),
                'pred_regression': float(rr[i]),
                'p_negative': float(p[i, 0]),
                'p_neutral': float(p[i, 1]),
                'p_positive': float(p[i, 2])
            }
            if y is not None:
                row['true_class'] = int(y[i])
            if r is not None:
                row['true_regression'] = float(r[i])
            rows.append(row)
            routers.append(rt[i])
    
    pbar.close()
    df = pd.DataFrame(rows)
    router = np.asarray(routers)
    metrics = {}
    if 'true_class' in df and 'true_regression' in df:
        metrics = compute_metrics(df.true_class, df.pred_class, df.true_regression, df.pred_regression)
    return df, metrics, router


def _param_groups(model, cfg):
    text_ids = set()
    if model.bert is not None:
        text_ids = {id(p) for p in model.bert.parameters()}
    main = [p for p in model.parameters() if p.requires_grad and id(p) not in text_ids]
    groups = [{'params': main, 'lr': cfg['lr']}]
    if model.bert is not None:
        tp = [p for p in model.bert.parameters() if p.requires_grad]
        if tp:
            groups.append({'params': tp, 'lr': cfg.get('text_lr', cfg['lr'] * 0.15)})
    return groups


def train_one_seed(data_path, cfg, outdir, seed, device):
    seed_everything(seed)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    cfg = dict(cfg)
    cfg['seed'] = seed
    save_json(cfg, outdir / 'config.json')
    
    print(f"\n{'='*70}")
    print(f"Q3 Clean Teacher Training - Seed {seed}")
    print(f"Mode: {cfg.get('train_mode', 'clean_teacher')}")
    print(f"{'='*70}")
    
    tr = AlignedDataset(data_path, 'train')
    va = AlignedDataset(data_path, 'valid')
    print(f"Train samples: {len(tr)}, Valid samples: {len(va)}")
    
    cw, counts = class_weights_from_dataset(tr)
    cw = cw.to(device)
    print(f"Class distribution: Neg={int(counts[0])}, Neu={int(counts[1])}, Pos={int(counts[2])}")
    
    train_loader = DataLoader(
        tr, batch_size=cfg['batch_size'], shuffle=True,
        num_workers=cfg.get('num_workers', 2), pin_memory=True, collate_fn=collate_batch
    )
    valid_loader = DataLoader(
        va, batch_size=cfg.get('eval_batch_size', cfg['batch_size']), shuffle=False,
        num_workers=cfg.get('num_workers', 2), pin_memory=True, collate_fn=collate_batch
    )
    
    model = HighAccuracyMSA(cfg).to(device)
    save_json({'class_counts': counts.tolist(), **human_params(model)}, outdir / 'model_info.json')
    
    opt = torch.optim.AdamW(_param_groups(model, cfg), weight_decay=cfg.get('weight_decay', 1e-4))
    accum = int(cfg.get('grad_accum', 1))
    steps = math.ceil(len(train_loader) * cfg['epochs'] / accum)
    warm = int(steps * cfg.get('warmup_ratio', 0.08))
    
    print(f"Batches per epoch: {len(train_loader)}, Gradient accumulation: {accum}")
    print(f"Total optimization steps: {steps}, Warmup steps: {warm}")
    print(f"Clean sample probability: {cfg.get('clean_sample_prob', 0.93):.1%}")
    print(f"Light mask probability: {cfg.get('light_mask_prob', 0.07):.1%}")
    print(f"{'='*70}\n")
    
    def lr_lambda(step):
        if step < warm:
            return float(step + 1) / max(1, warm)
        progress = float(step - warm) / max(1, steps - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda' and cfg.get('amp', True)))
    
    best = {
        'classification': (-1e9, None),
        'regression': (-1e9, None),
        'joint': (-1e9, None)
    }
    history = []
    bad = 0
    
    epoch_pbar = tqdm(range(1, cfg['epochs'] + 1), desc=f'Training Q3 Clean Teacher (seed={seed})', unit='epoch', position=0)
    
    for epoch in epoch_pbar:
        model.train()
        losses = []
        opt.zero_grad(set_to_none=True)
        
        # Q3: mostly clean, light masking only
        clean_prob = cfg.get('clean_sample_prob', 0.93)
        light_mask_max = cfg.get('light_mask_max_rate', 0.10)
        
        train_pbar = tqdm(
            enumerate(train_loader, 1),
            total=len(train_loader),
            desc=f'  Epoch {epoch}/{cfg["epochs"]}',
            leave=False,
            unit='batch',
            position=1
        )
        
        for step, clean in train_pbar:
            clean = move_to_device(clean, device)
            
            # Q3 training: mostly clean input with light masking
            if np.random.rand() < clean_prob:
                # Fully clean input
                with torch.cuda.amp.autocast(enabled=(device.type == 'cuda' and cfg.get('amp', True))):
                    o = model(clean)
                    loss, _ = supervised_loss(o, clean, cfg, cw)
                    loss = loss / accum
            else:
                # Light masking for explanation stability
                light_mask = apply_block_missing(
                    clean,
                    prob=1.0,
                    min_rate=0.01,
                    max_rate=light_mask_max,
                    synchronous_prob=0.5,
                    pattern_weights={'TAV': 0.4, 'TA': 0.2, 'TV': 0.2, 'AV': 0.2},
                    multiblock_prob=0.3,
                    min_blocks=1,
                    max_blocks=2,
                    extra_independent_prob=0.0
                )
                
                with torch.cuda.amp.autocast(enabled=(device.type == 'cuda' and cfg.get('amp', True))):
                    oc = model(clean)
                    om = model(light_mask)
                    lc, _ = supervised_loss(oc, clean, cfg, cw)
                    lm, _ = supervised_loss(om, clean, cfg, cw)
                    # Very light consistency loss
                    lcons, _ = consistency_imputation_loss(oc, om, light_mask, cfg)
                    loss = (lc + lm + 0.1 * lcons) / accum
            
            scaler.scale(loss).backward()
            losses.append(float(loss.detach().cpu()) * accum)
            
            if len(losses) > 0:
                train_pbar.set_postfix({
                    'loss': f'{np.mean(losses[-10:]):.4f}',
                    'lr': f'{opt.param_groups[0]["lr"]:.2e}'
                })
            
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 2.0))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        
        train_pbar.close()
        
        # Validation
        vdf, m, router = predict(model, valid_loader, device)
        cls_score = m['macro_f1'] + m['accuracy']
        reg_score = m['pearson'] - m['mae'] / 3
        js = joint_score(m)
        
        epoch_pbar.set_postfix({
            'loss': f'{np.mean(losses):.4f}',
            'acc': f'{m["accuracy"]:.3f}',
            'f1': f'{m["macro_f1"]:.3f}',
            'mae': f'{m["mae"]:.3f}',
            'best': best['joint'][1] if best['joint'][1] else 0
        })
        
        rec = {
            'epoch': epoch,
            'train_loss': float(np.mean(losses)),
            **m,
            'classification_score': cls_score,
            'regression_score': reg_score,
            'joint_score': js
        }
        history.append(rec)
        
        print(f"\n  Epoch {epoch:2d} | Loss: {np.mean(losses):.4f} | Acc: {m['accuracy']:.4f} | F1: {m['macro_f1']:.4f} | MAE: {m['mae']:.4f} | Pearson: {m['pearson']:.4f}")
        
        save_json({'history': history}, outdir / 'history.json')
        
        improved = False
        improved_models = []
        for name, score in [('classification', cls_score), ('regression', reg_score), ('joint', js)]:
            if score > best[name][0]:
                best[name] = (score, epoch)
                improved = True
                improved_models.append(name)
                torch.save({
                    'state_dict': model.state_dict(),
                    'config': cfg,
                    'metrics': m,
                    'epoch': epoch
                }, outdir / f'best_{name}.pt')
                vdf.to_csv(outdir / f'valid_predictions_{name}.csv', index=False)
                np.save(outdir / f'valid_router_{name}.npy', router)
        
        if improved_models:
            print(f"  ✅ New best: {', '.join(improved_models)}")
        
        if improved:
            bad = 0
        else:
            bad += 1
        
        if bad >= cfg.get('patience', 8):
            print(f"\n  ⚠️  Early stopping at epoch {epoch} (patience={cfg.get('patience', 8)})")
            break
    
    epoch_pbar.close()
    save_json({'best': {k: {'score': v[0], 'epoch': v[1]} for k, v in best.items()}}, outdir / 'best_summary.json')
    
    print(f"\n{'='*70}")
    print(f"Q3 Clean Teacher Seed {seed} Training Complete")
    print(f"  Best classification: epoch {best['classification'][1]}, score {best['classification'][0]:.4f}")
    print(f"  Best regression: epoch {best['regression'][1]}, score {best['regression'][0]:.4f}")
    print(f"  Best joint: epoch {best['joint'][1]}, score {best['joint'][0]:.4f}")
    print(f"{'='*70}\n")
    
    return best


def main():
    ap = argparse.ArgumentParser(description='Train Q3 Clean Teacher for complete modality prediction')
    ap.add_argument('--data', required=True, help='Path to aligned_50.pkl')
    ap.add_argument('--config', default=str(ROOT / 'configs/q3_clean_teacher.json'))
    ap.add_argument('--result-dir', default=str(ROOT / 'result/result3'))
    ap.add_argument('--device', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=None, help='Override config seeds')
    args = ap.parse_args()
    
    cfg = load_json(args.config)
    device = get_device(args.device)
    out = Path(args.result_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    seeds = args.seeds if args.seeds else cfg.get('seeds', [1111])
    
    print("\n" + "="*70)
    print("Q3 CLEAN TEACHER TRAINING")
    print("="*70)
    print(f"Config: {args.config}")
    print(f"Data: {args.data}")
    print(f"Output: {args.result_dir}")
    print(f"Seeds: {seeds}")
    print(f"Device: {device}")
    print("="*70 + "\n")
    
    results = {}
    for seed in seeds:
        seed_dir = out / 'checkpoints' / f'seed_{seed}'
        best = train_one_seed(args.data, cfg, seed_dir, seed, device)
        results[f'seed_{seed}'] = best
        
        # Generate plots
        plot_history(seed_dir / 'history.json', out / 'figures' / f'seed_{seed}')
        plot_validation_predictions(
            seed_dir / 'valid_predictions_joint.csv',
            out / 'figures' / f'seed_{seed}',
            prefix='joint'
        )
    
    save_json(results, out / 'all_seeds_summary.json')
    
    print("\n" + "="*70)
    print("Q3 CLEAN TEACHER TRAINING COMPLETED")
    print("All checkpoints saved to:", out / 'checkpoints')
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
