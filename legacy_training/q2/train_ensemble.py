from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.utils import load_json,get_device,save_json
from src.trainer import train_one_seed
from src.ensemble import optimize_weights,combine_prediction_frames,fit_class_calibration,apply_class_calibration,fit_reg_calibration,apply_reg_calibration
from src.visualization import plot_history,plot_validation_predictions,plot_router,plot_ensemble_weights

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--config',default=str(ROOT/'configs/high_accuracy.json')); ap.add_argument('--result-dir',default=str(ROOT/'result/result2')); ap.add_argument('--device',default=None); args=ap.parse_args()
    cfg=load_json(args.config); out=Path(args.result_dir); out.mkdir(parents=True,exist_ok=True); device=get_device(args.device)
    cls_files=[]; reg_files=[]; names=[]
    for seed in cfg.get('seeds',[1111,1112,1113]):
        rd=out/'models'/f'seed_{seed}'; train_one_seed(args.data,cfg,rd,int(seed),device)
        plot_history(rd/'history.json',out/'figures'/f'seed_{seed}')
        plot_validation_predictions(rd/'valid_predictions_joint.csv',out/'figures'/f'seed_{seed}',prefix='joint')
        plot_router(rd/'valid_router_joint.npy',out/'figures'/f'seed_{seed}')
        cls_files.append(rd/'valid_predictions_classification.csv'); reg_files.append(rd/'valid_predictions_regression.csv'); names.append(f'seed_{seed}')
    cls=optimize_weights(cls_files,'classification',cfg.get('ensemble_trials',4000)); reg=optimize_weights(reg_files,'regression',cfg.get('ensemble_trials',4000))
    # Fit ensemble weights first, then VALID-only calibration. This is permitted threshold/decision selection, not test fitting.
    import pandas as pd
    cf=[pd.read_csv(x) for x in cls_files]; rf=[pd.read_csv(x) for x in reg_files]
    cfinal=combine_prediction_frames(cf,cls['weights'],[1/len(cf)]*len(cf)); rfinal=combine_prediction_frames(rf,[1/len(rf)]*len(rf),reg['weights'])
    truth=cf[0][['id','true_class','true_regression']].copy(); cfit=truth.merge(cfinal,on='id',how='left'); rfit=truth.merge(rfinal[['id','pred_regression']],on='id',how='left')
    ccal=fit_class_calibration(cfit); rcal=fit_reg_calibration(rfit); cls['calibration']=ccal; reg['calibration']=rcal
    ens={'classification':cls,'regression':reg,'seeds':cfg.get('seeds'),'classification_checkpoints':[str(out/'models'/f'seed_{s}'/'best_classification.pt') for s in cfg['seeds']], 'regression_checkpoints':[str(out/'models'/f'seed_{s}'/'best_regression.pt') for s in cfg['seeds']]}
    save_json(ens,out/'ensemble.json'); plot_ensemble_weights(cls['weights'],names,out/'figures/ensemble_classification_weights.png','Classification ensemble weights'); plot_ensemble_weights(reg['weights'],names,out/'figures/ensemble_regression_weights.png','Regression ensemble weights')
    ccalibrated=apply_class_calibration(cfinal,ccal); rcalibrated=apply_reg_calibration(rfinal,rcal)
    val=truth.merge(ccalibrated,on='id',how='left'); rmap=dict(zip(rcalibrated.id.astype(str),rcalibrated.pred_regression)); val['pred_regression']=[rmap[str(x)] for x in val.id]
    val.to_csv(out/'validation_ensemble_predictions.csv',index=False)
    from src.metrics import compute_metrics
    vm=compute_metrics(val.true_class,val.pred_class,val.true_regression,val.pred_regression); save_json({'metrics':vm,'classification_calibration':ccal,'regression_calibration':rcal},out/'validation_ensemble_metrics.json')
    plot_validation_predictions(out/'validation_ensemble_predictions.csv',out/'figures',prefix='ensemble_validation')
    print('Validation ensemble metrics:',vm)
    print('Saved',out/'ensemble.json')
if __name__=='__main__': main()
