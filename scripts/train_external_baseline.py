"""Use the common loader/mask/selection loop with explicitly adapted native losses."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import train_publication as training
from msa.external_baselines import tfr_configuration
from msa.external_emt import emt_configuration
from msa.external_emoe import emoe_configuration
from msa.external_mult import mult_configuration

EXTERNAL_MODELS={'TFR':('official_tfr',None),'EMT':('official_emt',None),'EMOE':('official_emoe',None),'MULT':('official_mult',None)}
training.MODELS={**training.MODELS,**EXTERNAL_MODELS}
common_configuration=training.configuration
common_objective=training.paired_objective


def configuration(args,train):
    if args.model not in EXTERNAL_MODELS: return common_configuration(args,train)
    if args.model=='EMT': return emt_configuration(common_configuration(args,train))
    if args.model=='EMOE': return emoe_configuration(common_configuration(args,train))
    if args.model=='MULT': return mult_configuration(common_configuration(args,train))
    cfg=tfr_configuration(common_configuration(args,train))
    cfg['lr']=cfg['external_native_args']['learning_rate_other']
    cfg['text_lr']=cfg['external_native_args']['learning_rate_bert']
    cfg['external_optimizer_note']='Author-recommended text/other learning rates as first validation-only candidate; shared AdamW decay, update budget and scheduler. Native LR vs common LR tuning must be recorded, not compared as identical LR.'
    return cfg


def paired_objective(model,clean,corrupt,cfg):
    if cfg['model_family'].startswith('official_'): return model.paired_loss(clean,corrupt,cfg)
    return common_objective(model,clean,corrupt,cfg)


training.configuration=configuration
training.paired_objective=paired_objective


if __name__=='__main__': training.main()
