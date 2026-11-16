from __future__ import annotations
import torch
import torch.nn.functional as F

def pearson_loss(y,p):
    y=y-y.mean(); p=p-p.mean(); den=(torch.sqrt((y*y).sum()+1e-8)*torch.sqrt((p*p).sum()+1e-8))
    return 1-(y*p).sum()/den

def focal_ce(logits,target,weights=None,gamma=1.5):
    ce=F.cross_entropy(logits,target,weight=weights,reduction='none')
    pt=torch.exp(-ce); return (((1-pt)**gamma)*ce).mean()

def supervised_loss(out,batch,cfg,class_weights=None):
    y=batch['classification']; r=batch['regression']
    lcls=focal_ce(out['logits'],y,class_weights,cfg.get('focal_gamma',1.5))
    neutral=(y==1).float(); lneu=F.binary_cross_entropy_with_logits(out['neutral_logit'],neutral)
    nonneutral=(y!=1); lpol=torch.tensor(0.,device=y.device)
    if nonneutral.any():
        pol=(y[nonneutral]==2).float(); lpol=F.binary_cross_entropy_with_logits(out['polarity_logit'][nonneutral],pol)
    lreg=F.smooth_l1_loss(out['regression'],r,beta=cfg.get('huber_beta',0.5))
    lcorr=pearson_loss(r,out['regression']) if len(r)>2 else torch.tensor(0.,device=y.device)
    laux=0.
    for m in ('text','audio','vision'):
        laux= laux + 0.5*F.cross_entropy(out['unimodal_logits'][m],y) + 0.5*F.smooth_l1_loss(out['unimodal_reg'][m],r)
    total=(cfg.get('w_cls',1.0)*lcls + cfg.get('w_hier',0.25)*(lneu+lpol) + cfg.get('w_reg',1.0)*lreg +
           cfg.get('w_corr',0.35)*lcorr + cfg.get('w_unimodal',0.10)*laux)
    return total, {'cls':lcls.detach(),'hier':(lneu+lpol).detach(),'reg':lreg.detach(),'corr':lcorr.detach()}

def consistency_imputation_loss(clean,corrupt,batch_corrupt,cfg):
    # prediction consistency
    p_clean=F.softmax(clean['logits'].detach(),-1); logp=F.log_softmax(corrupt['logits'],-1)
    lkl=F.kl_div(logp,p_clean,reduction='batchmean')
    lreg=F.mse_loss(corrupt['regression'],clean['regression'].detach())
    lemb=F.mse_loss(corrupt['embedding'],clean['embedding'].detach())
    # heteroscedastic latent reconstruction only on synthetic missing positions
    lrec=torch.tensor(0.,device=corrupt['embedding'].device); count=0
    for m in ('text','audio','vision'):
        key=f'synthetic_missing_{m}'
        if key not in batch_corrupt: continue
        # Defensive intersection: naturally missing positions never supply reconstruction targets.
        mask=(batch_corrupt[key] & batch_corrupt['content_mask'] &
              batch_corrupt[f'original_obs_{m}'])
        if mask.any():
            target=clean['modal_latents'][m].detach(); pred=corrupt['imputed'][m]; logvar=corrupt['impute_logvar'][m]
            diff=(pred-target)**2
            nll=(0.5*diff if cfg.get('imputation_objective')=='unit_variance_mse'
                 else 0.5*(torch.exp(-logvar)*diff+logvar))
            lrec=lrec+nll[mask].mean(); count+=1
    if count: lrec=lrec/count
    total=cfg.get('w_consistency',0.25)*(lkl+lreg+0.25*lemb)+cfg.get('w_impute',0.30)*lrec
    return total, {'cons_kl':lkl.detach(),'cons_reg':lreg.detach(),'cons_emb':lemb.detach(),'impute':lrec.detach()}


def teacher_student_distillation_loss(student_out, teacher_out, cfg):
    """Knowledge distillation from Base-Clean teacher to Robust student.
    
    Teacher processes complete modality input, student processes corrupted input.
    Three types of distillation:
    1. Representation distillation: align learned embeddings
    2. Logit distillation: soft label transfer with temperature
    3. Regression distillation: align continuous predictions
    """
    # Representation distillation
    l_repr = F.mse_loss(student_out['embedding'], teacher_out['embedding'].detach())
    
    # Logit distillation with temperature scaling
    temperature = cfg.get('distill_temperature', 2.0)
    teacher_logits = teacher_out['logits'].detach() / temperature
    student_logits = student_out['logits'] / temperature
    p_teacher = F.softmax(teacher_logits, dim=-1)
    log_p_student = F.log_softmax(student_logits, dim=-1)
    l_logit = F.kl_div(log_p_student, p_teacher, reduction='batchmean') * (temperature ** 2)
    
    # Regression distillation
    l_reg = F.smooth_l1_loss(student_out['regression'], teacher_out['regression'].detach())
    
    # Weighted combination
    w_repr = cfg.get('w_repr_distill', 0.5)
    w_logit = cfg.get('w_logit_distill', 0.3)
    w_reg = cfg.get('w_reg_distill', 0.2)
    
    total = w_repr * l_repr + w_logit * l_logit + w_reg * l_reg
    
    return total, {
        'distill_repr': l_repr.detach(),
        'distill_logit': l_logit.detach(),
        'distill_reg': l_reg.detach()
    }
