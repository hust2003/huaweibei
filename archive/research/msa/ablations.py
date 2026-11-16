"""Minimal paired ablations; common shapes/initialization and training protocol stay fixed."""
VARIANTS={
    'A0':('heteroscedastic_nll',True,'Full pointwise heteroscedastic imputation and uncertainty routing'),
    'A2':('unit_variance_mse',False,'0.5 MSE mean-only objective; constant logvar=0; router variance slots zero'),
    'A3':('heteroscedastic_nll',False,'Heteroscedastic NLL retained; router variance slots zero'),
}


def configure_ablation(config,variant):
    if variant not in VARIANTS: raise ValueError(f'Unsupported ablation: {variant}')
    objective,routing,description=VARIANTS[variant]
    cfg=dict(config)
    cfg.update(ablation=variant,imputation_objective=objective,route_uncertainty=routing,
               ablation_description=description,
               imputation_shape_control='Keep common 2d outputs and hidden width; unused A2 variance slots do not affect predictions/loss')
    return cfg
