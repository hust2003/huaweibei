"""Model registry; old checkpoints default to the original research architecture."""


def build_model(cfg,*,checkpoint_state=None):
    family=cfg.get('model_family','proposed')
    if family=='proposed':
        from .model import HighAccuracyMSA
        return HighAccuracyMSA(cfg,checkpoint_state=checkpoint_state)
    if family in ('late_fusion','text_only'):
        from .baselines import MaskedLateFusion
        return MaskedLateFusion(cfg,checkpoint_state=checkpoint_state)
    if family=='official_tfr':
        from .external_baselines import OfficialTFRAdapter
        return OfficialTFRAdapter(cfg,checkpoint_state=checkpoint_state)
    if family=='official_emt':
        from .external_emt import OfficialEMTAdapter
        return OfficialEMTAdapter(cfg,checkpoint_state=checkpoint_state)
    if family=='official_emoe':
        from .external_emoe import OfficialEMOEAdapter
        return OfficialEMOEAdapter(cfg,checkpoint_state=checkpoint_state)
    if family=='official_mult':
        from .external_mult import OfficialMulTAdapter
        return OfficialMulTAdapter(cfg,checkpoint_state=checkpoint_state)
    raise ValueError(f'Unknown model family: {family}')
