"""Lossless byte-XOR BERT reference codec; no floating-point quantization."""
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'data/external/tools/python'))
import zstandard as zstd

_BASES={}
_DTYPES={str(x):x for x in [torch.float32,torch.float16,torch.bfloat16,torch.int64,torch.int32,torch.bool]}


def reference(path):
    path=Path(path).resolve(); stat=path.stat(); cache_key=(str(path),stat.st_size,stat.st_mtime_ns)
    if cache_key not in _BASES:
        digest=hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(8*2**20),b''): digest.update(block)
        raw=torch.load(path,map_location='cpu',weights_only=True)
        prefix='bert.' if any(k.startswith('bert.embeddings.') for k in raw) else ''
        if not prefix and not any(k.startswith('embeddings.') for k in raw): raise RuntimeError('Unsupported original BERT key layout')
        canonical={}
        for key,value in raw.items():
            if prefix and not key.startswith(prefix): continue
            name=key[len(prefix):]
            if name.endswith('.gamma'): name=name[:-6]+'.weight'
            if name.endswith('.beta'): name=name[:-5]+'.bias'
            if name in canonical: raise RuntimeError('Duplicate canonical pretrained key')
            canonical[name]=value
        _BASES[cache_key]=({'path':str(path),'bytes':stat.st_size,'sha256':digest.hexdigest()},canonical)
    return _BASES[cache_key]


def bytes_view(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()


def encode_payload(payload,base_path):
    if payload.get('checkpoint_format','full_v1') not in ('full_v1',None):
        raise ValueError('Prototype expects a full-state source checkpoint')
    state=payload['state_dict']; marker='embeddings.word_embeddings.weight'
    candidates=[key[:-len(marker)] for key in state if key.endswith(marker)]
    if len(candidates)!=1: raise RuntimeError('Could not identify a unique BERT prefix')
    prefix=candidates[0]; info,base=reference(base_path)
    compressor=zstd.ZstdCompressor(level=3,write_checksum=True); encoded={}; remaining={}; raw_count=0
    for name,tensor in state.items():
        if not name.startswith(prefix): remaining[name]=tensor; continue
        key=name[len(prefix):]
        if key not in base or base[key].shape!=tensor.shape or base[key].dtype!=tensor.dtype:
            raise RuntimeError(f'Pretrained/reference tensor mismatch: {name}')
        current=bytes_view(tensor); delta=np.bitwise_xor(current,bytes_view(base[key]))
        raw_count+=current.nbytes
        encoded[name]={'base_key':key,'dtype':str(tensor.dtype),'shape':list(tensor.shape),
            'raw_bytes':current.nbytes,'zstd_xor_bytes':compressor.compress(delta.tobytes())}
    out={**payload,'state_dict':remaining,'checkpoint_format':'bert_xor_reference_v1',
        'bert_reference':info,'bert_prefix':prefix,'bert_xor_state':encoded,'byteorder':sys.byteorder,
        'codec':{'name':'bytewise XOR to original BERT + zstandard','version':zstd.__version__,
                 'lossless':True,'floating_point_rounding':False,'raw_bert_bytes':raw_count}}
    return out


def decode_payload(payload):
    if payload['checkpoint_format']!='bert_xor_reference_v1': raise ValueError('Wrong codec')
    if payload['byteorder']!=sys.byteorder: raise RuntimeError('Byte order differs from encoding host')
    info,base=reference(payload['bert_reference']['path'])
    if info!=payload['bert_reference']: raise RuntimeError('Original BERT reference fingerprint changed')
    decoder=zstd.ZstdDecompressor(); state=dict(payload['state_dict'])
    for name,item in payload['bert_xor_state'].items():
        if name in state or not name.startswith(payload['bert_prefix']): raise RuntimeError('Duplicate/unexpected delta state key')
        key=item['base_key']; dtype=_DTYPES[item['dtype']]
        if key not in base or list(base[key].shape)!=item['shape'] or base[key].dtype!=dtype:
            raise RuntimeError('Base tensor metadata differs')
        original=bytes_view(base[key])
        if original.nbytes!=item['raw_bytes']: raise RuntimeError('Raw byte count mismatch')
        delta=decoder.decompress(item['zstd_xor_bytes'],max_output_size=item['raw_bytes'])
        if len(delta)!=item['raw_bytes']: raise RuntimeError('Decoded byte length mismatch')
        result=np.bitwise_xor(original,np.frombuffer(delta,dtype=np.uint8))
        state[name]=torch.from_numpy(result).view(dtype).reshape(item['shape'])
    out={k:v for k,v in payload.items() if k not in ('bert_xor_state','bert_reference','bert_prefix','byteorder','codec')}
    out.update(checkpoint_format='full_v1',state_dict=state)
    return out


def encode_file(source,destination,base_path):
    started=time.monotonic(); payload=torch.load(source,map_location='cpu',weights_only=True)
    encoded=encode_payload(payload,base_path); destination=Path(destination)
    temporary=destination.with_suffix(destination.suffix+'.tmp'); torch.save(encoded,temporary); temporary.replace(destination)
    return {'source_bytes':Path(source).stat().st_size,'encoded_bytes':destination.stat().st_size,
        'encoded_fraction':destination.stat().st_size/Path(source).stat().st_size,
        'encoding_seconds':time.monotonic()-started,'reference':encoded['bert_reference'],
        'codec':encoded['codec'],'source_retained':True}
