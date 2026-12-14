#!/usr/bin/env python3
"""Independently inspect qualified decimal checkpoint/export files and exact state.

Extreme-scale values stay symbolic coefficient/scale pairs. Only the bounded
scientific observations enter Fraction arithmetic; no production codec is used.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import json
import math
import re

ROOT=Path(__file__).resolve().parents[1]
LIMIT=64*1024*1024
def sha(data):return hashlib.sha256(data).hexdigest()
def compact(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def pretty(value):return json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False).encode()
def contents(path):
    path=Path(path).resolve();assert path.is_relative_to(ROOT),path
    assert path.stat().st_size<=LIMIT,path
    return path.read_bytes()
def pair(value):
    assert isinstance(value,list) and len(value)==2,value
    coefficient,scale=value
    assert isinstance(coefficient,str) and re.fullmatch(r'0|-?[1-9][0-9]*',coefficient),value
    assert len(coefficient)<=146 and -(1<<479)<=int(coefficient)<(1<<479),value
    assert type(scale) is int and -(1<<31)<=scale<(1<<31),value
    return value
def fraction(value):
    coefficient,scale=pair(value);assert abs(scale)<=1000,'extreme storage must stay symbolic'
    return F(int(coefficient))*F(10)**(-scale)
def near(actual,expected,tolerance=F(1,10**139)):
    actual=fraction(actual);expected=fraction(expected)
    if expected==0:assert actual==0
    else:assert actual!=0 and abs(actual-expected)<=tolerance*abs(expected),(actual,expected)
def record(value,shape):
    assert set(value)=={'dtype','encoding','shape','values'}
    assert value['dtype']=='DECIMAL512' and value['encoding']=='coefficient-string/scale'
    assert value['shape']==shape and all(type(n) is int and 0<=n<(1<<64) for n in shape)
    assert len(value['values'])==math.prod(shape)
    for item in value['values']:pair(item)
    return value['values']
def envelope(path,schema,keys):
    data=contents(path);value=json.loads(data)
    assert set(value)=={'schema','payload','payload_sha256'} and value['schema']==schema
    assert pretty(value)==data,'noncanonical file'
    payload=value['payload'];assert set(payload)==set(keys)
    assert sha(compact(payload))==value['payload_sha256'],'payload digest'
    return payload,sha(data)
def source_path(name):
    if name=='workspace/Cargo.toml':return ROOT/'Cargo.toml'
    if name=='package/Cargo.toml':return ROOT/'clumsy-tensor/Cargo.toml'
    if name=='Cargo.lock':return ROOT/name
    return ROOT/'clumsy-tensor'/name
def producer(value,executable_sha):
    assert value['executable_sha256']==executable_sha
    sources=value['application_source_files'];assert sha(compact(sources))==value['application_source_sha256']
    assert all(sha(contents(source_path(name)))==digest for name,digest in sources.items()),'embedded source differs'
def sample(state):
    mask=(1<<64)-1;state=(state+0x9e3779b97f4a7c15)&mask;z=state
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return state,1+((z^(z>>31))%2)
def export(path,backend,identity,names,shapes):
    payload,digest=envelope(path,'clumsy-decimal-tensor-export-v1',['backend','dtype','producer','metadata','tensors'])
    assert payload['backend']==backend and payload['dtype']=='DECIMAL512' and payload['producer']==identity
    assert [row['name'] for row in payload['tensors']]==names
    for row,shape in zip(payload['tensors'],shapes):
        assert set(row)=={'name','tensor'};record(row['tensor'],shape)
    return payload,digest
def verify(report_path,fixture,executable_sha):
    report=json.loads(contents(report_path));assert report['status']=='verified' and report['dtype']=='DECIMAL512'
    backend=report['backend'];identity=report['producer'];producer(identity,executable_sha)
    assert len(report['cases'])==2 and len(report['records'])==98
    corpus=fixture['codec_pairs'];shapes=[[2,3],[],[],[len(corpus)],[0,3]];comparison=[];observations={}
    for actual in report['records']:
        key=(actual['case'],actual['name']);assert key not in observations;observations[key]=actual['actual']
        source=next(row for row in fixture['cases'] if row['label']==actual['case'])
        name,index=actual['name'].rsplit('_',1);expected=source['expected'][name][int(index)]
        assert actual['expected']==expected;near(actual['actual'],expected)
    for run,reference in zip(report['cases'],fixture['cases']):
        assert run['case']==reference['label'];payloads={};digests={}
        for mode in ['full','first','resumed','replay']:
            payload,digest=envelope(run['checkpoints'][mode],'clumsy-experiment-decimal-checkpoint-v1',
                ['backend','dtype','producer','protocol','completed_updates','parameters','training_rng'])
            payloads[mode]=payload;digests[mode]=digest
            assert payload['dtype']=='DECIMAL512' and payload['backend']==backend and payload['producer']==identity
            assert payload['protocol']==run[mode]['state']['fixed_experiment']
            assert payload['protocol']['fixture_sha256']==sha(contents(ROOT/'clumsy-tensor/tests/fixtures/decimal_checkpoint_512.json'))
            assert payload['protocol']['rate']==['125',3] and payload['protocol']['initial']==reference['initial']
            steps=1 if mode=='first' else 2;assert payload['completed_updates']==steps
            assert len(payload['parameters'])==5;values=[]
            for index,(block,shape) in enumerate(zip(payload['parameters'],shapes)):
                assert block['index']==index and len(block)==5
                tensor={key:value for key,value in block.items() if key!='index'};stored=record(tensor,shape)
                if index<3:values.extend(stored)
                elif index==3:assert stored==corpus
                else:assert stored==[]
            assert values==reference['trace'][steps-1]['state']
            assert payload['training_rng']=={'algorithm':'splitmix64-v1','state':reference['trace'][steps-1]['rng']}
            assert digest==run[mode]['state']['saved_checkpoint_sha256']
            assert sha(compact(payload))==run[mode]['state']['state_payload_sha256']
        assert digests['full']==digests['resumed']==digests['replay'] and run['identical_final_bytes']
        assert run['resumed']['state']['parent_checkpoint_sha256']==digests['first']
        assert run['replay']['state']['parent_checkpoint_sha256']==digests['resumed']
        assert run['first']['trace']==run['full']['trace'][:1] and run['resumed']['trace']==run['full']['trace'][1:]
        assert run['replay']['trace']==[] and run['replay']['state']['executed_updates']==0
        for mode,expected_start,expected_end in [('full',0,2),('first',0,1),('resumed',1,2),('replay',2,2)]:
            state=run[mode]['state'];assert state['start_updates']==expected_start and state['completed_updates']==expected_end
            assert state['executed_updates']==expected_end-expected_start
        for mode,source in [('resumed','first'),('replay','full')]:
            initial=[{k:v for k,v in block.items() if k!='index'} for block in payloads[source]['parameters']]
            assert run[mode]['initial']==initial
        raw=[fraction(v) for v in reference['initial']];state=0
        for actual,expected in zip(run['full']['trace'],reference['trace']):
            state,weight=sample(state);assert actual['weight']==weight and actual['rng']==state
            loss=weight*sum(x*x for x in raw)/2;gradient=[weight*x for x in raw]
            assert [fraction(v) for v in actual['gradient']]==gradient
            raw=[x-g/8 for x,g in zip(raw,gradient)];assert [fraction(v) for v in actual['state']]==raw
            assert actual['state']==expected['state'] and actual['gradient']==expected['gradient'];near(actual['loss'],expected['loss'])
            assert abs(fraction(actual['loss'])-loss)<=F(1,10**139)*abs(loss)
        assert raw==[F(21,32)*fraction(v) for v in reference['initial']]
        names=['normalized','value','dxx','dyy','residual','loss','gradient_coordinates','gradient_amplitude','gradient_viscosity']
        tensor_shapes=[[2,3] if name in names[:5]+['gradient_coordinates'] else [] for name in names]
        exported,digest=export(run['export']['path'],backend,identity,names,tensor_shapes)
        assert digest==run['export']['sha256'] and exported['metadata']['case']==reference['label']
        for row in exported['tensors']:
            name=row['name'];assert len(row['tensor']['values'])==len(reference['expected'][name])
            for i,(actual,expected) in enumerate(zip(row['tensor']['values'],reference['expected'][name])):
                near(actual,expected);assert actual==observations[(reference['label'],f'{name}_{i}')]
        for name in ['later_viscosity_amplitude_0','later_viscosity_viscosity_0','jet_third_0']:
            assert fraction(observations[(reference['label'],name)])!=0
        comparison.append({'parameters':payloads['full']['parameters'],'export':exported['tensors']})
    for name in ['loss_0','gradient_amplitude_0','jet_probe_0']:
        base,tail=fixture['cases'];field,index=name.rsplit('_',1)
        expected=fraction(tail['expected'][field][int(index)])-fraction(base['expected'][field][int(index)])
        actual=fraction(observations[(tail['label'],name)])-fraction(observations[(base['label'],name)])
        assert expected!=0 and actual!=0 and abs(actual-expected)<=F(1,10**40)*abs(expected),'tail cancellation'
    names=['matrix','offset_transposed','scalar','broadcast','empty']
    exported,digest=export(report['codec']['path'],backend,identity,names,[[3,6],[3,6],[],[2,3],[0,3]])
    assert digest==report['codec']['sha256']
    expected=[corpus,[corpus[row*3+column] for column in range(3) for row in range(6)],[corpus[17]],[corpus[17]]*6,[]]
    assert [row['tensor']['values'] for row in exported['tensors']]==expected
    f64,digest=envelope(report['f64_format']['path'],'clumsy-experiment-checkpoint-v1',
        ['backend','dtype','producer','protocol','completed_updates','parameters','training_rng'])
    assert digest==report['f64_format']['sha256'] and f64['dtype']=='F64'
    assert f64['parameters']==[{'index':0,'shape':[2,2],'bits':[0,1<<63,1,0x3ff0000000000001]}]
    errors=report['codec']['rejected']+report['admission']['rejected']
    assert all(row['error'] and 'kernel' not in row['error'].lower() for row in errors),'unrelated native error masked rejection'
    return {'backend':backend,'report':str(Path(report_path).resolve()),'report_sha256':sha(contents(report_path)),
        'observations':len(observations),'literal_pairs':len(corpus),'rejections':len(errors),'cases':2,'tail_checks':3},comparison
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('reports',type=Path,nargs='+');args=parser.parse_args()
    executable_sha=hashlib.file_digest(args.executable.open('rb'),'sha256').hexdigest()
    fixture=json.loads(contents(ROOT/'clumsy-tensor/tests/fixtures/decimal_checkpoint_512.json'));runs=[];comparisons=[]
    for path in args.reports:
        result,comparison=verify(path,fixture,executable_sha);runs.append(result);comparisons.append(comparison)
    assert all(comparison==comparisons[0] for comparison in comparisons),'backend logical records differ'
    result={'status':'verified','executable_sha256':executable_sha,'runs':runs,'cross_backend_parameters_and_exports':'exact',
        'numerical_relative_tolerance':'1e-139','tail_relative_tolerance':'1e-40','extreme_scale_arithmetic':False}
    with args.output.open('x') as output:output.write(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result))
