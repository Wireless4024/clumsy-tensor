#!/usr/bin/env python3
"""Directed independent P3 formula for shared exact-decimal neural fitting.

The width-one MLP has r=a*t+w.z+c, q=tanh(r), f=b+v*q. Its
third-order flow follows directly from r'=a+w.b+(w.v)*q. This reference
does not reproduce either tensor coefficient engine or unroll rounded SGD.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'clumsy-tensor/tests/fixtures/decimal_neural_observations_512.json'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
old=module('neural_interval',ROOT/'clumsy-tensor/tests/big_decimal_neural_ode_mpfr.py')
obs=module('observation_reference',ROOT/'tools/decimal-observations-reference.py')
I,D,parts,exact_parts=old.I,old.D,obs.parts,obs.exact_parts
value,values=obs.value,obs.values
reader=module('neural_checkpoint_reader',ROOT/'tools/verify-decimal-checkpoints.py')
def paired(a,b):
    assert len(a)==len(b),'reference vector arity'
    return zip(a,b)
def interval(x):
    c,s=exact_parts(x);return I((int(c),s))

class Cube:
    """Three independent square-zero directions, separate from the dual AD."""
    def __init__(self,x=0):self.c=[I.cast(x)]+[I(0) for _ in range(7)]
    @staticmethod
    def cast(x):return x if isinstance(x,Cube) else Cube(x)
    def __add__(self,x):
        x=Cube.cast(x);r=Cube();r.c=[a+b for a,b in zip(self.c,x.c)];return r
    __radd__=__add__
    def __neg__(self):
        r=Cube();r.c=[-x for x in self.c];return r
    def __sub__(self,x):return self+-Cube.cast(x)
    def __rsub__(self,x):return Cube.cast(x)+-self
    def __mul__(self,x):
        x=Cube.cast(x);r=Cube()
        for i,a in enumerate(self.c):
            for j,b in enumerate(x.c):
                if i&j==0:r.c[i|j]=r.c[i|j]+a*b
        return r
    __rmul__=__mul__
    def __truediv__(self,n):
        assert isinstance(n,int) and n!=0
        r=Cube();r.c=[x/n for x in self.c];return r
    def tanh(self):
        q=self.c[0].tanh();s=1-q*q;e=Cube();e.c[1:]=self.c[1:]
        return Cube(q)+e*s+e*e*(-q*s)+e*e*e*((-2*s*s+4*q*q*s)/6)

INITIAL=[F(1,2),F(1,4),F(-1,4),F(3,4)]
TIMES=[F(1,8),F(3,8)]
VALIDATION=[F(1,16),F(1,4)]
FORECAST=[F(1,2),F(3,4)]
RAW=[F(1,8),F(1,4),F(-3,8),F(2,5),F(-1,2),F(3,4),F(-1,5),F(3,10)]
RATE=F(2);SEED=F(7,20)

def analytic(known,times,bits):
    # The older inverse reference is coordinate-major; the MLP is row-major.
    ordered=known[::2]+known[1::2];rows=obs.analytic(ordered,times,bits);n=len(known)//2
    return [[component for i in range(n) for component in (row[i],row[n+i])] for row in rows]

def finite(raw,targets,times,initial=None,start=F(0)):
    lift=type(raw[0]);z=[lift(interval(x)) for x in INITIAL] if initial is None else list(initial)
    states=[z];time=start;a,wx,wy,c,vx,vy,bx,by=raw;c=c*c
    beta=wx*vx+wy*vy
    for end in times:
        h=lift(interval(end-time));t=lift(interval(time));next_state=[]
        for x,y in zip(z[::2],z[1::2]):
            q=(a*t+wx*x+wy*y+c).tanh();s=1-q*q;d=a+wx*bx+wy*by+beta*q
            second=s*d;third=second*(beta*s-2*q*d)
            next_state.extend([x+h*((bx+vx*q)+h*(vx*second/2+h*vx*third/6)),
                               y+h*((by+vy*q)+h*(vy*second/2+h*vy*third/6))])
        z=next_state;states.append(z);time=end
    loss=lift(I(0))
    for state,target in zip(states[1:],targets):
        for actual,wanted in zip(state,target):
            error=actual-lift(interval(wanted));loss=loss+error*error
    return states,loss/(2*len(z)*len(targets))

def derivatives(raw,targets,times):
    old.DIM=len(raw);seed=interval(SEED)
    p=[D(interval(x),[I(int(i==j)) for j in range(len(raw))],seed*seed*(i+1)) for i,x in enumerate(raw)]
    states,loss=finite(p,targets,times);mixed=[];third=I(0)
    for selected in (4,5):
        cube=[Cube(interval(x)) for x in raw];cube[3].c[1]=cube[3].c[4]=I(1);cube[selected].c[2]=I(1)
        other=finite(cube,targets,times)[1]
        assert old.encode(other.c[1])==old.encode(loss.g[3])
        assert old.encode(other.c[2])==old.encode(loss.g[selected])
        mixed.append(other.c[3]);third=third+other.c[7]
    result={'loss':[loss.v],'gradient':loss.g,'hvp':loss.h,'mixed_output':mixed,'third':[third],
            'seed_history':[2*seed*sum(((i+1)*g for i,g in enumerate(loss.g)),I(0))]}
    result.update({f'state_{i}':[x.v for x in row] for i,row in enumerate(states)})
    return result

def encode(result):return {key:[old.encode(x) for x in row] for key,row in result.items()}
def generate_at(bits):
    old.BITS=bits;cases=[];references=[]
    for tail in (False,True):
        known=list(INITIAL);known[0]+=F(int(tail),10**100)
        targets={name:analytic(known,times,bits) for name,times in [('train',TIMES),('validation',VALIDATION),('forecast',FORECAST)]}
        reference=derivatives(RAW,[values(row) for row in targets['train']],TIMES);references.append(reference)
        expected=encode(reference)
        assert all(value(x)!=0 for key in ('gradient','hvp','mixed_output','third','seed_history') for x in expected[key])
        cases.append({'label':'known-tail' if tail else 'known-plain','known':list(map(exact_parts,known)),
                      'initial':list(map(exact_parts,RAW)),'targets':targets,'expected':expected})
    differences=encode({key:[b-a for a,b in zip(references[0][key],references[1][key])] for key in ('loss','gradient')})
    assert all(value(x)!=0 for row in differences.values() for x in row)
    return cases,differences

def generate():
    a=generate_at(1024);b=generate_at(2048);assert a==b,'MPFR precision agreement'
    return {'schema':'decimal-neural-observations-reference-v1','precision':144,'order':3,'updates':2,
            'oracle':'directed MPFR analytic observations and direct width-one P3 neural formula; dual HVP and independent nilpotent mixed/third derivatives',
            'enclosure_bits':[1024,2048],'mpfr_version':old.REFERENCE.version,
            'ordinary_relative_tolerance':['1',138],'tail_relative_tolerance':['1',38],
            'rate':exact_parts(RATE),'seed':exact_parts(SEED),'state':list(map(exact_parts,INITIAL)),
            'times':list(map(exact_parts,TIMES)),'validation_times':list(map(exact_parts,VALIDATION)),
            'forecast_times':list(map(exact_parts,FORECAST)),'cases':a[0],'tail_differences':a[1]}

def close(actual,expected,tolerance=F(1,10**138)):
    wanted=value(old.encode(expected)) if isinstance(expected,I) else expected
    assert actual==0 if wanted==0 else actual!=0 and abs(actual-wanted)<=abs(wanted)*tolerance,(parts(actual),parts(wanted))

def verify_files(report,fixture):
    identity=report['producer'];shapes=[[3,1],[1],[1,2],[2]];checks=[]
    # Bind source identities here; the caller may additionally bind the executable file hash.
    reader.producer(identity,identity['executable_sha256'])
    for run in report['cases']:
        reference=next(row for row in fixture['cases'] if row['label']==run['case']);payloads={};digests={}
        for mode in ('full','first','resumed','replay'):
            payload,digest=reader.envelope(run['checkpoints'][mode],'clumsy-experiment-decimal-checkpoint-v1',
                ['backend','dtype','producer','protocol','completed_updates','parameters','training_rng'])
            assert payload['backend']==report['backend'] and payload['dtype']=='DECIMAL512' and payload['producer']==identity and payload['training_rng'] is None
            protocol=payload['protocol'];assert protocol==run[mode]['state']['fixed_experiment'] and protocol['engine']==run['engine']
            assert protocol['fixed_data_sha256']==reader.sha(reader.compact(run['data']))==run[mode]['fixed_data_sha256']
            assert protocol['fixture_sha256']==reader.sha(reader.contents(DEST)) and protocol['rate']==fixture['rate'] and protocol['initial']==reference['initial']
            steps=1 if mode=='first' else 2;assert payload['completed_updates']==steps
            state=[]
            for i,(block,shape) in enumerate(paired(payload['parameters'],shapes)):
                assert block['index']==i and len(block)==5
                state.extend(reader.record({k:v for k,v in block.items() if k!='index'},shape))
            assert state==run['full']['trace'][steps-1]['after']
            assert digest==run[mode]['state']['saved_checkpoint_sha256'] and reader.sha(reader.compact(payload))==run[mode]['state']['state_payload_sha256']
            payloads[mode]=payload;digests[mode]=digest
        assert reader.contents(run['checkpoints']['full'])==reader.contents(run['checkpoints']['resumed'])==reader.contents(run['checkpoints']['replay'])
        assert run['first']['trace']==run['full']['trace'][:1] and run['resumed']['trace']==run['full']['trace'][1:] and run['replay']['trace']==[]
        assert run['resumed']['state']['parent_checkpoint_sha256']==digests['first'] and run['replay']['state']['parent_checkpoint_sha256']==digests['resumed']
        for mode,start,end in [('full',0,2),('first',0,1),('resumed',1,2),('replay',2,2)]:
            state=run[mode]['state'];assert (state['start_updates'],state['completed_updates'],state['executed_updates'])==(start,end,end-start)
        names=['target_0','target_1','state_0','state_1','state_2','loss','gradient_0','gradient_1','gradient_2','gradient_3']
        exported,digest=reader.export(run['evaluation']['export']['path'],report['backend'],identity,names,[[2,2]]*5+[[]]+shapes)
        assert digest==run['evaluation']['export']['sha256'] and exported['metadata']=={'engine':run['engine'],'fixed_data_sha256':run['full']['fixed_data_sha256']}
        stored=[row['tensor']['values'] for row in exported['tensors']]
        assert stored[:2]==[row['values'] for row in run['data']['train']]
        assert stored[2:5]==[run['evaluation'][f'state_{i}'] for i in range(3)] and stored[5]==run['evaluation']['loss']
        assert sum(stored[6:],[])==run['evaluation']['gradient']
        checks.append({'case':run['case'],'engine':run['engine'],'checkpoints':digests,'export':digest})
    return checks

def check_report(path):
    report=json.loads(path.read_text());assert report['status']=='verified' and report['dtype']=='DECIMAL512'
    fixture=json.loads(DEST.read_text());times=values(fixture['times']);rate=value(fixture['rate']);count=0;losses=[];old.BITS=1024
    coverage={(engine,case['label']) for engine in ('GraphJvp','Recurrence') for case in fixture['cases']}
    assert len(report['cases'])==4 and {(case['engine'],case['case']) for case in report['cases']}==coverage,'engine/case coverage'
    for case in report['cases']:
        target=[values(x['values']) for x in case['data']['train']];previous=None;initial_loss=None
        expected_case=next(x for x in fixture['cases'] if x['label']==case['case'])
        assert values(case['data']['initial']['values'])==values(fixture['state'])
        assert values(case['data']['known']['values'])==values(expected_case['known'])
        assert len(case['full']['trace'])==2 and [step['iteration'] for step in case['full']['trace']]==[1,2],'training trace coverage'
        assert values(case['full']['trace'][0]['before'])==values(expected_case['initial']),'initial parameters'
        for key,row in expected_case['expected'].items():
            for a,b in paired(values(case['initial_evaluation'][key]),values(row)):close(a,b);count+=1
        for name in ('train','validation','forecast'):
            for actual,expected in paired(case['data'][name],expected_case['targets'][name]):
                for a,b in paired(values(actual['values']),values(expected)):close(a,b);count+=1
        for step in case['full']['trace']:
            raw=values(step['before']);expected=derivatives(raw,target,times)
            for key in ('loss','gradient'):
                for a,b in paired(values(step[key]),expected[key]):close(a,b);count+=1
            if previous is not None:assert raw==previous
            gradient=values(step['gradient']);after=[value(parts(x-value(parts(rate*g)))) for x,g in paired(raw,gradient)]
            assert values(step['after'])==after,'rounded SGD update';previous=after
            after_loss=finite([interval(x) for x in after],target,times)[1]
            close(value(step['after_loss'][0]),after_loss);count+=1
            assert old.REFERENCE.exact(after_loss.hi)<old.REFERENCE.exact(expected['loss'][0].lo),'SGD did not decrease loss'
            if initial_loss is None:initial_loss=value(old.encode(expected['loss'][0]))
        final=case['evaluation'];raw=values(final['parameters']);assert raw==previous
        expected=derivatives(raw,target,times)
        for key,row in expected.items():
            for a,b in paired(values(final[key]),row):close(a,b);count+=1
        final_loss=value(old.encode(expected['loss'][0]));assert final_loss<initial_loss*F(9,10),'short-run descent gate'
        for name,requested,start,initial in [('validation',VALIDATION,F(0),None),('forecast',FORECAST,TIMES[-1],expected['state_2'])]:
            target_rows=[values(x['values']) for x in case['data'][name]]
            states,loss=finite([interval(x) for x in raw],target_rows,requested,initial=initial,start=start)
            for a,b in paired(values(final[name+'_terminal']),states[-1]):close(a,b);count+=1
            close(value(final[name+'_loss']),loss);count+=1
        assert case['identical_final_bytes'] and case['fixed_targets_unchanged']
        losses.append({'case':case['case'],'engine':case['engine'],'initial':parts(initial_loss),'final':parts(final_loss),'ratio':str(float(final_loss/initial_loss))})
    assert len(report['tail_differences'])==4 and {(r['engine'],r['name']) for r in report['tail_differences']}=={(e,n) for e in ('GraphJvp','Recurrence') for n in ('loss','gradient')}
    for row in report['tail_differences']:
        wanted=fixture['tail_differences'][row['name']];assert row['expected']==wanted
        for a,b in paired(values(row['actual']),values(wanted)):close(a,b,F(1,10**38));count+=1
    files=verify_files(report,fixture)
    return {'report':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'values_checked':count,'losses':losses,'files':files}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');parser.add_argument('--report',type=Path,action='append',default=[]);args=parser.parse_args()
    if args.report:print(json.dumps({'verified':[check_report(path) for path in args.report]},indent=2))
    else:
        text=json.dumps(generate(),indent=2,sort_keys=True)+'\n'
        if args.check:assert DEST.read_text()==text,'reference fixture changed'
        else:DEST.write_text(text)
        print(json.dumps({'path':str(DEST),'sha256':hashlib.sha256(text.encode()).hexdigest(),'checked':args.check}))
