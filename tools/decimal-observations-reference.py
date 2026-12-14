#!/usr/bin/env python3
"""Directed analytic observations and independent finite P3 inverse-fit references.

Targets use directed MPFR at two precisions. Predictions use the scalar
polynomial u I + v J, J^2=-I, exact Fractions and independent derivative algebras.
The report verifier evaluates each actual stored parameter/target state; it
does not symbolically unroll rounded SGD or reuse production tensor AD.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'clumsy-tensor/tests/fixtures/decimal_observations_512.json'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

algebra=module('decimal_grid_reference',ROOT/'tools/decimal-time-grid-reference.py')
mpfr=module('decimal_observation_mpfr',ROOT/'clumsy-tensor/tests/big_decimal_taylor_green_mpfr.py')
Dual,Cube,parts,exact_parts=algebra.Dual,algebra.Cube,algebra.parts,algebra.exact_parts

def value(pair):return F(int(pair[0]))*F(10)**(-pair[1])
def values(pairs):return list(map(value,pairs))
def analytic(known,times,bits):
    mpfr.BITS=bits;I=mpfr.I;out=[]
    z=[I((int(c),s)) for c,s in map(exact_parts,known)];batch=len(z)//2
    for time in times:
        t=I(tuple(map(int,exact_parts(time))));e=(-t/10).unary('exp')
        c,s=t.unary('cos'),t.unary('sin')
        out.append([mpfr.encode(e*(c*z[b]-s*z[batch+b])) for b in range(batch)]+
                   [mpfr.encode(e*(s*z[b]+c*z[batch+b])) for b in range(batch)])
    return out

def certified(known,times):
    a=analytic(known,times,1024);b=analytic(known,times,2048)
    assert a==b,'MPFR precision agreement';return a

def finite(raw,targets,times,substeps=2,start=F(0),initial=None,intervals=None):
    d=raw[0]*raw[0]+F(1,100);w=raw[1]
    z=[x*x for x in raw[2:]] if initial is None else list(initial)
    states=[z];previous=start;batch=len(z)//2
    for i,time in enumerate(times):
        h=(time-previous if intervals is None else intervals[i])/substeps;previous=time
        u=-d*h+1+(d*d-w*w)*h*h/2+(-d*d*d+3*d*w*w)*h*h*h/6
        v=w*h-d*w*h*h+(3*d*d*w-w*w*w)*h*h*h/6
        for _ in range(substeps):
            z=[u*z[b]-v*z[batch+b] for b in range(batch)]+[v*z[b]+u*z[batch+b] for b in range(batch)]
        states.append(z)
    loss=sum((a-b)**2 for state,target in zip(states[1:],targets) for a,b in zip(state,target))/(2*len(z)*len(targets))
    return states,loss

def derivatives(raw,targets,times):
    n=len(raw);states,loss=finite([Dual.leaf(x,n,i) for i,x in enumerate(raw)],targets,times)
    cube=[Cube(x) for x in raw];cube[0].c[1]=cube[0].c[4]=F(1)
    for x in cube[2:]:x.c[2]=F(1)
    third=finite(cube,targets,times)[1]
    assert third.c[1]==third.c[4]==loss.g[0]
    assert third.c[2]==sum(loss.g[2:]) and third.c[5]==loss.h[0][0]
    assert third.c[3]==sum(loss.h[0][2:])
    seed=F(7,20)
    result={'loss':[loss.v],'gradient':loss.g,'mixed_initial':loss.h[0][2:],
            'third':[third.c[7]],'hvp':[seed*seed*sum((j+1)*row[j] for j in range(n)) for row in loss.h],
            'seed_history':[2*seed*sum((j+1)*x for j,x in enumerate(loss.g))]}
    result.update({f'state_{i}':[x.v for x in row] for i,row in enumerate(states)})
    assert all(x!=0 for key in ('gradient','mixed_initial','third','hvp','seed_history') for x in result[key])
    return result

def generate():
    times=[F(1,8),F(3,8)];validation=[F(1,16),F(1,4)];forecast=[F(1,2),F(3,4)]
    raw=[F(1,2)+F(1,10**100),F(4,5),F(9,10),F(3,5),F(2,5),F(11,10)]
    cases=[];references=[]
    for tail in (False,True):
        known=[F(1)+(F(1,10**100) if tail else 0),F(1,4),F(1,4),F(1)]
        targets={name:certified(known,t) for name,t in [('train',times),('validation',validation),('forecast',forecast)]}
        expected=derivatives(raw,[values(row) for row in targets['train']],times);references.append(expected)
        cases.append({'label':'known-tail' if tail else 'known-plain','known':list(map(exact_parts,known)),
                      'initial':list(map(exact_parts,raw)),'targets':targets,
                      'expected':{k:list(map(parts,v)) for k,v in expected.items()}})
    deltas={key:[parts(b-a) for a,b in zip(references[0][key],references[1][key])] for key in ('loss','gradient')}
    assert value(deltas['loss'][0])!=0
    assert all(value(deltas['gradient'][i])!=0 for i in (0,1,2,4))
    assert all(value(deltas['gradient'][i])==0 for i in (3,5)) # Unchanged second trajectory.
    primitive_times=[F(-1,8),F(0),F(5,16)+F(1,10**100)]
    primitive_known=[F(1),F(1,4),F(1,4),F(1)]
    return {'schema':'decimal-observations-reference-v1','precision':144,'order':3,'substeps':2,'updates':2,
            'oracle':'directed MPFR analytic targets at 1024/2048 bits; exact Fraction uI+vJ finite P3 map; Dual/Cube cross-checks',
            'enclosure_bits':[1024,2048],'mpfr_version':mpfr.REFERENCE.version,
            'ordinary_relative_tolerance':['1',139],'tail_relative_tolerance':['1',39],
            'rate':exact_parts(F(1,16)),'seed':exact_parts(F(7,20)),
            'times':list(map(exact_parts,times)),'validation_times':list(map(exact_parts,validation)),
            'forecast_times':list(map(exact_parts,forecast)),'cases':cases,'tail_differences':deltas,
            'primitive':{'known':list(map(exact_parts,primitive_known)),'times':list(map(exact_parts,primitive_times)),
                         'targets':certified(primitive_known,primitive_times)}}

def close(actual,expected,tolerance=F(1,10**139)):
    assert actual==0 if expected==0 else actual!=0 and abs(actual-expected)<=abs(expected)*tolerance,(parts(actual),parts(expected))

def check_report(path):
    report=json.loads(path.read_text());assert report['status']=='verified' and report['dtype']=='DECIMAL512'
    fixture=json.loads(DEST.read_text());times=values(fixture['times']);rate=value(fixture['rate'])
    count=0;losses=[]
    for case in report['cases']:
        targets=[values(t['values']) for t in case['data']['train']]
        expected_case=next(x for x in fixture['cases'] if x['label']==case['case'])
        for actual,expected in zip(targets,expected_case['targets']['train']):
            for a,b in zip(actual,values(expected)):close(a,b);count+=1
        previous=None;initial_loss=None
        for step in case['full']['trace']:
            raw=values(step['before']);expected=derivatives(raw,targets,times)
            for key in ('loss','gradient'):
                for a,b in zip(values(step[key]),expected[key]):close(a,b);count+=1
            if previous is not None:assert raw==previous
            gradient=values(step['gradient'])
            after=[value(parts(x-value(parts(rate*g)))) for x,g in zip(raw,gradient)]
            assert values(step['after'])==after,'rounded SGD update';previous=after
            after_loss=finite(after,targets,times)[1]
            assert after_loss<expected['loss'][0],'SGD did not decrease fixed observation loss'
            if initial_loss is None:initial_loss=expected['loss'][0]
        final=case['evaluation'];raw=values(final['parameters']);assert raw==previous
        expected=derivatives(raw,targets,times)
        for key,reference in expected.items():
            for a,b in zip(values(final[key]),reference):close(a,b);count+=1
        assert expected['loss'][0]<initial_loss*F(9,10),'insufficient short-run loss decrease'
        for name,requested,start,initial,intervals in [
                ('validation',values(fixture['validation_times']),F(0),None,None),
                ('forecast',values(fixture['forecast_times']),times[-1],expected['state_2'],[times[0],times[1]-times[0]])]:
            target=[values(t['values']) for t in case['data'][name]]
            states,loss=finite(raw,target,requested,start=start,initial=initial,intervals=intervals)
            for a,b in zip(values(final[name+'_terminal']),states[-1]):close(a,b);count+=1
            close(value(final[name+'_loss']),loss);count+=1
        losses.append({'case':case['case'],'engine':case['engine'],'initial':parts(initial_loss),'final':parts(expected['loss'][0]),
                       'final_initial_ratio':str(float(expected['loss'][0]/initial_loss))})
        assert case['identical_final_bytes'] and case['fixed_targets_unchanged']
    assert len(report['cases'])==4
    return {'report':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'values_checked':count,'losses':losses}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    parser.add_argument('--report',type=Path,action='append',default=[]);args=parser.parse_args()
    if args.report:
        print(json.dumps({'verified':[check_report(path) for path in args.report]},indent=2))
    else:
        text=json.dumps(generate(),indent=2,sort_keys=True)+'\n'
        if args.check:assert DEST.read_text()==text,'reference fixture changed'
        else:DEST.write_text(text)
        print(json.dumps({'path':str(DEST),'sha256':hashlib.sha256(text.encode()).hexdigest(),'checked':args.check}))
