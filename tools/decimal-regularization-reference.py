#!/usr/bin/env python3
"""Directed independent neural derivative formulas and continuous refinement oracle."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import re

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'clumsy-tensor/tests/fixtures/decimal_regularization_512.json'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
neural=module('regularization_neural',ROOT/'tools/decimal-neural-observations-reference.py')
old,I,D,Cube=neural.old,neural.I,neural.D,neural.Cube
interval,parts,exact_parts=neural.interval,neural.parts,neural.exact_parts
value=neural.reader.fraction
def values(row):
    assert isinstance(row,list),'decimal vector'
    return [value(x) for x in row]
INITIAL=neural.INITIAL
RAW=neural.RAW+[F(1,4),F(1,2),F(1,2)]
TIMES=[F(1,8),F(7,16)]
FLOOR=F(1,16)
RATE=F(2)

def direct(raw,targets,p,k,initial=INITIAL,intervals=None):
    lift=type(raw[0]);z=[lift(interval(x)) for x in initial];states=[z];derivatives=[]
    a,wx,wy,c,vx,vy,bx,by=raw[:8];beta=wx*vx+wy*vy;c=c*c
    steps=[raw[8]*raw[8]+lift(interval(FLOOR)),raw[9]*raw[9]+lift(interval(FLOOR))] if intervals is None else [lift(interval(h)) for h in intervals]
    time=lift(I(0));penalty=lift(I(0));data=lift(I(0))
    for step,h in enumerate(steps):
        next_state=[];derivative=[];contract=lift(I(0))
        for x,y in zip(z[::2],z[1::2]):
            q=(a*time+wx*x+wy*y+c).tanh();s=1-q*q;d=a+wx*bx+wy*by+beta*q
            f2=s*d;f3=f2*(beta*s-2*q*d)
            f4=f2*(beta*beta*s*s-8*beta*q*s*d+(4*q*q-2*s)*d*d)
            fs=[None,None,f2,f3,f4]
            derivative.extend([vx*fs[k],vy*fs[k]]);contract=contract+fs[k]*fs[k]
            for state,v,b in ((x,vx,bx),(y,vy,by)):
                increment=b+v*q
                if p>=2:increment=increment+h*v*f2/2
                if p>=3:increment=increment+h*h*v*f3/6
                if p>=4:increment=increment+h*h*h*v*f4/24
                next_state.append(state+h*increment)
        penalty=penalty+h*(vx*vx+vy*vy)*contract/(len(initial)//2)
        z=next_state;states.append(z);derivatives.append(derivative);time=time+h
        if targets is not None:
            for actual,wanted in zip(z,targets[step]):
                e=actual-lift(interval(wanted));data=data+e*e/(2*len(z)*len(targets))
    return states,derivatives,penalty,data,data+raw[10]*raw[10]*penalty

def references(raw,targets,k):
    old.DIM=len(raw)
    dual=[D(interval(x),[I(int(i==j)) for j in range(len(raw))]) for i,x in enumerate(raw)]
    states,derivatives,penalty,data,total=direct(dual,targets,2,k)
    result={'penalty':[penalty.v],'data':[data.v],'total':[total.v],'gradient':total.g,
            'penalty_selected':[penalty.g[i] for i in (3,8,9)]}
    for name,rows in [('state',states),('derivative',derivatives)]:
        result.update({f'{name}_{i}':[x.v for x in row] for i,row in enumerate(rows)})
    mixed=[];third=[];second=None
    for selected in (3,8,9):
        cube=[Cube(interval(x)) for x in raw];cube[10].c[1]=cube[10].c[4]=I(1);cube[selected].c[2]=I(1)
        loss=direct(cube,targets,2,k)[4]
        assert old.encode(loss.c[1])==old.encode(total.g[10])
        assert old.encode(loss.c[2])==old.encode(total.g[selected])
        assert old.encode(loss.c[5])==old.encode(2*penalty.v)
        assert old.encode(loss.c[7])==old.encode(2*penalty.g[selected])
        second=loss.c[5];mixed.append(loss.c[3]);third.append(loss.c[7])
    result.update(weight_second=[second],weight_mixed=mixed,weight_third=third)
    return result

def encode(result):return {key:[old.encode(x) for x in row] for key,row in result.items()}
def unary(name,x):
    lo,hi=old.MP(bits=old.BITS),old.MP(bits=old.BITS)
    getattr(old.lib,'mpfr_'+name)(lo.raw,x.lo.raw,3);getattr(old.lib,'mpfr_'+name)(hi.raw,x.hi.raw,2)
    return I(bounds=(lo,hi))
def continuous(raw,horizon):
    a,wx,wy,c,vx,vy,bx,by=map(interval,raw[:8])
    assert raw[0]==raw[6]==raw[7]==0
    beta=wx*vx+wy*vy;factor=unary('exp',beta*interval(horizon));states=[];integral=I(0)
    def antiderivative(q):
        q2=q*q;q4=q2*q2;q6=q4*q2;q8=q4*q4
        return q2/2-7*q4/4+5*q6/2-9*q8/8
    # dF3/dq = q*(1-q^2)*(1-3*q^2)^2; exact polynomial check.
    assert [1,-7,15,-9]==[1,-1-6,6+9,-9]
    for x,y in zip(INITIAL[::2],INITIAL[1::2]):
        x,y=interval(x),interval(y);r0=wx*x+wy*y+c*c
        r=unary('asinh',unary('sinh',r0)*factor)
        states.extend([x+vx*(r-r0)/beta,y+vy*(r-r0)/beta])
        integral=integral+antiderivative(r.tanh())-antiderivative(r0.tanh())
    return states,(vx*vx+vy*vy)*beta*beta*beta*integral/(len(INITIAL)//2)

def generate_at(bits):
    old.BITS=bits;targets=[values(row) for row in neural.analytic(INITIAL,TIMES,bits)];cases=[];deltas=[]
    for k in (3,4):
        reference=references(RAW,targets,k);expected=encode(reference)
        assert all(value(x)!=0 for key in ('gradient','penalty_selected','weight_second','weight_mixed','weight_third') for x in expected[key])
        cases.append({'regularizer_order':k,'expected':expected})
        tail=list(RAW);tail[3]+=F(1,10**100);tailed=references(tail,targets,k)
        deltas.append({'regularizer_order':k,'expected':encode({key:[b-a for a,b in zip(reference[key],tailed[key])]
            for key in ('penalty','total','state_2','penalty_selected')})})
    soluble=list(RAW);soluble[0]=soluble[6]=soluble[7]=F(0);horizon=F(1,2)
    exact,integral=continuous(soluble,horizon);refinement=[]
    for p in (2,4):
        previous_state=previous_penalty=None
        for n in (2,4,8):
            states,_,penalty,_,_=direct(list(map(interval,soluble)),None,p,3,intervals=[horizon/n]*n)
            error=[a-b for a,b in zip(states[-1],exact)]
            state_error=max(abs(value(old.encode(x))) for x in error)
            penalty_error=abs(value(old.encode(penalty-integral)))
            row={'order':p,'steps':n,'terminal':[old.encode(x) for x in states[-1]],'penalty':[old.encode(penalty)],
                 'continuous_state':[old.encode(x) for x in exact],'continuous_penalty':[old.encode(integral)],
                 'state_error':[old.encode(x) for x in error],'penalty_error':[old.encode(penalty-integral)]}
            if previous_state is not None:
                # A priori conservative gates: state ratio > 3 (P2), > 12 (P4); left quadrature > 1.5.
                assert previous_state/state_error > (3 if p==2 else 12)
                assert previous_penalty/penalty_error > F(3,2)
                row['state_refinement_ratio']=parts(previous_state/state_error)
                row['penalty_refinement_ratio']=parts(previous_penalty/penalty_error)
            previous_state,previous_penalty=state_error,penalty_error;refinement.append(row)
    return {'cases':cases,'targets':[[old.encode(interval(x)) for x in row] for row in targets],
            'tail_differences':deltas,'refinement':refinement,'soluble_parameters':list(map(exact_parts,soluble[:8])),
            'horizon':exact_parts(horizon)}

def generate():
    a=generate_at(1024);b=generate_at(2048);assert a==b,'MPFR precision agreement'
    return dict(a,schema='decimal-regularization-reference-v1',precision=144,enclosure_bits=[1024,2048],mpfr_version=old.REFERENCE.version,
        oracle='direct total neural derivatives through order four; directed dual and independent nilpotent derivatives; soluble autonomous neural flow',
        ordinary_relative_tolerance=['1',138],tail_relative_tolerance=['1',38],
        parameters=list(map(exact_parts,RAW[:8])),mesh=list(map(exact_parts,RAW[8:10])),raw_weight=exact_parts(RAW[10]),
        interval_floor=exact_parts(FLOOR),rate=exact_parts(RATE),state=list(map(exact_parts,INITIAL)),
        times=list(map(exact_parts,TIMES)),tail=exact_parts(F(1,10**100)),order=2,batch=2)

def close(actual,expected,tolerance=F(1,10**138)):
    expected=value(old.encode(expected)) if isinstance(expected,I) else expected
    assert actual==0 if expected==0 else actual!=0 and abs(actual-expected)<=abs(expected)*tolerance,(parts(actual),parts(expected))

def paired(a,b):
    assert len(a)==len(b),'reference vector arity'
    return zip(a,b)

def sha_file(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def work(engine,n,p,k):
    q=max(p,k);recurrence=engine=='Recurrence'
    return {'rhs_evaluations':0 if recurrence else n*q,'jvp_sweeps':0 if recurrence else n*q*(q-1)//2,
            'parameter_series':4 if recurrence else 0,'coefficient_work':{
                'coefficient_steps':n*q if recurrence else 0,'product_terms':n*q*(q-1) if recurrence else 0,
                'matmul_terms':2*n*q if recurrence else 0,'tanh_primals':n if recurrence else 0}}

def check_report(path,executable_sha):
    report=json.loads(path.read_text());fixture=json.loads(DEST.read_text());old.BITS=1024;count=0;tail_count=0
    assert report['status']=='verified' and report['dtype']=='DECIMAL512'
    assert re.fullmatch(r'CPU|(?:CUDA|HIP)\([0-9]+\)',report['backend']),'recognized qualified backend'
    declared=set(re.findall(r'\("([^"]+)",include_bytes!',(ROOT/'clumsy-tensor/examples/scientific.rs').read_text()))
    assert len(declared)>20 and set(report['producer']['application_source_files'])==declared,'complete source inventory'
    neural.reader.producer(report['producer'],executable_sha)
    coverage={(e,k) for e in ('GraphJvp','Recurrence') for k in (3,4)}
    assert len(report['cases'])==4 and {(x['engine'],x['regularizer_order']) for x in report['cases']}==coverage,'regularization coverage'
    targets=[values(row) for row in fixture['targets']]
    assert report['precision']==fixture['precision'] and report['ordinary_relative_tolerance']==fixture['ordinary_relative_tolerance']
    assert report['tail_relative_tolerance']==fixture['tail_relative_tolerance']
    assert report['configuration']['task']=='DecimalRegularizationVerify'
    for case in report['cases']:
        k=case['regularizer_order'];expected=next(x['expected'] for x in fixture['cases'] if x['regularizer_order']==k)
        assert values(case['parameters'])==values(fixture['parameters'])
        assert values(case['mesh'])==values(fixture['mesh']) and case['raw_weight']==fixture['raw_weight']
        assert set(case['initial'])==set(expected),'initial result coverage'
        assert case['work']==work(case['engine'],2,2,k),'forward work'
        grid=case['grid'];assert grid['schema']=='decimal-time-grid-v1' and grid['dtype']=='DECIMAL512' and grid['mode']=='explicit-intervals-v1'
        assert values(grid['points'])==[F(0)]+values(fixture['times']) and values(grid['elapsed'])==values(fixture['times'])
        assert values(grid['intervals'])==[x*x+value(fixture['interval_floor']) for x in values(fixture['mesh'])]
        assert grid['requested_terminal'] is None and grid['weights']==[]
        for a,b in paired(values(case['targets']),sum(targets,[])):close(a,b);count+=1
        for key,row in expected.items():
            for actual,wanted in paired(values(case['initial'][key]),values(row)):close(actual,wanted);count+=1
        assert case['prefix_states_equal'] is True and case['duplicate_batch_equal'] is True
        assert set(case['zero_weight'])=={'total','direct_gradient','raw_gradient','raw_second'},'zero-weight coverage'
        for key,row in case['zero_weight'].items():
            wanted=case['initial']['data'] if key=='total' else case['initial']['penalty'] if key=='direct_gradient' else [['0',0]] if key=='raw_gradient' else case['initial']['weight_second']
            for a,b in paired(values(row),values(wanted)):close(a,b);count+=1
        trace=case['update'];assert values(trace['before'])==values(fixture['parameters'])
        gradient=values(case['initial']['gradient'])[:8];rate=value(fixture['rate'])
        after=[value(parts(x-value(parts(rate*g)))) for x,g in paired(values(trace['before']),gradient)]
        assert values(trace['after'])==after,'rounded parameter-only SGD update'
        raw=after+values(fixture['mesh'])+[value(fixture['raw_weight'])]
        states,derivatives,penalty,data,total=direct(list(map(interval,raw)),targets,2,k)
        assert set(trace)=={'before','after','penalty','data','total','state_0','state_1','state_2','derivative_0','derivative_1'},'update coverage'
        for name,rows in [('state',states),('derivative',derivatives)]:
            for i,row in enumerate(rows):
                for a,b in paired(values(trace[f'{name}_{i}']),row):close(a,b);count+=1
        for key,wanted in [('penalty',penalty),('data',data),('total',total)]:
            actual=values(trace[key]);assert len(actual)==1;close(actual[0],wanted);count+=1
        assert value(trace['total'][0])<value(case['initial']['total'][0]),'SGD loss descent'
        difference=next(x['expected'] for x in fixture['tail_differences'] if x['regularizer_order']==k)
        assert set(case['tail_differences'])==set(difference)
        for key,row in difference.items():
            for a,b in paired(values(case['tail_differences'][key]),values(row)):close(a,b,F(1,10**38));tail_count+=1
    expected_coverage={(e,p,n) for e in ('GraphJvp','Recurrence') for p in (2,4) for n in (2,4,8)}
    assert len(report['refinement'])==12 and {(x['engine'],x['order'],x['steps']) for x in report['refinement']}==expected_coverage,'refinement coverage'
    measured_errors={}
    for row in report['refinement']:
        wanted=next(x for x in fixture['refinement'] if (x['order'],x['steps'])==(row['order'],row['steps']))
        assert row['work']==work(row['engine'],row['steps'],row['order'],3),'refinement work'
        for key in ('terminal','penalty'):
            for a,b in paired(values(row[key]),values(wanted[key])):close(a,b);count+=1
        for key in ('continuous_state','continuous_penalty'):
            assert row[key]==wanted[key]
        for key,left,right in [('state_error','terminal','continuous_state'),('penalty_error','penalty','continuous_penalty')]:
            difference=[parts(a-b) for a,b in paired(values(row[left]),values(row[right]))]
            assert row[key]==difference,'reported continuous error arithmetic'
        measured_errors[(row['engine'],row['order'],row['steps'])]=(max(map(abs,values(row['state_error']))),abs(value(row['penalty_error'][0])))
    for row in report['refinement']:
        if row['steps']>2:
            current=measured_errors[(row['engine'],row['order'],row['steps'])];previous=measured_errors[(row['engine'],row['order'],row['steps']//2)]
            for key,a,b in zip(('state_refinement_ratio','penalty_refinement_ratio'),previous,current):
                assert value(row[key])==value(parts(a/b)),'refinement ratio arithmetic'
            assert value(row['state_refinement_ratio'])>(3 if row['order']==2 else 12)
            assert value(row['penalty_refinement_ratio'])>F(3,2)
    labels={f'{e}/{i}' for e in ('GraphJvp','Recurrence') for i in range(18)}
    if report['backend']!='CPU':labels|={f'{e}/owner/{i}' for e in ('GraphJvp','Recurrence') for i in range(3)}
    assert len(report['boundaries'])==len(labels) and set(report['boundaries'])==labels,'boundary coverage'
    return {'report':str(path),'ordinary_checks':count,'tail_checks':tail_count,'cases':4,'refinement_cases':12}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');parser.add_argument('--report',type=Path);parser.add_argument('--executable',type=Path)
    args=parser.parse_args()
    if args.report:
        assert args.executable is not None,'--report requires --executable for artifact identity'
        print(json.dumps(check_report(args.report,sha_file(args.executable)),indent=2))
    else:
        result=generate()
        if args.write:DEST.write_text(json.dumps(result,indent=2)+'\n')
        else:assert json.loads(DEST.read_text())==result,'fixture reproduction'
        print(json.dumps({'status':'certified','fixture':str(DEST),'cases':len(result['cases']),'refinement':len(result['refinement']),'enclosure_bits':result['enclosure_bits']},indent=2))
