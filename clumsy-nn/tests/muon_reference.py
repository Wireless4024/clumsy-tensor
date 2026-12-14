"""Independent high-precision matrix recurrence for working-precision Muon."""
import decimal
import json
from pathlib import Path
D=decimal.Decimal

def mm(a,b):
    return [[sum((x*y for x,y in zip(row,column)),D(0)) for column in zip(*b)] for row in a]
def transpose(a):
    return [list(row) for row in zip(*a)]
def combine(a,b,x,y):
    return [[x*p+y*q for p,q in zip(ar,br)] for ar,br in zip(a,b)]
def scale(a,x):
    return [[v*x for v in row] for row in a]
def parts(value):
    with decimal.localcontext() as context:
        context.prec=144
        value=+value
    sign,digits,exponent=value.as_tuple()
    return [('-' if sign else '')+''.join(map(str,digits)),-exponent]

def fixtures(precision):
    with decimal.localcontext() as context:
        context.prec=precision
        cases=[]
        for rows,cols,inputs in [(2,3,[3,-1,2,0,4,-2]),(3,2,[3,-1,2,0,4,-2]),(2,2,[1,2,2,4]),(1,2,['1e-12','-2e-12'])]:
            for nesterov in [False,True]:
                m=[[D(0)]*cols for _ in range(rows)]
                p=[[D(2)]*cols for _ in range(rows)]
                trace=[]
                for factor in ['1','-0.25','0','0.5']:
                    flat=[D(v)*D(factor) for v in inputs]
                    g=[flat[i*cols:(i+1)*cols] for i in range(rows)]
                    m=combine(m,g,D('.5'),D('.5'))
                    x=combine(g,m,D('.5'),D('.5')) if nesterov else m
                    norm=sum((v*v for row in x for v in row),D(0)).sqrt()+D('1e-7')
                    x=scale(x,1/norm)
                    if rows>cols: x=transpose(x)
                    for _ in range(5):
                        gram=mm(x,transpose(x))
                        # Direct quintic polynomial, independently associated.
                        x=combine(scale(x,D('3.4445')),combine(mm(gram,x),mm(mm(gram,gram),x),D('-4.775'),D('2.0315')),D(1),D(1))
                    if rows>cols: x=transpose(x)
                    aspect=max(D(1),D(rows)/D(cols)).sqrt()
                    p=combine(p,x,D('.98'),-D('.1')*aspect)
                    trace.append({'gradient':[parts(v) for row in g for v in row],'parameter':[parts(v) for row in p for v in row],
                                  'momentum':[parts(v) for row in m for v in row]})
                cases.append({'shape':[rows,cols],'nesterov':nesterov,'trace':trace})
        return cases

if __name__=='__main__':
    result=fixtures(320)
    assert result==fixtures(640),'reference is unstable at 144 digits'
    Path(__file__).with_name('fixtures').joinpath('muon.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Muon reference: 320/640-digit agreement for rectangular, rank-deficient, zero and tiny-gradient trajectories')
