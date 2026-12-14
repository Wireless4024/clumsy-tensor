#!/usr/bin/env python3
"""Check full native decimal operations against independent integer arithmetic.

Both controls use the same external scratch representation. GPU events measure
homogeneous batches; allocation, transfer and oracle work are outside timing.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import struct

ROOT=Path(__file__).resolve().parents[1]
P=C.c_void_p
U=C.c_uint
Z=C.c_size_t

def rounded(coefficient,drop,mode):
    negative=coefficient<0
    magnitude=abs(coefficient)
    if drop>len(str(magnitude)):
        quotient,remainder,half=0,magnitude,-1
    else:
        divisor=10**drop
        quotient,remainder=divmod(magnitude,divisor)
        half=(2*remainder>divisor)-(2*remainder<divisor)
    if remainder and mode==7:return None
    increment=remainder!=0 and (
        (mode==0 and (half>0 or half==0 and quotient%2)) or
        (mode==1 and half>=0) or (mode==2 and half>0) or mode==4 or
        (mode==5 and not negative) or (mode==6 and negative))
    quotient+=increment
    return -quotient if negative else quotient

def reference(n,scale_bits,a,b,operation,precision,mode,target):
    capacity=len(str(1<<(32*n-1)))
    low,high=-(1<<(scale_bits-1)),(1<<(scale_bits-1))-1
    minimum,maximum=-(1<<(32*n-1)),(1<<(32*n-1))-1
    if operation<3 and precision>=capacity:return 1,None
    ac,sa=a;bc,sb=b
    if operation==3:
        if ac==0:return 0,(0,target)
        drop=sa-target
        if drop<0:
            if -drop>capacity:return 3,None
            coefficient=ac*10**(-drop)
        else:coefficient=rounded(ac,drop,mode)
        if coefficient is None:return 5,None
        return (0,(coefficient,target)) if minimum<=coefficient<=maximum else (3,None)
    if operation==2:coefficient,scale=ac*bc,sa+sb
    elif ac==0:coefficient,scale=(-bc if operation==1 else bc),sb
    elif bc==0:coefficient,scale=ac,sa
    else:
        # The corpus bounds this independent exact construction; extreme-scale
        # cases use equal scales, zero operands, multiplication or rescaling.
        assert abs(sa-sb)<=2000
        scale=max(sa,sb)
        coefficient=ac*10**(scale-sa)+(1 if operation==0 else -1)*bc*10**(scale-sb)
    if precision:
        drop=max(0,len(str(abs(coefficient)))-precision)
        coefficient=rounded(coefficient,drop,mode)
        if coefficient is None:return 5,None
        scale-=drop
    if coefficient==0:return 0,(0,0)
    while coefficient%10==0:coefficient//=10;scale-=1
    if scale<low:
        places=low-scale
        if places>capacity:return 4,None
        coefficient*=10**places;scale=low
        if precision and len(str(abs(coefficient)))>precision:return 4,None
    if scale>high:return 4,None
    return (0,(coefficient,scale)) if minimum<=coefficient<=maximum else (3,None)

def cases(n):
    scale_bits=64 if n==33 else 32
    precision=len(str(1<<(32*n-1)))-1
    low,high=-(1<<(scale_bits-1)),(1<<(scale_bits-1))-1
    minimum,maximum=-(1<<(32*n-1)),(1<<(32*n-1))-1
    rows=[]
    def add(a,b,operation,p=precision,mode=0,target=0,expected=None):
        result=reference(n,scale_bits,a,b,operation,p,mode,target)
        if expected is not None:assert result==(0,tuple(expected)),(n,a,b,operation,result,expected)
        rows.append((a,b,(operation,p,mode,0,target),result))
    # The new reference is itself checked against the retained MPFR/rational
    # corpus before it supplies any new expected value.
    if n in (3,15):
        fixture=json.loads((ROOT/f'clumsy-compute/tests/fixtures/big_decimal_{32*(n+1)}.json').read_text())
        for row in fixture['cases']:
            for op in range(3):add((int(row['a'][0]),row['a'][1]),(int(row['b'][0]),row['b'][1]),op,
                expected=(int(row['expected'][op][0]),row['expected'][op][1]))
    rng=random.Random(0xDEC1A100+n)
    coefficients=[0,1,-1,5,-5,15,-15,maximum,minimum,10**precision+5,10**precision-5]
    coefficients += [rng.randrange(minimum,maximum+1) for _ in range(12)]
    for index,ac in enumerate(coefficients):
        bc=coefficients[(index+7)%len(coefficients)]
        sa,sb=((index%7)-3)*9,((index%5)-2)*10
        for op in range(3):
            for p in (0,7,precision):
                for mode in range(8):add((ac,sa),(bc,sb),op,p,mode)
        for mode in range(8):
            for target in (sa-precision-2,sa-1,sa,sa+1,sa+precision+1,low,high):
                add((ac,sa),(0,0),3,precision,mode,target)
    for scale in (low,high):
        for ac,bc in ((0,1),(1,1),(-1,1),(10,1),(maximum,minimum)):
            for op in range(3):
                for p in (0,precision):add((ac,scale),(bc,scale),op,p)
    add((1,0),(1,0),0,precision+1)
    # Whole-integer quotient/remainder witnesses across nine-digit boundaries.
    # Both memory rescale and contextual finish must retain guard versus sticky.
    for places in sorted({1,8,9,10,17,18,19,26,27,28,precision-1}):
        unit=10**places
        for quotient in (12,13,99):
            for tail in (0,1,unit//2-1,unit//2,unit//2+1,unit-1):
                coefficient=quotient*unit+tail
                if coefficient>maximum:continue
                for sign in (-1,1):
                    for mode in range(8):
                        a=(sign*coefficient,places)
                        add(a,(0,0),3,precision,mode,0)
                        add(a,(1,0),2,2,mode)
    # The remote operand exercises incoming sticky in contextual Add/Sub.
    for sign in (-1,1):
        for tiny in (-1,1):
            for op in (0,1):
                for mode in range(8):add((sign,0),(tiny,1000),op,2,mode)
    return rows

def encode(n,value,padding=0xa5):
    coefficient,scale=value
    raw=coefficient.to_bytes(4*n,'little',signed=True)
    if n==33:return raw+bytes([padding])*4+struct.pack('<q',scale)
    return raw+struct.pack('<i',scale)

class GPU:
    def __init__(self,backend,image):
        self.backend=backend;self.allocations=[]
        self.lib=C.CDLL('libcuda.so.1' if backend=='cuda' else 'libamdhip64.so')
        def bind(cuda,hip,types):
            f=getattr(self.lib,cuda if backend=='cuda' else hip);f.argtypes=types;f.restype=C.c_int
            def call(*args):
                error=f(*args)
                if error:raise RuntimeError(f'{f.__name__}: native error {error}')
            return call
        self.bind=bind
        bind('cuInit','hipInit',[U])(0)
        if backend=='cuda':
            self.context=P();bind('cuDevicePrimaryCtxRetain','',[C.POINTER(P),C.c_int])(C.byref(self.context),0)
            bind('cuCtxSetCurrent','',[P])(self.context)
        else:bind('','hipSetDevice',[C.c_int])(0)
        self.module=P();bind('cuModuleLoad','hipModuleLoad',[C.POINTER(P),C.c_char_p])(C.byref(self.module),str(image).encode())
        self.get_function=bind('cuModuleGetFunction','hipModuleGetFunction',[C.POINTER(P),P,C.c_char_p])
        self.allocate=bind('cuMemAlloc_v2','hipMalloc',[C.POINTER(P),Z])
        self.free=bind('cuMemFree_v2','hipFree',[P])
        if backend=='cuda':
            self.upload=bind('cuMemcpyHtoD_v2','',[P,P,Z]);self.download=bind('cuMemcpyDtoH_v2','',[P,P,Z])
        else:
            copy=bind('','hipMemcpy',[P,P,Z,C.c_int])
            self.upload=lambda dst,src,n:copy(dst,src,n,1)
            self.download=lambda dst,src,n:copy(dst,src,n,2)
        self.execute=bind('cuLaunchKernel','hipModuleLaunchKernel',[P,U,U,U,U,U,U,U,P,C.POINTER(P),P])
        self.sync=bind('cuCtxSynchronize','hipDeviceSynchronize',[])
        self.record=bind('cuEventRecord','hipEventRecord',[P,P])
        self.wait_event=bind('cuEventSynchronize','hipEventSynchronize',[P])
        self.elapsed=bind('cuEventElapsedTime','hipEventElapsedTime',[C.POINTER(C.c_float),P,P])
        self.destroy_event=bind('cuEventDestroy_v2','hipEventDestroy',[P])
        self.stream=P();bind('cuStreamCreate','hipStreamCreateWithFlags',[C.POINTER(P),U])(C.byref(self.stream),1)
        self.begin_capture=bind('cuStreamBeginCapture_v2','hipStreamBeginCapture',[P,C.c_int])
        self.end_capture=bind('cuStreamEndCapture','hipStreamEndCapture',[P,C.POINTER(P)])
        self.instantiate=bind('cuGraphInstantiate_v2','hipGraphInstantiate',[C.POINTER(P),P,P,P,Z])
        self.launch_graph=bind('cuGraphLaunch','hipGraphLaunch',[P,P])
        self.destroy_graph=bind('cuGraphDestroy','hipGraphDestroy',[P])
        self.destroy_executable=bind('cuGraphExecDestroy','hipGraphExecDestroy',[P])
    def event(self):
        event=P()
        if self.backend=='cuda':self.bind('cuEventCreate','',[C.POINTER(P),U])(C.byref(event),0)
        else:self.bind('','hipEventCreate',[C.POINTER(P)])(C.byref(event))
        return event
    def buffer(self,data):
        pointer=P();self.allocate(C.byref(pointer),len(data));self.allocations.append(pointer)
        self.upload(pointer,C.c_char_p(data),len(data));return pointer.value
    def fetch(self,pointer,size):
        data=C.create_string_buffer(size);self.download(data,P(pointer),size);return data.raw
    def release(self):
        for pointer in self.allocations:self.free(pointer)
        self.allocations=[]
    def function(self,name):
        value=P();self.get_function(C.byref(value),self.module,name.encode());return value
    def launch(self,function,arguments,threads,block=128):
        values=[P(value) for value in arguments]
        parameters=(P*len(values))(*(C.cast(C.byref(value),P) for value in values))
        self.execute(function,(threads+block-1)//block,1,1,block,1,1,0,self.stream,parameters,None)

def check_batch(gpu,n,rows,width,benchmark=False,mode=None):
    count=len(rows);size=len(encode(n,(0,0)));guard=bytes([0xa5])*64
    left=guard+b''.join(encode(n,row[0]) for row in rows)+guard
    right=guard+b''.join(encode(n,row[1]) for row in rows)+guard
    parameters=guard+b''.join(struct.pack('<IIIIq',*row[2]) for row in rows)+guard
    empty=bytes([0x5a])*(count*size)
    expected=guard+b''.join(encode(n,row[3][1],0x5a) if row[3][0]==0 else empty[:size] for row in rows)+guard
    if benchmark:assert all(row[3][0]==0 for row in rows)
    a=gpu.buffer(left)+64;b=gpu.buffer(right)+64;p=gpu.buffer(parameters)+64
    scratch_data=guard+bytes([0xcd])*(48*n*count)+guard
    scratch=gpu.buffer(scratch_data)+64;out=gpu.buffer(guard+empty+guard)+64
    status_data=guard+bytes([0xa5])*(4*width*count)+guard
    status=gpu.buffer(status_data)+64
    results=[]
    try:
        for selected in ('scalar','grouped','cooperative') if mode is None else (mode,):
            cooperative=selected=='cooperative'
            name=f'decimal_{selected}_{n}'
            function=gpu.function(name)
            args=[a,b,out,scratch,0 if benchmark else status,p,count]
            threads=count*(width if selected!='scalar' else 1)
            # Pageable host-to-device copies may return before their DMA ends;
            # our nonblocking execution stream has no legacy-stream dependency.
            # Complete initial uploads and between-mode resets outside timing.
            gpu.sync()
            # Repeat without clearing workspace to exercise dirty bank reuse.
            for repeat in range(2):
                gpu.launch(function,args,threads);gpu.sync()
                actual=gpu.fetch(out-64,len(expected))
                if actual!=expected:
                    at=next(i for i,(x,y) in enumerate(zip(actual,expected)) if x!=y)
                    index=(at-64)//size
                    raise AssertionError((name,'output byte',at,'case',index,rows[index] if 0<=index<count else 'guard',
                        actual[max(0,at-8):at+8].hex(),expected[max(0,at-8):at+8].hex()))
                if not benchmark:
                    flags=guard+b''.join(struct.pack('<I',row[3][0])*(width if cooperative else 1)+
                        (b'' if cooperative else bytes([0xa5])*(4*(width-1))) for row in rows)+guard
                    assert gpu.fetch(status-64,len(flags))==flags,(name,'nonuniform or incorrect status')
            measured=[]
            if benchmark:
                start,end=gpu.event(),gpu.event()
                graph,executable=P(),P()
                gpu.begin_capture(gpu.stream,0)
                for _ in range(10):gpu.launch(function,args,threads)
                gpu.end_capture(gpu.stream,C.byref(graph))
                gpu.instantiate(C.byref(executable),graph,None,None,0)
                # Short kernels need sustained work before measuring steady-state
                # throughput; one ten-launch graph can finish before clocks settle.
                warmup_until=time.perf_counter()+0.05
                while time.perf_counter()<warmup_until:
                    gpu.launch_graph(executable,gpu.stream);gpu.sync()
                for _ in range(5):
                    gpu.record(start,gpu.stream)
                    gpu.launch_graph(executable,gpu.stream)
                    gpu.record(end,gpu.stream);gpu.wait_event(end)
                    elapsed=C.c_float();gpu.elapsed(C.byref(elapsed),start,end);measured.append(elapsed.value/10)
                gpu.destroy_event(start);gpu.destroy_event(end)
                gpu.destroy_executable(executable);gpu.destroy_graph(graph)
                assert gpu.fetch(out-64,len(expected))==expected,(name,'timed output')
            results.append(dict(backend=gpu.backend,kernel=name,count=count,
                operation=rows[0][2][0] if benchmark else 'mixed',passed=True,
                **(dict(milliseconds=statistics.median(measured),samples=measured) if benchmark else {})))
            print(json.dumps(results[-1]),flush=True)
            gpu.upload(P(out-64),C.c_char_p(guard+empty+guard),len(expected))
            gpu.upload(P(status-64),C.c_char_p(status_data),len(status_data))
        assert gpu.fetch(a-64,len(left))==left and gpu.fetch(b-64,len(right))==right
        assert gpu.fetch(p-64,len(parameters))==parameters
        scratch_after=gpu.fetch(scratch-64,len(scratch_data))
        assert scratch_after[:64]==guard and scratch_after[-64:]==guard
    finally:gpu.release()
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend',choices=('cuda','hip'));parser.add_argument('image',type=Path)
    parser.add_argument('--wave',type=int,choices=(32,64),default=32)
    parser.add_argument('--benchmark',action='store_true');parser.add_argument('--limbs',type=int,choices=(3,15,33))
    parser.add_argument('--probe',action='store_true',help='homogeneous correctness launch for native counter collection')
    parser.add_argument('--count',type=int,default=256);parser.add_argument('--operation',type=int,choices=range(4))
    parser.add_argument('--mode',choices=('scalar','grouped','cooperative'))
    parser.add_argument('--rescale-places',type=int,default=1,help='decimal digits removed by homogeneous rescale')
    args=parser.parse_args();assert args.count>0 and args.rescale_places>=0
    gpu=GPU(args.backend,args.image)
    probe=gpu.buffer(bytes(4));gpu.sync();gpu.launch(gpu.function('bigint_native_width'),[probe],1,1);gpu.sync()
    assert struct.unpack('<I',gpu.fetch(probe,4))[0]==args.wave,'native width mismatch';gpu.release()
    print(json.dumps(dict(image=str(args.image),sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),wave=args.wave,
        rescale_places=args.rescale_places,benchmark_warmup_min_ms=50 if args.benchmark else 0)),flush=True)
    for n in (args.limbs,) if args.limbs else (3,15,33):
        rows=cases(n)
        print(json.dumps(dict(limbs=n,cases=len(rows),fixture_sha256=hashlib.sha256(repr(rows).encode()).hexdigest())),flush=True)
        if not args.benchmark and not args.probe:check_batch(gpu,n,rows,args.wave,mode=args.mode)
        else:
            precision=len(str(1<<(32*n-1)))-1
            for op in (args.operation,) if args.operation is not None else range(4):
                a=((1<<(32*n-2))-12345,precision//2);b=((1<<(32*n-2))-54321,precision//2+9)
                parameter=(op,precision,0,0,a[1]-args.rescale_places)
                result=reference(n,64 if n==33 else 32,a,b,op,precision,0,a[1]-args.rescale_places)
                check_batch(gpu,n,[(a,b,parameter,result)]*args.count,args.wave,args.benchmark,args.mode)

if __name__=='__main__':main()
