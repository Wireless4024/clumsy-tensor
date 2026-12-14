// Matched native-artifact/cuBLASLt MMA timing. No dtype substitution for a baseline.
#include "gemm-bench-types.hpp"
#include <cublasLt.h>
#include <sstream>

const Mode modes[]={
    {"tf32_f32",Storage::F32,32,4,"tf32_f32"},
    {"f16_f32",Storage::F16,32,2,"f16_f32"},
    {"f16_f16",Storage::F16,16,2,"f16_f16"},
    {"bf16_f32",Storage::BF16,32,2,"bf16_f32"},
    {"f8e4m3fn_f32",Storage::E4M3,32,1,"f8e4m3fn_f32"},
    {"f8e4m3fn_f16",Storage::E4M3,16,1,"f8e4m3fn_f16"},
    {"f8e5m2_f32",Storage::E5M2,32,1,"f8e5m2_f32"},
    {"f8e5m2_f16",Storage::E5M2,16,1,"f8e5m2_f16"},
};
unsigned hash(unsigned x) {x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
void lt_check(cublasStatus_t s) {if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLASLt status="+std::to_string(s));}
cudaDataType_t storage_type(Storage s) {
    switch(s){case Storage::F32:return CUDA_R_32F;case Storage::F16:return CUDA_R_16F;
        case Storage::BF16:return CUDA_R_16BF;case Storage::E4M3:return CUDA_R_8F_E4M3;
        case Storage::E5M2:return CUDA_R_8F_E5M2;default:throw std::runtime_error("unsupported storage");}
}
struct Lt {
    cublasLtHandle_t handle{};cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{},b{},c{},d{};cublasLtMatmulPreference_t pref{};
    Lt(){lt_check(cublasLtCreate(&handle));}
    ~Lt(){if(pref)cublasLtMatmulPreferenceDestroy(pref);if(op)cublasLtMatmulDescDestroy(op);
        for(auto x:{a,b,c,d})if(x)cublasLtMatrixLayoutDestroy(x);cublasLtDestroy(handle);}
};
int config(const cublasLtMatmulAlgo_t& algo,cublasLtMatmulAlgoConfigAttributes_t attr) {
    int value=0;std::size_t size=0;lt_check(cublasLtMatmulAlgoConfigGetAttribute(&algo,attr,&value,sizeof value,&size));
    require(size==sizeof value,"algorithm config size");return value;
}
template<class Enqueue> bench::Timing measure(const bench::Stream& stream,Enqueue&& enqueue,bench::Options options,bool profile) {
    const auto pilot=bench::measure(stream,enqueue,{3,1,5});
    const auto settle=unsigned(std::min(10000.,std::ceil(100000./pilot.median_us)));
    for(unsigned i=0;i<settle;++i)enqueue();stream.synchronize();
    if(profile)bench::check(cudaProfilerStart());
    const auto result=bench::measure(stream,enqueue,options);
    if(profile)bench::check(cudaProfilerStop());
    return result;
}
void result(const char* implementation,const Mode& mode,std::size_t m,std::size_t n,std::size_t k,const bench::Timing& t) {
    std::cout<<std::setprecision(9)<<"RESULT impl="<<implementation<<" mode="<<mode.name
        <<" m="<<m<<" n="<<n<<" k="<<k<<" median_us="<<t.median_us<<" q25_us="<<t.q25_us
        <<" q75_us="<<t.q75_us<<" tflops="<<t.tflops(2.*m*n*k)<<"\n";
}
void run(const bench::Stream& stream,const bench::Module& module,const Mode& mode,
    std::size_t m,std::size_t n,std::size_t k,int requested_tile,bool bt,unsigned grid,
    bool vendor,bench::Options options,int profile,unsigned sm_count) {
    const auto bytes=mode.bytes;constexpr std::size_t guard=32;
    require(m && n && k && m<=16384 && n<=16384 && k<=65536,"invalid dimensions");
    std::vector<unsigned char> a(m*k*bytes),b(n*k*bytes),out(m*n*bytes+2*guard,0xa5);
    std::vector<double> av(m*k),bv(n*k);
    for(std::size_t i=0;i<av.size();++i){encode(mode,double(int(hash(unsigned(i)+17)%5)-2)/8.,a.data()+i*bytes);av[i]=decode(mode,a.data()+i*bytes);}
    for(std::size_t i=0;i<bv.size();++i){encode(mode,double(int(hash(unsigned(i)+731)%7)-3)/8.,b.data()+i*bytes);bv[i]=decode(mode,b.data()+i*bytes);}
    bench::Buffer<unsigned char> da(stream,a.size()),db(stream,b.size()),dc(stream,out.size());
    da.upload(a.data());db.upload(b.data());
    std::vector<std::size_t> indices;
    if(m*n<=8192){indices.resize(m*n);std::iota(indices.begin(),indices.end(),0);}
    else {indices={0,n-1,(m-1)*n,m*n-1,m*n/2};for(std::size_t i=0;i<128;++i)indices.push_back(hash(unsigned(i)+37)%(m*n));}
    std::vector<unsigned char> expected(indices.size()*bytes);
    for(std::size_t i=0;i<indices.size();++i){
        const auto row=indices[i]/n,col=indices[i]%n;double sum=0;
        for(std::size_t p=0;p<k;++p)sum+=av[row*k+p]*bv[bt?col*k+p:p*n+col];
        encode(mode,sum,expected.data()+i*bytes);
    }
    const auto reset=[&]{std::fill(out.begin(),out.end(),0xa5);dc.upload(out.data());};
    const auto validate=[&]{
        dc.download(out.data());
        require(std::all_of(out.begin(),out.begin()+guard,[](auto x){return x==0xa5;}) &&
            std::all_of(out.end()-guard,out.end(),[](auto x){return x==0xa5;}),"output guard overwritten");
        for(std::size_t i=0;i<indices.size();++i){
            const double got=decode(mode,out.data()+guard+indices[i]*bytes),want=decode(mode,expected.data()+i*bytes);
            if(got!=want){std::cerr<<"MISMATCH mode="<<mode.name<<" at="<<indices[i]<<" actual="<<got<<" expected="<<want<<"\n";
                throw std::runtime_error("exact bounded dyadic oracle failed");}
        }
    };
    WideMatmulArgs args{reinterpret_cast<std::uint64_t>(da.get()),reinterpret_cast<std::uint64_t>(db.get()),
        reinterpret_cast<std::uint64_t>(dc.get()+guard),m*n,m,n,k,{k,1},{bt?1:n,bt?k:1},0,0};
    void* params[]={&args};
    const char* names[]={"compact","wide","large","deep"};
    unsigned native_count=0;
    for(int tile=0;tile<4;++tile){
        if(requested_tile>=0 && tile!=requested_tile)continue;
        const unsigned bm=tile==2?128:64,bn=tile==0?64:128,bk=(tile==3?128:64)/bytes;
        if(m%bm || n%bn || k%bk){std::cout<<"SKIP tile="<<names[tile]<<" reason=incomplete_tile\n";continue;}
        const unsigned blocks=grid?grid:unsigned(std::min(m/bm*(n/bn),std::size_t(sm_count)*4));
        const unsigned shared=(bm+bn)*bk*bytes*3;
        const std::string symbol=std::string("clumsy_matmul_mma_")+mode.symbol+"_"+names[tile];
        const auto fn=module.function(symbol.c_str());
        bench::check(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,int(shared)));
        int registers=0,local=0;bench::check(cuFuncGetAttribute(&registers,CU_FUNC_ATTRIBUTE_NUM_REGS,fn));
        bench::check(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,fn));
        const auto enqueue=[&]{module.launch(fn,{{blocks,1,1},{128,1,1},shared},params);};
        reset();enqueue();validate();++native_count;
        std::cout<<"NATIVE kernel="<<symbol<<" bt="<<bt<<" grid="<<blocks<<" shared="<<shared
            <<" registers="<<registers<<" local_bytes="<<local<<" comparisons="<<indices.size()<<" guards=true\n";
        if(options.samples){const auto t=measure(stream,enqueue,options,profile==1);validate();result(names[tile],mode,m,n,k,t);}
    }
    require(native_count!=0,"no native tile accepted the requested shape");
    if(!vendor)return;
    const bool fp8=bytes==1;
    if(mode.storage==Storage::E5M2 || (fp8 && mode.acc==16) || (fp8 && !bt)){
        std::cout<<"VENDOR_UNAVAILABLE mode="<<mode.name<<" reason=no_matching_documented_cublaslt_mode\n";return;
    }
    Lt lt;const auto dtype=storage_type(mode.storage);
    const auto compute=mode.storage==Storage::F32?CUBLAS_COMPUTE_32F_FAST_TF32:mode.acc==16?CUBLAS_COMPUTE_16F:CUBLAS_COMPUTE_32F;
    const auto scale_type=mode.acc==16?CUDA_R_16F:CUDA_R_32F;
    lt_check(cublasLtMatmulDescCreate(&lt.op,compute,scale_type));
    const auto transa=bt?CUBLAS_OP_T:CUBLAS_OP_N;
    lt_check(cublasLtMatmulDescSetAttribute(lt.op,CUBLASLT_MATMUL_DESC_TRANSA,&transa,sizeof transa));
    // Compute C^T=B^T*A^T using the identical row-major allocation, no copies.
    lt_check(cublasLtMatrixLayoutCreate(&lt.a,dtype,bt?k:n,bt?n:k,bt?k:n));
    lt_check(cublasLtMatrixLayoutCreate(&lt.b,dtype,k,m,k));
    lt_check(cublasLtMatrixLayoutCreate(&lt.c,fp8?CUDA_R_16F:dtype,n,m,n));
    lt_check(cublasLtMatrixLayoutCreate(&lt.d,dtype,n,m,n));
    bench::Buffer<float> scales(stream,1);const float one=1;scales.upload(&one);
    bench::Buffer<unsigned char> c_input(stream,fp8?m*n*2:0);
    if(fp8){
        std::vector<unsigned char> zeros(m*n*2,0);c_input.upload(zeros.data());
        const float* scale=scales.get();
        for(auto attr:{CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,CUBLASLT_MATMUL_DESC_D_SCALE_POINTER})
            lt_check(cublasLtMatmulDescSetAttribute(lt.op,attr,&scale,sizeof scale));
        const std::int8_t fast_accum=1;
        lt_check(cublasLtMatmulDescSetAttribute(lt.op,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast_accum,sizeof fast_accum));
    }
    lt_check(cublasLtMatmulPreferenceCreate(&lt.pref));
    const std::size_t budget=32u<<20;bench::Buffer<unsigned char> workspace(stream,budget);
    lt_check(cublasLtMatmulPreferenceSetAttribute(lt.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&budget,sizeof budget));
    const std::uint64_t accumulator=mode.acc==16?CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_16F:CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F;
    const std::uint64_t input=mode.storage==Storage::F32?CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32:
        mode.storage==Storage::BF16?CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF:
        mode.storage==Storage::F16?CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F:
        CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3;
    // Query all implementation flags, then verify them explicitly. A preference
    // mask is not evidence of the selected instruction or accumulator.
    const std::uint32_t alignment=32;
    for(auto attr:{CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
        lt_check(cublasLtMatmulPreferenceSetAttribute(lt.pref,attr,&alignment,sizeof alignment));
    cublasLtMatmulHeuristicResult_t candidates[64]{};int count=0;
    const auto status=cublasLtMatmulAlgoGetHeuristic(lt.handle,lt.op,lt.a,lt.b,lt.c,lt.d,lt.pref,64,candidates,&count);
    if(status==CUBLAS_STATUS_NOT_SUPPORTED){std::cout<<"VENDOR_UNAVAILABLE mode="<<mode.name<<" reason=library_not_supported\n";return;}
    lt_check(status);
    const float alpha32=1,beta32=0;const std::uint16_t alpha16=half_bits(1),beta16=0;
    const void* alpha=mode.acc==16?static_cast<const void*>(&alpha16):&alpha32;
    const void* beta=mode.acc==16?static_cast<const void*>(&beta16):&beta32;
    const auto enqueue=[&](int i){lt_check(cublasLtMatmul(lt.handle,lt.op,alpha,db.get(),lt.a,da.get(),lt.b,beta,
        fp8?c_input.get():dc.get()+guard,lt.c,dc.get()+guard,lt.d,&candidates[i].algo,workspace.get(),budget,stream.get()));};
    int selected=-1,eligible=0;double best=INFINITY;std::uint64_t selected_flags=0;
    for(int i=0;i<count;++i){
        if(candidates[i].state!=CUBLAS_STATUS_SUCCESS)continue;
        std::uint64_t flags=0;std::size_t written=0;
        lt_check(cublasLtMatmulAlgoCapGetAttribute(&candidates[i].algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof flags,&written));
        require(written==sizeof flags,"missing numerical flags");
        std::cout<<"VENDOR_FLAGS mode="<<mode.name<<" index="<<i<<" flags=0x"<<std::hex<<flags<<std::dec<<"\n";
        // Lt 13.6 reports FMA with no input-format bits for its FP8 QMMA
        // candidates. Keep this observed exception narrow; verify its selected
        // native SASS separately before treating the result as a tensor baseline.
        const bool fp8_metadata_quirk=fp8 && cublasLtGetVersion()==130600 && flags==0x201;
        if((!fp8_metadata_quirk && ((flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_TYPE_MASK)!=CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA ||
            (flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_INPUT_TYPE_MASK)!=input)) ||
            (flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK)!=accumulator ||
            config(candidates[i].algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)>1)continue;
        cublasLtMatmulHeuristicResult_t check{};
        const auto valid=cublasLtMatmulAlgoCheck(lt.handle,lt.op,lt.a,lt.b,lt.c,lt.d,&candidates[i].algo,&check);
        if(valid!=CUBLAS_STATUS_SUCCESS || check.state!=CUBLAS_STATUS_SUCCESS || check.workspaceSize>budget)continue;
        reset();enqueue(i);validate();++eligible;
        const auto t=bench::measure(stream,[&]{enqueue(i);},{1,3,5});validate();
        std::cout<<"CANDIDATE mode="<<mode.name<<" index="<<i<<" flags=0x"<<std::hex<<flags<<std::dec<<" median_us="<<t.median_us<<"\n";
        if(t.median_us<best){best=t.median_us;selected=i;selected_flags=flags;}
    }
    if(selected<0){std::cout<<"VENDOR_UNAVAILABLE mode="<<mode.name<<" reason=no_verified_matching_accumulator returned="<<count<<"\n";return;}
    const auto& algo=candidates[selected].algo;
    std::cout<<"VENDOR_SELECTED mode="<<mode.name<<" index="<<selected<<" eligible="<<eligible
        <<" id="<<config(algo,CUBLASLT_ALGO_CONFIG_ID)<<" tile="<<config(algo,CUBLASLT_ALGO_CONFIG_TILE_ID)
        <<" stages="<<config(algo,CUBLASLT_ALGO_CONFIG_STAGES_ID)<<" split_k="<<config(algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)
        <<" flags=0x"<<std::hex<<selected_flags<<std::dec<<" compute="<<int(compute)<<" accumulator_bits="<<mode.acc
        <<" workspace_budget="<<budget<<" workspace_required="<<candidates[selected].workspaceSize<<" fast_accum="<<fp8<<"\n";
    reset();enqueue(selected);validate();
    if(options.samples){const auto t=measure(stream,[&]{enqueue(selected);},options,profile==2);validate();result("cublaslt",mode,m,n,k,t);}
}
int main(int argc,char** argv) {
    try {
        require(argc>=6,"usage: IMAGE MODE|all M N K [TILE(-1=all) [BT [GRID(0=default) [VENDOR [SAMPLES [LAUNCHES [PROFILE]]]]]]]");
        const auto m=std::stoull(argv[3]),n=std::stoull(argv[4]),k=std::stoull(argv[5]);
        const int tile=argc>6?std::stoi(argv[6]):-1;const bool bt=argc>7?std::stoi(argv[7])!=0:true;
        const unsigned grid=argc>8?unsigned(std::stoul(argv[8])):0;const bool vendor=argc>9?std::stoi(argv[9])!=0:true;
        const bench::Options options{3,argc>10?unsigned(std::stoul(argv[10])):7,argc>11?unsigned(std::stoul(argv[11])):10};
        const int profile=argc>12?std::stoi(argv[12]):0;
        require(tile>=-1 && tile<4,"invalid tile");
        bench::Stream stream;bench::Module module(stream,argv[1]);cudaDeviceProp props{};bench::check(cudaGetDeviceProperties(&props,0));
        std::cout<<"DEVICE name="<<props.name<<" sm="<<props.major<<props.minor<<" cublaslt_version="<<cublasLtGetVersion()<<"\n";
        unsigned count=0;
        for(const auto& mode:modes)if(std::string(argv[2])=="all" || std::string(argv[2])==mode.name){
            run(stream,module,mode,m,n,k,tile,bt,grid,vendor,options,profile,props.multiProcessorCount);++count;
        }
        require(count!=0,"unknown mode");std::cout<<"MMA_GEMM_PASS modes="<<count<<"\n";
    }catch(const std::exception& e){std::cerr<<"MMA_GEMM_FAILED: "<<e.what()<<"\n";return 1;}
}
