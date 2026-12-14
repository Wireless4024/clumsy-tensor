// Strict FP32-storage/FP32-accumulator ALU baseline. No Tensor Core fallback.
// Build: nvcc -std=c++17 -O3 tools/benchmark-cublaslt-alu.cpp -lcublasLt -lcuda -o BENCH
#include "gpu-bench.hpp"
#include <cublasLt.h>
#include <cuda_profiler_api.h>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
namespace bench=gpu_bench;

void require(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
void lt_check(cublasStatus_t status) {
    if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLASLt status "+std::to_string(int(status)));
}
struct Lt {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t a{},b{},c{};
    cublasLtMatmulPreference_t preference{};
    Lt() {lt_check(cublasLtCreate(&handle));}
    ~Lt() {
        if(preference)cublasLtMatmulPreferenceDestroy(preference);
        if(a)cublasLtMatrixLayoutDestroy(a);
        if(b)cublasLtMatrixLayoutDestroy(b);
        if(c)cublasLtMatrixLayoutDestroy(c);
        if(operation)cublasLtMatmulDescDestroy(operation);
        cublasLtDestroy(handle);
    }
    Lt(const Lt&)=delete;
    Lt& operator=(const Lt&)=delete;
};
void layout(cublasLtMatrixLayout_t* result,std::size_t rows,std::size_t cols) {
    lt_check(cublasLtMatrixLayoutCreate(result,CUDA_R_32F,rows,cols,cols));
    const auto order=CUBLASLT_ORDER_ROW;
    lt_check(cublasLtMatrixLayoutSetAttribute(*result,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof order));
}
int config(const cublasLtMatmulAlgo_t& algo,cublasLtMatmulAlgoConfigAttributes_t attribute) {
    int result=0;std::size_t written=0;
    lt_check(cublasLtMatmulAlgoConfigGetAttribute(&algo,attribute,&result,sizeof result,&written));
    require(written==sizeof result,"cuBLASLt configuration size mismatch");return result;
}

int main(int argc,char** argv) {
    try {
        require(argc>=4 && argc<=9,"usage: benchmark-cublaslt-alu M N K [DEVICE [WORKSPACE_MIB [SAMPLES [LAUNCHES [HEURISTIC_INDEX]]]]]");
        const std::size_t m=std::stoull(argv[1]),n=std::stoull(argv[2]),k=std::stoull(argv[3]);
        require(m>0 && n>0 && k>0 && m<=16384 && n<=16384 && k<=65536,"shape out of harness bounds");
        const int device=argc>=5?std::stoi(argv[4]):0;
        const std::size_t workspace_mib=argc>=6?std::stoull(argv[5]):0;
        require(workspace_mib<=128,"workspace budget exceeds 128 MiB");
        const std::size_t workspace_bytes=workspace_mib<<20;
        const bench::Options options{3,argc>=7?unsigned(std::stoul(argv[6])):9,argc>=8?unsigned(std::stoul(argv[7])):10};
        const int requested=argc>=9?std::stoi(argv[8]):-1;
        require(requested>=-1 && requested<64,"heuristic index out of range");
        bench::Stream stream(device);Lt lt;
        cudaDeviceProp props{};bench::check(cudaGetDeviceProperties(&props,device));
        std::cout<<"DEVICE backend=CUDA ordinal="<<device<<" name="<<props.name<<" cublaslt_version="<<cublasLtGetVersion()<<"\n";
        lt_check(cublasLtMatmulDescCreate(&lt.operation,CUBLAS_COMPUTE_32F_PEDANTIC,CUDA_R_32F));
        layout(&lt.a,m,k);layout(&lt.b,k,n);layout(&lt.c,m,n);
        lt_check(cublasLtMatmulPreferenceCreate(&lt.preference));
        lt_check(cublasLtMatmulPreferenceSetAttribute(lt.preference,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_bytes,sizeof workspace_bytes));
        const std::uint64_t allowed=~std::uint64_t(CUBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK);
        lt_check(cublasLtMatmulPreferenceSetAttribute(lt.preference,CUBLASLT_MATMUL_PREF_IMPL_MASK,&allowed,sizeof allowed));
        // Same 32-byte output guard/alignment as benchmark-alu-gemm; inputs are cudaMalloc-aligned.
        const std::uint32_t output_alignment=32;
        for(const auto attribute:{CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
            lt_check(cublasLtMatmulPreferenceSetAttribute(lt.preference,attribute,&output_alignment,sizeof output_alignment));
        constexpr std::size_t guard=8;constexpr float sentinel=1234567.f;
        std::vector<float> a(m*k),b(k*n),out(m*n+2*guard,sentinel);
        for(std::size_t i=0;i<a.size();++i)a[i]=float(int((i*17+3)%23)-11)/8.f;
        for(std::size_t i=0;i<b.size();++i)b[i]=float(int((i*13+5)%19)-9)/8.f;
        bench::Buffer<float> da(stream,a.size()),db(stream,b.size()),dc(stream,out.size());
        bench::Buffer<unsigned char> workspace(stream,workspace_bytes);
        da.upload(a.data());db.upload(b.data());dc.upload(out.data());
        std::vector<std::size_t> indices;
        if(m*n<=8192){indices.resize(m*n);std::iota(indices.begin(),indices.end(),0);}
        else {indices={0,n-1,(m-1)*n,m*n-1,m*n/2};for(std::size_t i=0;i<64;++i)indices.push_back((i*104729+17)%(m*n));}
        // Products have denominator 64. K*11*9 < 2^24, so every subset sum is
        // exactly representable in FP32: the gate permits different K associations.
        std::vector<float> expected;
        for(const auto index:indices){
            const auto row=index/n,col=index%n;std::int64_t numerator=0;
            for(std::size_t p=0;p<k;++p)numerator+=std::int64_t(a[row*k+p]*8)*std::int64_t(b[p*n+col]*8);
            expected.push_back(float(numerator)/64.f);
        }
        const auto reset_output=[&]{
            std::fill(out.begin(),out.end(),sentinel);dc.upload(out.data());
        };
        const auto validate=[&]{
            dc.download(out.data());
            require(std::all_of(out.begin(),out.begin()+guard,[](float x){return x==sentinel;}) &&
                std::all_of(out.end()-guard,out.end(),[](float x){return x==sentinel;}),"output guard overwritten");
            for(std::size_t j=0;j<indices.size();++j)if(out[guard+indices[j]]!=expected[j]){
                std::cerr<<"MISMATCH index="<<indices[j]<<" actual="<<out[guard+indices[j]]<<" expected="<<expected[j]<<"\n";
                throw std::runtime_error("exact dyadic validation failed");
            }
        };
        cublasLtMatmulHeuristicResult_t candidates[64]{};int count=0;
        lt_check(cublasLtMatmulAlgoGetHeuristic(lt.handle,lt.operation,lt.a,lt.b,lt.c,lt.c,lt.preference,64,candidates,&count));
        const float alpha=1,beta=0;
        const auto enqueue=[&](int i){
            lt_check(cublasLtMatmul(lt.handle,lt.operation,&alpha,da.get(),lt.a,db.get(),lt.b,&beta,
                dc.get()+guard,lt.c,dc.get()+guard,lt.c,&candidates[i].algo,workspace.get(),workspace_bytes,stream.get()));
        };
        int selected=-1,eligible=0;double best=std::numeric_limits<double>::infinity();
        std::uint64_t selected_flags=0;
        for(int i=0;i<count;++i){
            if(requested>=0 && requested!=i)continue;
            if(candidates[i].state!=CUBLAS_STATUS_SUCCESS)continue;
            std::uint64_t flags=0;std::size_t written=0;
            lt_check(cublasLtMatmulAlgoCapGetAttribute(&candidates[i].algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof flags,&written));
            require(written==sizeof flags,"cuBLASLt implementation flags unavailable");
            if((flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_TYPE_MASK)!=CUBLASLT_NUMERICAL_IMPL_FLAGS_FMA ||
                (flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK)!=CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F ||
                (flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_INPUT_TYPE_MASK)!=CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_32F)continue;
            cublasLtMatmulHeuristicResult_t checked{};
            const auto status=cublasLtMatmulAlgoCheck(lt.handle,lt.operation,lt.a,lt.b,lt.c,lt.c,&candidates[i].algo,&checked);
            if(status!=CUBLAS_STATUS_SUCCESS || checked.state!=CUBLAS_STATUS_SUCCESS || checked.workspaceSize>workspace_bytes)continue;
            ++eligible;reset_output();enqueue(i);validate();
            const auto trial=bench::measure(stream,[&]{enqueue(i);},bench::Options{1,3,5});validate();
            std::cout<<"CANDIDATE index="<<i<<" id="<<config(candidates[i].algo,CUBLASLT_ALGO_CONFIG_ID)
                <<" flags=0x"<<std::hex<<flags<<std::dec<<" workspace="<<checked.workspaceSize<<" median_us="<<trial.median_us<<"\n";
            if(trial.median_us<best){best=trial.median_us;selected=i;selected_flags=flags;}
        }
        require(selected>=0,"no verified FP32 FMA candidate for this configuration");
        const auto& algo=candidates[selected].algo;
        std::cout<<"SELECTED index="<<selected<<" eligible="<<eligible<<" returned="<<count
            <<" id="<<config(algo,CUBLASLT_ALGO_CONFIG_ID)<<" tile="<<config(algo,CUBLASLT_ALGO_CONFIG_TILE_ID)
            <<" stages="<<config(algo,CUBLASLT_ALGO_CONFIG_STAGES_ID)<<" split_k="<<config(algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)
            <<" swizzle="<<config(algo,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING)<<" custom="<<config(algo,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION)
            <<" reduction="<<config(algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)<<" flags=0x"<<std::hex<<selected_flags<<std::dec
            <<" workspace_required="<<candidates[selected].workspaceSize<<" workspace_budget="<<workspace_bytes
            <<" compute=CUBLAS_COMPUTE_32F_PEDANTIC comparisons="<<indices.size()<<" exact_dyadic=true guards=true\n";
        // ncu --profile-from-start off captures only the selected algorithm, after tuning.
        reset_output();
        bench::check(cudaProfilerStart());
        enqueue(selected);validate();
        const auto time=bench::measure(stream,[&]{enqueue(selected);},options);
        bench::check(cudaProfilerStop());validate();
        std::cout<<std::setprecision(9)<<"RESULT backend=CUDA mode=cublaslt_f32_f32_alu m="<<m<<" n="<<n<<" k="<<k
            <<" median_us="<<time.median_us<<" q25_us="<<time.q25_us<<" q75_us="<<time.q75_us
            <<" tflops="<<time.tflops(2.*m*n*k)<<"\nCUBLASLT_ALU_PASS\n";
    }catch(const std::exception& e){std::cerr<<"CUBLASLT_ALU_FAILED: "<<e.what()<<"\n";return 1;}
}
