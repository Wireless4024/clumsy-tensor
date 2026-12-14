// Native-artifact ALU GEMM validation and timing; shared host codecs.
#include "gemm-bench-types.hpp"
const Mode modes[]={
    {"f64_f64",Storage::F64,64,8,"clumsy_matmul_f64_f64"},
    {"f32_f32",Storage::F32,32,4,"clumsy_matmul_f32_f32"},
    {"bf16_f32",Storage::BF16,32,2,"clumsy_matmul_bf16_f32"},
    {"f16_f32",Storage::F16,32,2,"clumsy_matmul_f16_f32"},
    {"f16_f16",Storage::F16,16,2,"clumsy_matmul_f16_f16"},
    {"f8e4m3fn_f32",Storage::E4M3,32,1,"clumsy_matmul_f8e4m3fn_f32"},
    {"f8e4m3fn_f16",Storage::E4M3,16,1,"clumsy_matmul_f8e4m3fn_f16"},
    {"f8e5m2_f32",Storage::E5M2,32,1,"clumsy_matmul_f8e5m2_f32"},
    {"f8e5m2_f16",Storage::E5M2,16,1,"clumsy_matmul_f8e5m2_f16"},
};
const Mode comparisons[]={
    {"legacy_fragment",Storage::F32,32,4,"clumsy_gemm_simt_frag4_64_f32",64,false},
    {"legacy_direct",Storage::F32,32,4,"clumsy_gemm_alu_direct_a_s1_f32",128,false},
    {"reference_f32",Storage::F32,32,4,"clumsy_matmul_f32",0,false},
};
struct Shape {std::size_t m,n,k,batches=1;bool ta=false,tb=false,broadcast=false;unsigned pattern=0,grid_limit=0,input_offset=0;};

void run(const bench::Stream& stream,const bench::Module& module,const Mode& mode,Shape s,bool timing,bench::Options options,unsigned grid_cap) {
    const auto m=s.m,n=s.n,k=s.k,batches=s.batches;
    require(m>0 && n>0 && m<=16384 && n<=16384 && k<=65536,"shape out of harness bounds");
    const std::size_t acount=batches*m*k,bcount=(s.broadcast?1:batches)*k*n,count=batches*m*n;
    const unsigned bytes=mode.bytes;constexpr std::size_t guard=32;
    std::vector<unsigned char> a((acount+s.input_offset)*bytes),b((bcount+s.input_offset)*bytes),out(count*bytes+2*guard,0xa5);
    for(std::size_t i=0;i<acount;++i){
        const double x=s.pattern==1?1.:s.pattern==2?half_value(i%k?0x520b:0x2ff6):s.pattern==3?448.:
            s.pattern==4?std::ldexp(1.,-16):s.pattern==5?std::ldexp(1.,80):s.pattern==6?std::ldexp(1.,-133):double(int((i*17+3)%23)-11)/8.;
        encode(mode,x,a.data()+(i+s.input_offset)*bytes);
    }
    for(std::size_t i=0;i<bcount;++i){
        const double x=s.pattern==1?(i<k/2?1.:-1.):s.pattern==2?(i/n?half_value(0x00e9):1.):
            s.pattern==3?(i/n?-448.:448.):s.pattern==4?(i%2?-1.:1.):
            s.pattern==5?std::ldexp(1.,-64):s.pattern==6?std::ldexp(1.,100):double(int((i*13+5)%19)-9)/8.;
        encode(mode,x,b.data()+(i+s.input_offset)*bytes);
    }
    bench::Buffer<unsigned char> da(stream,a.size()),db(stream,b.size()),dc(stream,out.size());
    da.upload(a.data());db.upload(b.data());dc.upload(out.data());
    std::array<std::uint64_t,3> axes={batches,m*k,s.broadcast?0:k*n};
    bench::Buffer<std::uint64_t> metadata(stream,batches>1?3:0);if(batches>1)metadata.upload(axes.data());
    WideMatmulArgs args{reinterpret_cast<std::uint64_t>(da.get()+s.input_offset*bytes),reinterpret_cast<std::uint64_t>(db.get()+s.input_offset*bytes),
        reinterpret_cast<std::uint64_t>(dc.get()+guard),count,m,n,k,{s.ta?1:k,s.ta?m:1},
        {s.tb?1:n,s.tb?k:1},reinterpret_cast<std::uint64_t>(metadata.get()),batches>1?1u:0u};
    const bool row_b=args.rhs_strides[0]==n && args.rhs_strides[1]==1;
    const bool transposed_storage=mode.storage==Storage::F64 || mode.storage==Storage::BF16 ||
        mode.storage==Storage::E4M3 || mode.storage==Storage::E5M2 || mode.storage==Storage::F16;
    const bool transposed_tile=transposed_storage && m>=64 && n>=128
        && args.rhs_strides[0]==1 && args.rhs_strides[1]==k;
    const bool tiled=batches==1 && k>0 && mode.tile_n && args.lhs_strides[0]==k && args.lhs_strides[1]==1
        && (row_b || transposed_tile);
    const bool narrow_storage=mode.storage==Storage::BF16 || mode.storage==Storage::E4M3 || mode.storage==Storage::E5M2
        || (mode.storage==Storage::F16 && mode.acc==16);
    const bool small_storage=narrow_storage || (mode.storage==Storage::F16 && mode.acc==32);
    // Direct entry qualification includes tiny/scalar-copy jobs that the public
    // runtime's useful-work policy leaves on the ordinary entry.
    const bool small_tile=!tiled && small_storage && batches==1 && k>0
        && args.lhs_strides[0]==k && args.lhs_strides[1]==1
        && args.rhs_strides[0]==1 && args.rhs_strides[1]==k;
    const std::size_t work_blocks=small_tile?((m+7)/8)*((n+15)/16):
        tiled?((m+63)/64)*((n+mode.tile_n-1)/mode.tile_n):(count+255)/256;
    const std::size_t blocks=small_tile && !s.grid_limit?work_blocks:
        std::min(work_blocks,std::size_t(s.grid_limit?s.grid_limit:grid_cap));
    if(std::string(mode.name).find("legacy_")==0)require(tiled && m%64==0 && n%mode.tile_n==0 && k%16==0,"legacy tile needs aligned dimensions");
    const bool dedicated_bt=tiled && transposed_tile && narrow_storage;
    const std::string symbol=std::string(mode.symbol)+(small_tile?"_bt_small":dedicated_bt?"_bt":"");
    const auto function=module.function(symbol.c_str());void* params[]={&args};
    const unsigned shared_bytes=small_tile?16*(8+16/bytes+16)*bytes:
        tiled && mode.launch_shared?(64*(16+(bytes<4?4/bytes:1))+16*mode.tile_n)*bytes:0;
    const unsigned threads=small_tile?32:256;
    const auto enqueue=[&]{module.launch(function,{{unsigned(blocks),1,1},{threads,1,1},shared_bytes},params);};
    std::vector<std::size_t> indices;
    if(count<=16384){indices.resize(count);std::iota(indices.begin(),indices.end(),0);}
    else {indices={0,n-1,(m-1)*n,count-1,count/2};for(std::size_t i=0;i<64;++i)indices.push_back((i*104729+17)%count);}
    std::vector<unsigned char> expected(indices.size()*bytes);
    for(std::size_t j=0;j<indices.size();++j){
        const auto index=indices[j],batch=index/(m*n),row=(index/n)%m,col=index%n;double sum=0;
        for(std::size_t p=0;p<k;++p){
            const auto ai=batch*m*k+row*args.lhs_strides[0]+p*args.lhs_strides[1];
            const auto bi=(s.broadcast?0:batch*k*n)+p*args.rhs_strides[0]+col*args.rhs_strides[1];
            sum=madd(mode,decode(mode,a.data()+(ai+s.input_offset)*bytes),decode(mode,b.data()+(bi+s.input_offset)*bytes),sum);
        }
        encode(mode,sum,expected.data()+j*bytes);
    }
    const auto validate=[&]{
        dc.download(out.data());
        require(std::all_of(out.begin(),out.begin()+guard,[](unsigned char x){return x==0xa5;}) &&
            std::all_of(out.end()-guard,out.end(),[](unsigned char x){return x==0xa5;}),"output guard overwritten");
        for(std::size_t j=0;j<indices.size();++j){
            const auto actual=out.data()+guard+indices[j]*bytes,want=expected.data()+j*bytes;
            if(std::memcmp(actual,want,bytes)!=0 && !(std::isnan(decode(mode,actual))&&std::isnan(decode(mode,want)))){
                std::cerr<<"MISMATCH mode="<<mode.name<<" index="<<indices[j]<<" actual="<<decode(mode,actual)<<" expected="<<decode(mode,want)<<"\n";
                throw std::runtime_error("mode-specific numerical validation failed");
            }
        }
    };
    enqueue();validate();
    std::cout<<"VALID backend="<<bench::backend<<" mode="<<mode.name<<" m="<<m<<" n="<<n<<" k="<<k<<" batches="<<batches
        <<" ta="<<s.ta<<" tb="<<s.tb<<" input_offset="<<s.input_offset<<" pattern="<<s.pattern<<" grid="<<blocks<<" block="<<threads<<" dynamic_shared="<<shared_bytes<<" kernel="<<symbol<<" comparisons="<<indices.size()<<" guards=true\n";
    if(timing){
        // Estimate a bounded warmup long enough for clocks to leave the idle state.
        // Both the pilot and settling launches stay outside the reported samples.
        const auto pilot=bench::measure(stream,enqueue,{options.warmup,1,options.launches});
        options.warmup=std::max(options.warmup,unsigned(std::min(10000.,std::ceil(100000./pilot.median_us))));
        std::cout<<"WARMUP mode="<<mode.name<<" launches="<<options.warmup<<" pilot_us="<<pilot.median_us<<" target_us=100000\n";
        for(unsigned i=0;i<options.warmup;++i)enqueue();
        stream.synchronize();options.warmup=0;
#if !defined(GPU_BENCH_HIP)
        bench::check(cudaProfilerStart());
#endif
        const auto time=bench::measure(stream,enqueue,options);
#if !defined(GPU_BENCH_HIP)
        bench::check(cudaProfilerStop());
#endif
        validate();
        std::cout<<std::setprecision(9)<<"RESULT backend="<<bench::backend<<" mode="<<mode.name<<" m="<<m<<" n="<<n<<" k="<<k
            <<" median_us="<<time.median_us<<" q25_us="<<time.q25_us<<" q75_us="<<time.q75_us
            <<" tflops="<<time.tflops(2.*m*n*k*batches)<<" grid="<<blocks<<" dynamic_shared="<<shared_bytes<<" kernel="<<symbol<<"\n";
    }
}
int main(int argc,char** argv) {
    try {
        require(argc>=3,"usage: benchmark-alu-gemm IMAGE MODE|all [M N K [DEVICE [SAMPLES [LAUNCHES]]]]; omit shape for validation suite");
        const bool timing=argc>=6;const int device=argc>=7?std::stoi(argv[6]):0;
        bench::Stream stream(device);bench::Module module(stream,argv[1]);
#if defined(GPU_BENCH_HIP)
        hipDeviceProp_t props{};bench::check(hipGetDeviceProperties(&props,device));
#else
        cudaDeviceProp props{};bench::check(cudaGetDeviceProperties(&props,device));
#endif
        std::cout<<"DEVICE backend="<<bench::backend<<" ordinal="<<device<<" name="<<props.name<<" image="<<argv[1]<<"\n";
        std::vector<Mode> selected;const std::string name=argv[2];
        for(const auto& mode:modes)if(name=="all" || name==mode.name)selected.push_back(mode);
        for(const auto& mode:comparisons)if(name==mode.name)selected.push_back(mode);
        require(!selected.empty(),"unknown mode");
        const bench::Options options{3,argc>=8?unsigned(std::stoul(argv[7])):9,argc>=9?unsigned(std::stoul(argv[8])):10};
        const unsigned grid_cap=unsigned(props.multiProcessorCount)*4;
        require(grid_cap>0,"device reports no compute units");
        for(const auto& mode:selected){
            if(timing)run(stream,module,mode,{std::stoul(argv[3]),std::stoul(argv[4]),std::stoul(argv[5])},true,options,grid_cap);
            else for(const auto s:{Shape{3,5,7},Shape{64,128,16},Shape{65,131,17},Shape{2,3,0},Shape{3,5,7,1,true},
                Shape{3,5,7,1,false,true},Shape{64,128,16,1,false,true},Shape{3,5,7,2,false,true,true},Shape{1,1,8192,1,false,false,false,1},
                Shape{3,1,7},Shape{3,2,7},Shape{65,131,17,1,false,false,false,0,1},
                Shape{1,3,2,1,false,false,false,2},Shape{1,3,2,1,false,false,false,3},
                Shape{1,2,1,1,false,false,false,4},Shape{1,2,1,1,false,false,false,5},Shape{1,2,1,1,false,false,false,6},
                Shape{65,132,20},Shape{65,132,20,1,false,false,false,0,1,1},Shape{3,132,17},
                Shape{65,131,17,1,false,true},Shape{65,132,20,1,false,true},
                Shape{65,132,20,1,false,true,false,0,1,1},Shape{9,65,17,1,false,true},
                Shape{42,131,64,1,false,true,false,0,1,4},Shape{64,64,20,1,false,true}})
                run(stream,module,mode,s,false,options,grid_cap);
        }
        std::cout<<"ALU_GEMM_PASS backend="<<bench::backend<<" modes="<<selected.size()<<"\n";
    }catch(const std::exception& e){std::cerr<<"ALU_GEMM_FAILED: "<<e.what()<<"\n";return 1;}
}
