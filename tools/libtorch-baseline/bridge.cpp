// Suite discovery and execution belong to ATen; the host owns bytes and records.
#include <ATen/Functions.h>
#include <ATen/Parallel.h>
#include <ATen/Version.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/version.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Only plain descriptors and borrowed byte spans cross this synchronous ABI.
struct Layout { const int64_t* shape; const int64_t* strides; size_t rank; int64_t offset; const char* dtype; };
struct Parameter { const char* name; double value; };
struct Asset { const char* name; size_t bytes; };
struct Source {
    const char* status; const char* recipe; const char* dtype; const char* contract; const char* format;
    const Layout* inputs; size_t input_count;
    const int64_t* output_shape; size_t output_rank;
    const Asset* assets; size_t asset_count;
    const char* output_dtype; const Parameter* parameters; size_t parameter_count;
};
struct Binding { const char* asset; const char* hash; };
struct Recipe { const char* recipe; const char* reference_recipe; const char* contract; const Binding* inputs; size_t input_count; };
struct Buffer { const char* asset; const char* hash; size_t offset; size_t bytes; };
struct Candidate {
    const Recipe* recipe; const char* reason;
    const Buffer* buffers; size_t buffer_count;
    size_t workspace_bytes; size_t allocation_bytes;
};
struct Protocol { size_t warmup,repetitions,samples; };
struct Result {
    const char* error;
    const void* output; size_t output_bytes;
    size_t checked,mismatches;
    const double* samples; size_t sample_count;
    double median_us,min_us,max_us;
};
using Load=int (*)(void*,size_t,void*,size_t);
using Save=int (*)(void*,size_t,const Result*);
struct Info {
    char name[256],uuid[48],torch_version[32];
    int ordinal,driver,runtime,major,minor;
    uint64_t total_memory;
};

namespace {
thread_local std::string last_error;
template<typename F> int attempt(F&& body) noexcept {
    try { body(); return 0; }
    catch (const std::exception& error) { last_error=error.what(); return 1; }
    catch (...) { last_error="unknown C++ exception"; return 1; }
}
void check(cudaError_t status) { TORCH_CHECK(status==cudaSuccess,cudaGetErrorString(status)); }
const char* error() noexcept { return last_error.c_str(); }
const char* configuration() noexcept {
    static const std::string value=at::show_config();
    return value.c_str();
}
int info(int ordinal,Info* result) noexcept {
    return attempt([&] {
        at::set_num_threads(1);
        c10::cuda::CUDAGuard guard(ordinal);
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties,ordinal));
        *result={};
        std::snprintf(result->name,sizeof(result->name),"%s",properties.name);
        std::snprintf(result->torch_version,sizeof(result->torch_version),"%s",TORCH_VERSION);
        std::snprintf(result->uuid,sizeof(result->uuid),"GPU-");
        for (size_t i=0;i<16;++i) {
            std::snprintf(result->uuid+4+2*i,3,"%02x",static_cast<unsigned char>(properties.uuid.bytes[i]));
        }
        result->ordinal=ordinal; result->major=properties.major; result->minor=properties.minor;
        result->total_memory=properties.totalGlobalMem;
        check(cudaDriverGetVersion(&result->driver)); check(cudaRuntimeGetVersion(&result->runtime));
    });
}
size_t sum(size_t a,size_t b) {
    TORCH_CHECK(b<=std::numeric_limits<size_t>::max()-a,"buffer extent overflow"); return a+b;
}
size_t product(size_t a,size_t b) {
    TORCH_CHECK(a==0 || b<=std::numeric_limits<size_t>::max()/a,"buffer extent overflow"); return a*b;
}
const Binding binary_inputs[]={{"lhs","lhs_backing_sha256"},{"rhs","rhs_backing_sha256"}};
const Binding unary_inputs[]={{"input","input_backing_sha256"}};
const Binding indexing_inputs[]={{"input","input_backing_sha256"},{"indices","indices_backing_sha256"}};
const Binding update_inputs[]={{"input","input_backing_sha256"},{"indices","indices_backing_sha256"},{"base","base_backing_sha256"}};
const std::array<Binding,0> fill_inputs{};
const Binding fma_inputs[]={{"input","input_backing_sha256"},{"multiplier","multiplier_backing_sha256"},{"addend","addend_backing_sha256"}};
const Binding where_inputs[]={{"condition","condition_backing_sha256"},{"on_true","on_true_backing_sha256"},{"on_false","on_false_backing_sha256"}};
const Binding rms_norm_inputs[]={{"input","input_backing_sha256"},{"weight","weight_backing_sha256"}};
const Binding layer_norm_inputs[]={{"input","input_backing_sha256"},{"weight","weight_backing_sha256"},{"bias","bias_backing_sha256"}};
const Binding cross_entropy_inputs[]={{"input","input_backing_sha256"},{"labels","labels_backing_sha256"}};
// One ordered table owns discovery and dispatch identity. Reference names describe
// the actual ATen operation, including composite ndtr and device-scalar affine.
#define FORWARD_RECIPES(X) \
    X(Add,add,"add","native_add",binary) \
    X(Abs,abs,"abs","exact_unary",unary) \
    X(Neg,neg,"neg","exact_unary",unary) \
    X(Tanh,tanh,"tanh","pytorch_finite_unary_v1",unary) \
    X(Erf,erf,"erf","pytorch_finite_unary_v1",unary) \
    X(Sub,sub,"sub","exact_forward_v1",binary) \
    X(Mul,mul,"mul","exact_forward_v1",binary) \
    X(Div,div,"div","pytorch_finite_forward_v1",binary) \
    X(Maximum,maximum,"maximum","exact_forward_v1",binary) \
    X(Minimum,minimum,"minimum","exact_forward_v1",binary) \
    X(Equal,equal,"eq","exact_forward_v1",binary) \
    X(NotEqual,not_equal,"ne","exact_forward_v1",binary) \
    X(Less,less,"lt","exact_forward_v1",binary) \
    X(LessEqual,less_equal,"le","exact_forward_v1",binary) \
    X(Greater,greater,"gt","exact_forward_v1",binary) \
    X(GreaterEqual,greater_equal,"ge","exact_forward_v1",binary) \
    X(Identity,identity,"copy","exact_forward_v1",unary) \
    X(Relu,relu,"relu","exact_forward_v1",unary) \
    X(Sign,sign,"sign","exact_forward_v1",unary) \
    X(Ceil,ceil,"ceil","exact_forward_v1",unary) \
    X(Floor,floor,"floor","exact_forward_v1",unary) \
    X(Round,round,"round","exact_forward_v1",unary) \
    X(Sqr,sqr,"square","exact_forward_v1",unary) \
    X(Cube,cube,"pow3","exact_forward_v1",unary) \
    X(Sqrt,sqrt,"sqrt","pytorch_finite_forward_v1",unary) \
    X(Rsqrt,rsqrt,"rsqrt","pytorch_finite_forward_v1",unary) \
    X(Recip,recip,"reciprocal","pytorch_finite_forward_v1",unary) \
    X(Exp,exp,"exp","pytorch_finite_forward_v1",unary) \
    X(Log,log,"log","pytorch_finite_forward_v1",unary) \
    X(Sin,sin,"sin","pytorch_finite_forward_v1",unary) \
    X(Cos,cos,"cos","pytorch_finite_forward_v1",unary) \
    X(Sigmoid,sigmoid,"sigmoid","pytorch_finite_forward_v1",unary) \
    X(Silu,silu,"silu","pytorch_finite_forward_v1",unary) \
    X(Gelu,gelu,"gelu-configured","pytorch_finite_forward_v1",unary) \
    X(Normcdf,normcdf,"special-ndtr-composite","pytorch_finite_forward_v1",unary) \
    X(Elu,elu,"elu","pytorch_finite_forward_v1",unary) \
    X(Affine,affine,"addcmul-device-scalars","exact_forward_v1",unary) \
    X(Uadd,uadd,"add-scalar","exact_forward_v1",unary) \
    X(Usub,usub,"sub-scalar","exact_forward_v1",unary) \
    X(Umul,umul,"mul-scalar","exact_forward_v1",unary) \
    X(Udiv,udiv,"div-scalar","pytorch_finite_forward_v1",unary) \
    X(Powf,powf,"pow-scalar","pytorch_finite_forward_v1",unary) \
    X(Powi,powi,"pow-integer","pytorch_finite_forward_v1",unary) \
    X(Fma,fma,"addcmul","exact_forward_v1",fma) \
    X(WhereU8,where_u8,"where-bool-prepared","exact_forward_v1",where) \
    X(WhereU16,where_u16,"where-bool-prepared","exact_forward_v1",where) \
    X(WhereU32,where_u32,"where-bool-prepared","exact_forward_v1",where) \
    X(WhereI64,where_i64,"where-bool-prepared","exact_forward_v1",where) \
    X(Sum,sum,"sum","pytorch_finite_sum_v1",unary) \
    X(Min,min,"amin","exact_forward_v1",unary) \
    X(Max,max,"amax","exact_forward_v1",unary) \
    X(Argmin,argmin,"argmin","exact_forward_v1",unary) \
    X(Argmax,argmax,"argmax","exact_forward_v1",unary) \
    X(Softmax,softmax,"softmax","pytorch_finite_softmax_v1",unary) \
    X(RmsNorm,rms_norm,"rms-norm","pytorch_finite_norm_v1",rms_norm) \
    X(LayerNorm,layer_norm,"layer-norm","pytorch_finite_norm_v1",layer_norm) \
    X(CrossEntropy,cross_entropy,"cross-entropy","pytorch_finite_cross_entropy_v1",cross_entropy) \
    X(Sort,sort,"sort-values","exact_forward_v1",unary) \
    X(Argsort,argsort,"argsort","exact_forward_v1",unary) \
    X(Copy,copy,"copy","exact_forward_v1",unary) \
    X(Fill,fill,"fill","exact_forward_v1",fill) \
    X(IndexSelect,index_select,"index-select","exact_forward_v1",indexing) \
    X(Gather,gather,"gather","exact_forward_v1",indexing) \
    X(Scatter,scatter,"scatter","exact_forward_v1",update) \
    X(ScatterAdd,scatter_add,"scatter-add","exact_forward_v1",update) \
    X(IndexAdd,index_add,"index-add","exact_forward_v1",update)
#define OPERATION(name,key,reference,contract,inputs) name,
enum class Operation { FORWARD_RECIPES(OPERATION) };
#undef OPERATION
#define RECIPE(name,key,reference,contract,inputs) {#key "-v1",Operation::name==Operation::RmsNorm?"torch-rms-norm-v1":Operation::name==Operation::LayerNorm?"torch-layer-norm-v1":Operation::name==Operation::CrossEntropy?"torch-cross-entropy-v1":Operation::name==Operation::Sort?"torch-sort-values-v1":Operation::name==Operation::Argsort?"torch-argsort-v1":"torch-" reference "-out-v1",contract,std::data(inputs##_inputs),std::size(inputs##_inputs)},
const Recipe recipes[]={FORWARD_RECIPES(RECIPE)};
#undef RECIPE
#undef FORWARD_RECIPES
struct Type { at::ScalarType dtype; size_t width; };
Type type(const char* name) {
    if (std::strcmp(name,"f32")==0) {return {at::kFloat,4};}
    if (std::strcmp(name,"f64")==0) {return {at::kDouble,8};}
    if (std::strcmp(name,"u8")==0) {return {at::kByte,1};}
    if (std::strcmp(name,"u16")==0) {return {at::kUInt16,2};}
    if (std::strcmp(name,"u32")==0) {return {at::kUInt32,4};}
    if (std::strcmp(name,"i64")==0) {return {at::kLong,8};}
    TORCH_CHECK(false,"unsupported fixture dtype: ",name);
}
struct View { std::vector<int64_t> shape,strides; int64_t offset; Type type; };
struct Case {
    Candidate candidate{};
    std::string reason;
    std::vector<Buffer> buffers;
    std::vector<View> inputs;
    std::vector<int64_t> output_shape;
    std::vector<std::pair<std::string,double>> parameters;
    at::ScalarType dtype=at::kFloat;
    Operation operation=Operation::Add;
    size_t width=0,output_bytes=0,expected_offset=0,output_offset=0;
    double parameter(const char* name) const {
        for (const auto& value:parameters) {if (value.first==name) {return value.second;}}
        TORCH_CHECK(false,"missing fixture parameter: ",name);
    }
};
struct Suite { bool correctness; std::vector<Case> cases; std::vector<Candidate> candidates; };
size_t backing_bytes(const Source& source,const char* name) {
    for (size_t i=0;i<source.asset_count;++i) {
        if (std::strcmp(source.assets[i].name,name)==0) { return source.assets[i].bytes; }
    }
    TORCH_CHECK(false,"missing source asset: ",name);
}
void candidate(const Source& source,Case& result,bool correctness) {
    if (std::strcmp(source.status,"passed")!=0 && std::strcmp(source.status,"failed")!=0) {
        result.reason="source case has no executed correctness assets"; return;
    }
    for (size_t i=0;i<std::size(recipes);++i) {
        if (std::strcmp(source.recipe,recipes[i].recipe)==0 && std::strcmp(source.contract,recipes[i].contract)==0) {
            result.candidate.recipe=&recipes[i]; result.operation=static_cast<Operation>(i); break;
        }
    }
    if (!result.candidate.recipe) { result.reason="no native reference suite for this recipe/contract"; return; }
    const auto& recipe=*result.candidate.recipe;
    if (std::strcmp(source.dtype,"f32")!=0 && std::strcmp(source.dtype,"f64")!=0) {
        result.candidate.recipe=nullptr;result.reason="dtype not supported by the native suite";return;
    }
    const auto floating=type(source.dtype),output=type(source.output_dtype);
    const bool comparison=result.operation>=Operation::Equal && result.operation<=Operation::GreaterEqual;
    const bool extreme=result.operation>=Operation::Min && result.operation<=Operation::Argmax;
    const bool index=result.operation==Operation::Argmin || result.operation==Operation::Argmax || result.operation==Operation::Argsort;
    TORCH_CHECK(output.dtype==(comparison?at::kByte:index?at::kUInt32:floating.dtype),"output dtype differs from operation");
    result.dtype=output.dtype;result.width=output.width;
    for (size_t i=0;i<source.parameter_count;++i) {
        TORCH_CHECK(std::isfinite(source.parameters[i].value),"nonfinite fixture parameter");
        result.parameters.emplace_back(source.parameters[i].name,source.parameters[i].value);
    }
    if ((result.operation==Operation::Gelu && result.parameter("variant")==2) ||
        (result.operation==Operation::Round && result.parameter("mode")!=0)) {
        result.candidate.recipe=nullptr;result.reason="selected configuration has no direct ATen reference";return;
    }
    TORCH_CHECK(std::strcmp(source.format,"raw-le-v1")==0,"suite correctness must export raw-le-v1 assets");
    TORCH_CHECK(source.input_count==recipe.input_count,"recipe input count differs");
    TORCH_CHECK(source.output_rank>0 || result.operation==Operation::Sum || extreme,"missing output shape");
    result.output_shape.assign(source.output_shape,source.output_shape+source.output_rank);
    result.output_bytes=result.width;
    for (auto n:result.output_shape) { TORCH_CHECK(n>0,"output extents must be positive"); result.output_bytes=product(result.output_bytes,n); }
    size_t workspace=0;
    for (size_t i=0;i<source.input_count;++i) {
        const auto& layout=source.inputs[i]; const auto& binding=recipe.inputs[i];
        size_t bytes=backing_bytes(source,binding.asset);
        const auto input_type=type(layout.dtype);
        auto expected=floating.dtype;
        if ((recipe.inputs==indexing_inputs || recipe.inputs==update_inputs || recipe.inputs==cross_entropy_inputs) && i==1) {expected=at::kLong;}
        if (recipe.inputs==where_inputs && i==0) {
            switch (result.operation) {
                case Operation::WhereU8: expected=at::kByte;break;
                case Operation::WhereU16: expected=at::kUInt16;break;
                case Operation::WhereU32: expected=at::kUInt32;break;
                case Operation::WhereI64: expected=at::kLong;break;
                default: TORCH_CHECK(false,"unexpected mask recipe");
            }
        }
        TORCH_CHECK(input_type.dtype==expected,"input dtype differs from operation");
        TORCH_CHECK(layout.rank>0 && layout.offset>=0 && bytes%input_type.width==0,"invalid tensor backing/view");
        View view{{layout.shape,layout.shape+layout.rank},{layout.strides,layout.strides+layout.rank},layout.offset,input_type};
        size_t extent=sum(size_t(layout.offset),1);
        for (size_t dim=0;dim<layout.rank;++dim) {
            TORCH_CHECK(view.shape[dim]>0 && view.strides[dim]>=0,"nonpositive extent or negative stride");
            extent=sum(extent,product(size_t(view.shape[dim]-1),size_t(view.strides[dim])));
        }
        TORCH_CHECK(extent<=bytes/input_type.width,"view exceeds saved backing");
        TORCH_CHECK(bytes/input_type.width<=size_t(std::numeric_limits<int64_t>::max()),"backing exceeds ATen extent range");
        result.inputs.push_back(std::move(view));
        result.buffers.push_back({binding.asset,binding.hash,workspace,bytes}); workspace=sum(workspace,bytes);
    }
    // Validate the output before allocating or permitting an out operation to resize it.
    if (result.operation==Operation::Sum || extreme) {
        auto shape=result.inputs[0].shape;const double axis=result.parameter("axis");
        TORCH_CHECK(axis==-1 || axis==0 || axis==1,"invalid reduction axis");
        if (index) {
            size_t count=1;
            for (size_t i=0;i<shape.size();++i) {if (axis==-1 || i==size_t(axis)) {count=product(count,shape[i]);}}
            TORCH_CHECK(count<=std::numeric_limits<uint32_t>::max(),"index extent exceeds U32 output");
        }
        if (axis==-1) {shape.clear();}
        else {TORCH_CHECK(size_t(axis)<shape.size(),"reduction axis exceeds input rank");shape[size_t(axis)]=1;}
        TORCH_CHECK(result.output_shape==shape,"reduction output shape differs");
    } else if (result.operation==Operation::RmsNorm || result.operation==Operation::LayerNorm) {
        const auto& view=result.inputs[0];
        TORCH_CHECK(view.shape.size()==2 && result.parameter("axis")==1,"normalization requires last-axis 2D rows");
        TORCH_CHECK(view.strides[1]==1 && view.strides[0]==view.shape[1],"normalization recipe requires contiguous input");
        TORCH_CHECK(result.output_shape==view.shape && result.parameter("eps")>=0,"invalid normalization output or epsilon");
        for (size_t i=1;i<result.inputs.size();++i) {
            TORCH_CHECK(result.inputs[i].shape==std::vector<int64_t>{view.shape[1]} && result.inputs[i].strides==std::vector<int64_t>{1},
                "normalization parameters must be contiguous column vectors");
        }
    } else if (result.operation==Operation::CrossEntropy) {
        const auto& view=result.inputs[0];const auto& labels=result.inputs[1];
        TORCH_CHECK(view.shape.size()==2 && result.parameter("axis")==1,"cross-entropy requires last-axis 2D rows");
        TORCH_CHECK(view.strides[1]==1 && view.strides[0]==view.shape[1],"cross-entropy recipe requires contiguous logits");
        TORCH_CHECK(labels.shape==std::vector<int64_t>{view.shape[0]} && labels.strides==std::vector<int64_t>{1},
            "cross-entropy labels must be a contiguous row vector");
        TORCH_CHECK(result.output_shape==labels.shape && result.parameter("reduction")==0 && result.parameter("label_smoothing")==0,
            "cross-entropy recipe requires unreduced unsmoothed row losses");
    } else if (result.operation==Operation::Sort || result.operation==Operation::Argsort) {
        const auto& view=result.inputs[0];
        TORCH_CHECK(view.shape.size()==2 && result.parameter("axis")==1,"sort requires last-axis 2D rows");
        TORCH_CHECK(view.strides[1]==1 && view.strides[0]==view.shape[1],"sort recipe requires contiguous input");
        TORCH_CHECK(result.output_shape==view.shape && view.shape[1]<=std::numeric_limits<uint32_t>::max(),"invalid sort output extent");
        TORCH_CHECK(result.parameter("stable")==1 && result.parameter("descending")==0,"sort recipe requires stable ascending order");
    } else if (result.operation==Operation::Softmax) {
        const auto& view=result.inputs[0];
        TORCH_CHECK(view.shape.size()==2 && result.parameter("axis")==1,"softmax requires last-axis 2D rows");
        TORCH_CHECK(view.strides[1]==1 && view.strides[0]==view.shape[1],"softmax recipe requires contiguous input");
        TORCH_CHECK(result.output_shape==view.shape,"softmax output shape differs");
    } else if (recipe.inputs==indexing_inputs || recipe.inputs==update_inputs) {
        auto shape=result.inputs[0].shape;const auto& indices=result.inputs[1].shape;const double axis=result.parameter("axis");
        TORCH_CHECK(axis>=0 && axis<shape.size() && std::floor(axis)==axis,"invalid indexing axis");
        if (result.operation==Operation::IndexSelect) {
            TORCH_CHECK(indices.size()==1,"index_select requires vector indices");shape[size_t(axis)]=indices[0];
        } else if (recipe.inputs==update_inputs) {
            const auto& base=result.inputs[2].shape;
            TORCH_CHECK(base.size()==shape.size(),"update source/base ranks differ");
            if (result.operation==Operation::IndexAdd) {
                TORCH_CHECK(indices.size()==1 && indices[0]==shape[size_t(axis)],"index_add requires one index per source-axis position");
            } else {TORCH_CHECK(indices==shape,"scatter source/index shapes differ");}
            for (size_t i=0;i<shape.size();++i) {TORCH_CHECK(i==size_t(axis) || base[i]==shape[i],"update non-axis extent differs");}
            shape=base;
        } else {
            TORCH_CHECK(indices.size()==shape.size(),"gather index rank differs");
            for (size_t i=0;i<shape.size();++i) {TORCH_CHECK(i==size_t(axis) || indices[i]<=shape[i],"gather non-axis extent exceeds input");}
            shape=indices;
        }
        TORCH_CHECK(result.output_shape==shape,"indexing output shape differs");
    } else if (!result.inputs.empty()) {
    size_t rank=0; for (const auto& view:result.inputs) { rank=std::max(rank,view.shape.size()); }
    TORCH_CHECK(rank==result.output_shape.size(),"output rank differs");
    for (size_t i=0;i<rank;++i) {
        int64_t extent=1;
        for (const auto& view:result.inputs) {
            int64_t value=i<rank-view.shape.size()?1:view.shape[i-(rank-view.shape.size())];
            TORCH_CHECK(extent==value || extent==1 || value==1,"inputs cannot broadcast");
            extent=std::max(extent,value);
        }
        TORCH_CHECK(result.output_shape[i]==extent,"output shape differs");
    }
    }
    result.candidate.allocation_bytes=sum(workspace,index?product(result.output_bytes,2):result.output_bytes);
    if (result.operation==Operation::RmsNorm || result.operation==Operation::LayerNorm) {
        // Returning ATen APIs retain the previous output while allocating its successor.
        const size_t statistics=result.operation==Operation::LayerNorm?2:1;
        result.candidate.allocation_bytes=sum(result.candidate.allocation_bytes,
            sum(result.output_bytes,product(product(size_t(result.output_shape[0]),statistics),result.width)));
    }
    if (result.operation==Operation::CrossEntropy) {
        // The returning API retains an output and materializes log-softmax before NLL.
        const auto& shape=result.inputs[0].shape;
        result.candidate.allocation_bytes=sum(result.candidate.allocation_bytes,
            sum(result.output_bytes,product(product(size_t(shape[0]),size_t(shape[1])),result.width)));
    }
    if (result.operation==Operation::Sort || result.operation==Operation::Argsort) {
        // Returning APIs allocate sorted values and I64 indices while the previous
        // result is retained. Native temporary workspace is allocator overhead.
        const size_t elements=product(size_t(result.output_shape[0]),size_t(result.output_shape[1]));
        result.candidate.allocation_bytes=sum(result.candidate.allocation_bytes,product(elements,sum(floating.width,sizeof(int64_t))));
    }
    if (correctness) {
        TORCH_CHECK(backing_bytes(source,"output")==result.output_bytes,"source output byte extent differs");
        result.expected_offset=workspace;
        result.buffers.push_back({"output","output_sha256",workspace,result.output_bytes}); workspace=sum(workspace,result.output_bytes);
        result.output_offset=workspace; workspace=sum(workspace,result.output_bytes);
    }
    result.candidate.workspace_bytes=workspace;
}
// Discovery only copies metadata. It does not open a GPU or retain host pointers.
int suite_candidate(const Source* sources,size_t count,int correctness,void** handle,const Candidate** candidates) noexcept {
    *handle=nullptr; *candidates=nullptr;
    return attempt([&] {
        auto suite=std::make_unique<Suite>(); suite->correctness=correctness!=0; suite->cases.resize(count);
        for (size_t i=0;i<count;++i) { candidate(sources[i],suite->cases[i],suite->correctness); }
        for (auto& item:suite->cases) {
            item.candidate.reason=item.reason.empty()?nullptr:item.reason.c_str();
            item.candidate.buffers=item.buffers.data(); item.candidate.buffer_count=item.buffers.size();
            suite->candidates.push_back(item.candidate);
        }
        *candidates=suite->candidates.data(); *handle=suite.release();
    });
}
struct Prepared {
    Operation operation;
    at::Tensor lhs,rhs,third,output;
    double scalar=0;
    int64_t axis=0;
    const char* gelu="none";
    std::vector<int64_t> sum_dimensions;
    bool sum_keepdim=false;
    void invoke() {
        switch (operation) {
            case Operation::Add: at::add_out(output,lhs,rhs); break;
            case Operation::Sub: at::sub_out(output,lhs,rhs); break;
            case Operation::Mul: at::mul_out(output,lhs,rhs); break;
            case Operation::Div: at::div_out(output,lhs,rhs); break;
            case Operation::Maximum: at::maximum_out(output,lhs,rhs); break;
            case Operation::Minimum: at::minimum_out(output,lhs,rhs); break;
            case Operation::Equal: at::eq_out(output,lhs,rhs); break;
            case Operation::NotEqual: at::ne_out(output,lhs,rhs); break;
            case Operation::Less: at::lt_out(output,lhs,rhs); break;
            case Operation::LessEqual: at::le_out(output,lhs,rhs); break;
            case Operation::Greater: at::gt_out(output,lhs,rhs); break;
            case Operation::GreaterEqual: at::ge_out(output,lhs,rhs); break;
            case Operation::Identity: case Operation::Copy: output.copy_(lhs); break;
            case Operation::Fill: output.fill_(scalar); break;
            case Operation::IndexSelect: at::index_select_out(output,lhs,axis,rhs);break;
            case Operation::Gather: at::gather_out(output,lhs,axis,rhs);break;
            // Out-of-place ATen updates include the base copy on every invocation.
            case Operation::Scatter: at::scatter_out(output,third,axis,rhs,lhs);break;
            case Operation::ScatterAdd: at::scatter_add_out(output,third,axis,rhs,lhs);break;
            case Operation::IndexAdd: at::index_add_out(output,third,axis,rhs,lhs);break;
            case Operation::Abs: at::abs_out(output,lhs); break;
            case Operation::Neg: at::neg_out(output,lhs); break;
            case Operation::Relu: at::relu_out(output,lhs); break;
            case Operation::Sign: at::sign_out(output,lhs); break;
            case Operation::Ceil: at::ceil_out(output,lhs); break;
            case Operation::Floor: at::floor_out(output,lhs); break;
            case Operation::Round: at::round_out(output,lhs); break;
            case Operation::Sqr: at::square_out(output,lhs); break;
            case Operation::Cube: at::pow_out(output,lhs,3); break;
            case Operation::Sqrt: at::sqrt_out(output,lhs); break;
            case Operation::Rsqrt: at::rsqrt_out(output,lhs); break;
            case Operation::Recip: at::reciprocal_out(output,lhs); break;
            case Operation::Exp: at::exp_out(output,lhs); break;
            case Operation::Log: at::log_out(output,lhs); break;
            case Operation::Sin: at::sin_out(output,lhs); break;
            case Operation::Cos: at::cos_out(output,lhs); break;
            case Operation::Sigmoid: at::sigmoid_out(output,lhs); break;
            case Operation::Silu: at::silu_out(output,lhs); break;
            case Operation::Gelu: at::gelu_out(output,lhs,gelu); break;
            case Operation::Tanh: at::tanh_out(output,lhs); break;
            case Operation::Erf: at::erf_out(output,lhs); break;
            case Operation::Normcdf: at::special_ndtr_out(output,lhs); break;
            case Operation::Elu: at::elu_out(output,lhs,scalar); break;
            case Operation::Uadd: at::add_out(output,lhs,scalar); break;
            case Operation::Usub: at::sub_out(output,lhs,scalar); break;
            case Operation::Umul: at::mul_out(output,lhs,scalar); break;
            case Operation::Udiv: at::div_out(output,lhs,scalar); break;
            case Operation::Powf: case Operation::Powi: at::pow_out(output,lhs,scalar); break;
            // Installed ATen DeviceAddCmulCdiv.cuh uses explicit std::fma when
            // alpha=1. Separate mul/add would not be a reference for these packets.
            case Operation::Affine: case Operation::Fma: at::addcmul_out(output,third,lhs,rhs,1); break;
            case Operation::WhereU8: case Operation::WhereU16: case Operation::WhereU32: case Operation::WhereI64:
                at::where_out(output,lhs,rhs,third); break;
            case Operation::Sum: at::sum_out(output,lhs,at::IntArrayRef(sum_dimensions),sum_keepdim,lhs.scalar_type());break;
            case Operation::Min: at::amin_out(output,lhs,at::IntArrayRef(sum_dimensions),sum_keepdim);break;
            case Operation::Max: at::amax_out(output,lhs,at::IntArrayRef(sum_dimensions),sum_keepdim);break;
            case Operation::Argmin: at::argmin_out(output,lhs,sum_keepdim?std::optional<int64_t>{sum_dimensions[0]}:std::nullopt,sum_keepdim);break;
            case Operation::Argmax: at::argmax_out(output,lhs,sum_keepdim?std::optional<int64_t>{sum_dimensions[0]}:std::nullopt,sum_keepdim);break;
            case Operation::Softmax: at::_softmax_out(output,lhs,1,false);break;
            case Operation::RmsNorm: output=at::rms_norm(lhs,{lhs.size(1)},rhs,scalar);break;
            case Operation::LayerNorm: output=at::layer_norm(lhs,{lhs.size(1)},rhs,third,scalar,false);break;
            case Operation::CrossEntropy: output=at::cross_entropy_loss(lhs,rhs,std::nullopt,at::Reduction::None,-100,0.0);break;
            case Operation::Sort: output=std::get<0>(at::sort(lhs,std::optional<bool>{true},1,false));break;
            case Operation::Argsort: output=at::argsort(lhs,true,1,false);break;
        }
    }
};
at::Tensor input(const View& view,const Buffer& buffer,const uint8_t* workspace,
                 const at::TensorOptions& options,cudaStream_t stream) {
    auto backing=at::empty({static_cast<int64_t>(buffer.bytes/view.type.width)},options.dtype(view.type.dtype));
    check(cudaMemcpyAsync(backing.data_ptr(),workspace+buffer.offset,buffer.bytes,cudaMemcpyHostToDevice,stream));
    return at::as_strided(backing,view.shape,view.strides,view.offset);
}
void execute(const Case& item,bool correctness,int ordinal,const Protocol& protocol,
             uint8_t* workspace,double* samples,Result& result) {
    c10::InferenceMode inference;
    auto stream=c10::cuda::getStreamFromPool(false,ordinal);
    c10::cuda::CUDAStreamGuard guard(stream);
    auto options=at::TensorOptions().device(at::Device(at::kCUDA,ordinal)).dtype(item.dtype);
    Prepared prepared; prepared.operation=item.operation;
    if (!item.inputs.empty()) { prepared.lhs=input(item.inputs[0],item.buffers[0],workspace,options,stream.stream()); }
    if (item.inputs.size()>=2) { prepared.rhs=input(item.inputs[1],item.buffers[1],workspace,options,stream.stream()); }
    if (item.inputs.size()==3) { prepared.third=input(item.inputs[2],item.buffers[2],workspace,options,stream.stream()); }
    switch (item.operation) {
        case Operation::Uadd: case Operation::Usub: case Operation::Umul: case Operation::Udiv:
            prepared.scalar=item.parameter("scalar");break;
        case Operation::Powf: case Operation::Powi: prepared.scalar=item.parameter("exponent");break;
        case Operation::Elu: prepared.scalar=item.parameter("alpha");break;
        case Operation::Fill: prepared.scalar=item.parameter("value");break;
        case Operation::RmsNorm: case Operation::LayerNorm: prepared.scalar=item.parameter("eps");break;
        case Operation::IndexSelect: case Operation::Gather: case Operation::Scatter:
        case Operation::ScatterAdd: case Operation::IndexAdd: prepared.axis=int64_t(item.parameter("axis"));break;
        case Operation::Gelu: prepared.gelu=item.parameter("variant")==0?"none":"tanh";break;
        case Operation::Affine:
            prepared.rhs=at::full({},item.parameter("mul"),options);
            prepared.third=at::full({},item.parameter("add"),options);break;
        case Operation::WhereU8: case Operation::WhereU16: case Operation::WhereU32: case Operation::WhereI64:
            // ATen where accepts bool; nonzero integer conversion is setup,
            // outside correctness invocation and every timed graph.
            prepared.lhs=prepared.lhs.to(at::kBool);break;
        case Operation::Sum: case Operation::Min: case Operation::Max: case Operation::Argmin: case Operation::Argmax:
            if (item.parameter("axis")>=0) {prepared.sum_dimensions.push_back(int64_t(item.parameter("axis")));prepared.sum_keepdim=true;}
            break;
        default: break;
    }
    const bool index=item.operation==Operation::Argmin || item.operation==Operation::Argmax || item.operation==Operation::Argsort;
    // Time native I64 indices. Checked U32 serialization is host-only,
    // after correctness execution, never an added cast in the timed operation.
    prepared.output=at::empty(item.output_shape,index?options.dtype(at::kLong):options);
    stream.synchronize();
    if (correctness) {
        prepared.invoke();
        auto* actual=workspace+item.output_offset;
        if (index) {
            std::vector<int64_t> values(item.output_bytes/sizeof(uint32_t));
            check(cudaMemcpyAsync(values.data(),prepared.output.data_ptr(),values.size()*sizeof(int64_t),cudaMemcpyDeviceToHost,stream.stream()));
            stream.synchronize();
            for (size_t i=0;i<values.size();++i) {
                TORCH_CHECK(values[i]>=0 && uint64_t(values[i])<=std::numeric_limits<uint32_t>::max(),"ATen index exceeds U32");
                const uint32_t value=uint32_t(values[i]);std::memcpy(actual+i*sizeof(value),&value,sizeof(value));
            }
        } else {
            check(cudaMemcpyAsync(actual,prepared.output.data_ptr(),item.output_bytes,cudaMemcpyDeviceToHost,stream.stream()));
            stream.synchronize();
        }
        result.output=actual; result.output_bytes=item.output_bytes; result.checked=item.output_bytes/item.width;
        for (size_t i=0;i<item.output_bytes;i+=item.width) {
            result.mismatches+=std::memcmp(actual+i,workspace+item.expected_offset+i,item.width)!=0;
        }
        return;
    }
    for (size_t i=0;i<protocol.warmup;++i) { prepared.invoke(); }
    stream.synchronize();
    at::cuda::CUDAGraph graph;
    graph.capture_begin({0,0},cudaStreamCaptureModeThreadLocal);
    try { for (size_t i=0;i<protocol.repetitions;++i) { prepared.invoke(); } }
    catch (...) { try { graph.capture_end(); } catch (...) {} throw; }
    graph.capture_end();
    c10::cuda::CUDAEvent start(cudaEventBlockingSync),end(cudaEventBlockingSync);
    auto replay=[&] {
        start.record(stream); graph.replay(); end.record(stream); end.synchronize();
        return double(start.elapsed_time(end))*1000/protocol.repetitions;
    };
    (void)replay();
    for (size_t i=0;i<protocol.samples;++i) {
        samples[i]=replay(); TORCH_CHECK(std::isfinite(samples[i]) && samples[i]>0,"invalid device timing");
    }
    std::vector<double> sorted(samples,samples+protocol.samples); std::sort(sorted.begin(),sorted.end());
    result.samples=samples; result.sample_count=protocol.samples;
    result.min_us=sorted.front(); result.max_us=sorted.back();
    result.median_us=sorted.size()%2?sorted[sorted.size()/2]:(sorted[sorted.size()/2-1]+sorted[sorted.size()/2])/2;
}
// One call owns the entire selected suite. Callbacks only move/persist bytes between
// cases, never within the timed region. The same host arena and sample buffer recur.
int run_suite(void* handle,const size_t* selected,size_t count,int ordinal,const Protocol* protocol,
              void* workspace,size_t workspace_bytes,double* samples,size_t sample_count,
              Load load,Save save,void* context) noexcept {
    return attempt([&] {
        auto& suite=*static_cast<Suite*>(handle);
        TORCH_CHECK(protocol->repetitions>0 && protocol->samples>0,"repetitions and samples must be positive");
        TORCH_CHECK(suite.correctness || sample_count>=protocol->samples,"sample buffer too small");
        for (size_t i=0;i<count;++i) {
            size_t index=selected[i]; TORCH_CHECK(index<suite.cases.size(),"invalid candidate index");
            const auto& item=suite.cases[index]; Result result{};
            TORCH_CHECK(item.candidate.recipe && item.reason.empty(),"selected unsupported candidate");
            TORCH_CHECK(workspace_bytes>=item.candidate.workspace_bytes,"suite workspace too small");
            int status=attempt([&] {
                TORCH_CHECK(load(context,index,workspace,item.candidate.workspace_bytes)==0,"host input loading failed");
                execute(item,suite.correctness,ordinal,*protocol,static_cast<uint8_t*>(workspace),samples,result);
            });
            std::string failure=status?last_error:std::string{};
            if (status) { result.error=failure.c_str(); }
            TORCH_CHECK(save(context,index,&result)==0,"host result persistence failed");
            TORCH_CHECK(status==0,failure);
        }
    });
}
void destroy_suite(void* handle) noexcept { delete static_cast<Suite*>(handle); }
}

// The table version changes with the ABI; C++ exceptions never cross it.
struct Api {
    uint32_t version;
    const char* (*error)() noexcept;
    const char* (*configuration)() noexcept;
    int (*info)(int,Info*) noexcept;
    int (*suite_candidate)(const Source*,size_t,int,void**,const Candidate**) noexcept;
    int (*run_suite)(void*,const size_t*,size_t,int,const Protocol*,void*,size_t,double*,size_t,Load,Save,void*) noexcept;
    void (*destroy_suite)(void*) noexcept;
};
extern "C" const Api* libtorch_baseline_api_v3() noexcept {
    static const Api api={3,error,configuration,info,suite_candidate,run_suite,destroy_suite};
    return &api;
}
