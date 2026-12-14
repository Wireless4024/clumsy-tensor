native_api! {
    fn hipblasLtCreate(handle:*mut hipblasLtHandle_t)->hipblasStatus_t;
    fn hipblasLtDestroy(handle:hipblasLtHandle_t)->hipblasStatus_t;
    fn hipblasLtMatrixLayoutCreate(matLayout:*mut hipblasLtMatrixLayout_t,type_:hipDataType,rows:u64,cols:u64,ld:i64)->hipblasStatus_t;
    fn hipblasLtMatrixLayoutDestroy(matLayout:hipblasLtMatrixLayout_t)->hipblasStatus_t;
    fn hipblasLtMatrixLayoutSetAttribute(matLayout:hipblasLtMatrixLayout_t,attr:hipblasLtMatrixLayoutAttribute_t,buf:*const core::ffi::c_void,sizeInBytes:usize)->hipblasStatus_t;
    fn hipblasLtMatmulDescCreate(matmulDesc:*mut hipblasLtMatmulDesc_t,computeType:hipblasComputeType_t,scaleType:hipDataType)->hipblasStatus_t;
    fn hipblasLtMatmulDescDestroy(matmulDesc:hipblasLtMatmulDesc_t)->hipblasStatus_t;
    fn hipblasLtMatmulDescSetAttribute(matmulDesc:hipblasLtMatmulDesc_t,attr:hipblasLtMatmulDescAttributes_t,buf:*const core::ffi::c_void,sizeInBytes:usize)->hipblasStatus_t;
    fn hipblasLtMatmulPreferenceCreate(pref:*mut hipblasLtMatmulPreference_t)->hipblasStatus_t;
    fn hipblasLtMatmulPreferenceDestroy(pref:hipblasLtMatmulPreference_t)->hipblasStatus_t;
    fn hipblasLtMatmulPreferenceSetAttribute(pref:hipblasLtMatmulPreference_t,attr:hipblasLtMatmulPreferenceAttributes_t,buf:*const core::ffi::c_void,sizeInBytes:usize)->hipblasStatus_t;
    fn hipblasLtMatmulAlgoGetHeuristic(handle:hipblasLtHandle_t,matmulDesc:hipblasLtMatmulDesc_t,Adesc:hipblasLtMatrixLayout_t,Bdesc:hipblasLtMatrixLayout_t,Cdesc:hipblasLtMatrixLayout_t,Ddesc:hipblasLtMatrixLayout_t,pref:hipblasLtMatmulPreference_t,requestedAlgoCount:core::ffi::c_int,heuristicResultsArray:*mut hipblasLtMatmulHeuristicResult_t,returnAlgoCount:*mut core::ffi::c_int)->hipblasStatus_t;
    fn hipblasLtMatmul(handle:hipblasLtHandle_t,matmulDesc:hipblasLtMatmulDesc_t,alpha:*const core::ffi::c_void,A:*const core::ffi::c_void,Adesc:hipblasLtMatrixLayout_t,B:*const core::ffi::c_void,Bdesc:hipblasLtMatrixLayout_t,beta:*const core::ffi::c_void,C:*const core::ffi::c_void,Cdesc:hipblasLtMatrixLayout_t,D:*mut core::ffi::c_void,Ddesc:hipblasLtMatrixLayout_t,algo:*const hipblasLtMatmulAlgo_t,workspace:*mut core::ffi::c_void,workspaceSizeInBytes:usize,stream:hipStream_t)->hipblasStatus_t;
}
