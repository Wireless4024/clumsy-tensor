/* NVTX3's official C export mechanism; host compiler only, not NVCC.
 * https://github.com/NVIDIA/NVTX#other-languages */
#define NVTX_EXPORT_API
#include <nvtx3/nvToolsExt.h>

/* Keep the official version, union layout and payload constants in C. */
int clumsy_nvtx_push(const char *message, uint64_t payload) {
    nvtxEventAttributes_t attributes = {0};
    attributes.version = NVTX_VERSION;
    attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attributes.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    attributes.payload.ullValue = payload;
    attributes.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attributes.message.ascii = message;
    return nvtxRangePushEx(&attributes);
}
int clumsy_nvtx_pop(void) { return nvtxRangePop(); }

uint64_t clumsy_nvtx_start(const char *message, uint64_t payload) {
    nvtxEventAttributes_t attributes = {0};
    attributes.version = NVTX_VERSION;
    attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attributes.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    attributes.payload.ullValue = payload;
    attributes.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attributes.message.ascii = message;
    return nvtxRangeStartEx(&attributes);
}
void clumsy_nvtx_end(uint64_t id) { nvtxRangeEnd(id); }
void clumsy_nvtx_mark(const char *message, uint64_t payload) {
    nvtxEventAttributes_t attributes = {0};
    attributes.version = NVTX_VERSION;
    attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attributes.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    attributes.payload.ullValue = payload;
    attributes.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attributes.message.ascii = message;
    nvtxMarkEx(&attributes);
}
