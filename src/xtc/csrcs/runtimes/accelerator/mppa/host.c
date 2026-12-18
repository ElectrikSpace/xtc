/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2024-2026 The XTC Project Authors
 */
#include "host_structures.h"
#include "mlir_host_header.h"
#include "mppa_management_host.h"

#include <mppa_offload_host.h>

#include <stdlib.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

void *mppa_common_structures = NULL;
mppa_offload_accelerator_t *mppa_accelerator = NULL;
mppa_offload_sysqueue_t *master_sysqueue = NULL;
size_t mppa_alloc_alignment = 64;

// Empty symbol names
const char* const kernel_symbol_names[] = {NULL};
const unsigned kernel_symbol_count = 0;

bool mppa_init_device()
{
    if (mppa_common_structures == NULL) {
        mppa_common_structures = mppa_pre_init();
        // Get ctx
        mppa_offload_ctx_ptr = (mppa_offload_host_context_t*) ((void**)mppa_common_structures)[0];
        assert(mppa_offload_ctx_ptr != NULL);
        // Get accelerator
        mppa_accelerator = mppa_offload_get_accelerator(mppa_offload_ctx_ptr, 0);
        assert(mppa_accelerator != NULL);
        // Get main sysqueue
        master_sysqueue = mppa_offload_get_sysqueue(mppa_accelerator, 0);
        assert(master_sysqueue != NULL);
    }
    return true;
}

bool mppa_deinit_device()
{
    mppa_de_init();
    mppa_common_structures = NULL;
    return true;
}

void* mppa_get_common_structures()
{
    return mppa_common_structures;
}

void* mppa_create_memory_handle()
{
    void *handle = malloc(sizeof(mppa_buffer_t));
    assert(handle != NULL);
    return handle;
}

bool mppa_destroy_memory_handle(void *handle)
{
    free(handle);
    return true;
}

void mppa_set_alloc_alignment(size_t alignment)
{
    mppa_alloc_alignment = alignment;
}

// Memory kinds, must be kept in sync with MppaDevice._MEMORY_KINDS
enum { MPPA_MEMORY_KIND_GLOBAL = 0 };

static int mppa_memory_kind(int kind)
{
    switch (kind) {
    case MPPA_MEMORY_KIND_GLOBAL:
        return MPPA_OFFLOAD_ALLOC_DDR;
    default:
        assert(0 && "Unknown memory kind\n");
        return MPPA_OFFLOAD_ALLOC_DDR;
    }
}

bool mppa_memory_allocate(void *handle, size_t size, int kind)
{
    assert(handle != NULL);
    assert(master_sysqueue != NULL);
    mppa_buffer_t *buffer = (mppa_buffer_t *)handle;
    if (mppa_offload_alloc(master_sysqueue, size, mppa_alloc_alignment, mppa_memory_kind(kind), &(buffer->voffset), &(buffer->offset)) != 0) {
        assert(0 && "Fail to alloc buffer\n");
        return false;
    }
    return true;
}

bool mppa_memory_free(void *handle, int kind)
{
    assert(handle != NULL);
    assert(master_sysqueue != NULL);
    mppa_buffer_t *buffer = (mppa_buffer_t *)handle;
    if (mppa_offload_free(master_sysqueue, mppa_memory_kind(kind), buffer->voffset) != 0) {
        assert(0 && "Fail to dealloc buffer\n");
        return false;
    }
    return true;
}

bool mppa_memory_copy_to(void *handle, void *src, size_t size)
{
    assert(handle != NULL);
    assert(mppa_accelerator != NULL);
    mppa_buffer_t *buffer = (mppa_buffer_t *)handle;
    if (mppa_offload_write(mppa_accelerator, src, buffer->offset, size, NULL) != 0) {
        assert(0 && "Failed write buffer\n");
        return false;
    }
    return true;
}

bool mppa_memory_copy_from(void *handle, void *dst, size_t size)
{
    assert(handle != NULL);
    assert(mppa_accelerator != NULL);
    mppa_buffer_t *buffer = (mppa_buffer_t *)handle;
    if (mppa_offload_read(mppa_accelerator, dst, buffer->offset, size, NULL) != 0) {
        assert(0 && "Failed read buffer\n");
        return false;
    }
    return true;
}

bool mppa_memory_copy_to_offset(void *handle, void *src, size_t offset, size_t size)
{
    assert(handle != NULL);
    assert(mppa_accelerator != NULL);
    mppa_buffer_t *buffer = (mppa_buffer_t *)handle;
    if (mppa_offload_write(mppa_accelerator, src, buffer->offset + offset, size, NULL) != 0) {
        assert(0 && "Failed write buffer\n");
        return false;
    }
    return true;
}

bool mppa_memory_copy_from_offset(void *handle, void *dst, size_t offset, size_t size)
{
    assert(handle != NULL);
    assert(mppa_accelerator != NULL);
    mppa_buffer_t *buffer = (mppa_buffer_t *)handle;
    if (mppa_offload_read(mppa_accelerator, dst, buffer->offset + offset, size, NULL) != 0) {
        assert(0 && "Failed read buffer\n");
        return false;
    }
    return true;
}

// Accelerator to accelerator copy of size bytes, synchronous. The ranges must not overlap.
bool mppa_memory_copy_device(void *dst_handle, size_t dst_offset, void *src_handle, size_t src_offset, size_t size)
{
    assert(dst_handle != NULL && src_handle != NULL);
    assert(master_sysqueue != NULL);
    mppa_buffer_t *dst = (mppa_buffer_t *)dst_handle;
    mppa_buffer_t *src = (mppa_buffer_t *)src_handle;
    if (mppa_offload_copy(master_sysqueue, dst->offset + dst_offset, src->offset + src_offset, size, NULL) != 0) {
        assert(0 && "Failed copy buffer\n");
        return false;
    }
    return true;
}

bool mppa_memory_fill_zero(void *handle, size_t size)
{
    void* tmp = calloc(size, 1);
    assert(tmp != NULL);
    bool res = mppa_memory_copy_to(handle, tmp, size);
    free(tmp);
    return res;
}

void* mppa_memory_data_pointer(void *handle)
{
    assert(handle != NULL);
    mppa_buffer_t *buffer = (mppa_buffer_t *)handle;
    return (void*)buffer->voffset;
}
