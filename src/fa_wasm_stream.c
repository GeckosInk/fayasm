#include "fa_wasm_stream.h"
#include <stdlib.h>
#include <string.h> // For memset
#include <stdio.h>  // For NULL if not in stdlib.h for some compilers

// --- Helper LEB128 decoder ---

/* Strict 32-bit LEB128: at most five bytes, all inside the loaded body, and the
 * final byte may not carry bits outside the 32-bit value. Failure leaves the
 * PC and *value unchanged and reports zero bytes. */
static int stream_read_leb32(WasmInstructionStream* stream, int is_signed, uint32_t* value, uint32_t* bytes_read) {
    uint32_t result = 0;
    *bytes_read = 0;
    for (uint32_t count = 0; count < 5U; ++count) {
        if (stream->pc >= stream->bytecode_size || count >= stream->bytecode_size - stream->pc) {
            return -1; // Truncated
        }
        const uint8_t byte = stream->function_bytecode[stream->pc + count];
        const uint32_t shift = count * 7U;
        result |= (uint32_t)(byte & 0x7FU) << shift;
        if (byte & 0x80U) {
            continue;
        }
        if (count == 4U) {
            const uint8_t unused = is_signed ? (uint8_t)(byte & 0x78U) : (uint8_t)(byte & 0x70U);
            if (unused != 0 && !(is_signed && unused == 0x78U)) {
                return -1; // Value does not fit 32 bits
            }
        } else if (is_signed && (byte & 0x40U)) {
            result |= UINT32_MAX << (shift + 7U);
        }
        stream->pc += count + 1U;
        *bytes_read = count + 1U;
        *value = result;
        return 0;
    }
    return -1; // Too many continuation bytes
}


// --- Initialization and Cleanup ---

WasmInstructionStream* wasm_instruction_stream_init(WasmModule* module) {
    if (!module) {
        return NULL;
    }
    WasmInstructionStream* stream = (WasmInstructionStream*)malloc(sizeof(WasmInstructionStream));
    if (!stream) {
        return NULL;
    }
    stream->module = module;
    stream->current_function_idx = UINT32_MAX; // No function loaded initially
    stream->function_bytecode = NULL;
    stream->bytecode_size = 0;
    stream->pc = 0;
    stream->is_loaded = 0;
    return stream;
}

void wasm_instruction_stream_free(WasmInstructionStream* stream) {
    if (!stream) {
        return;
    }
    wasm_instruction_stream_unload_current_function(stream);
    free(stream);
}

// --- Loading and Unloading Function Bytecode ---

int wasm_instruction_stream_load_function(WasmInstructionStream* stream, uint32_t function_idx) {
    if (!stream || !stream->module) {
        return -1;
    }
    if (function_idx >= stream->module->num_functions) {
        return -1; // Invalid function index
    }

    // If the same function is already loaded, just reset PC (or do nothing based on desired behavior)
    if (stream->is_loaded && stream->current_function_idx == function_idx) {
        stream->pc = 0;
        return 0; // Success, already loaded
    }

    // Unload any currently loaded function
    if (stream->is_loaded) {
        wasm_instruction_stream_unload_current_function(stream);
    }

    // Load the new function's bytecode using the provided fa_wasm function
    stream->function_bytecode = wasm_load_function_body(stream->module, function_idx);
    if (!stream->function_bytecode) {
        stream->is_loaded = 0;
        return -1; // Failed to load function body
    }

    stream->bytecode_size = stream->module->functions[function_idx].body_size; //
    stream->current_function_idx = function_idx;
    stream->pc = 0; // Reset PC to the beginning of the new function
    stream->is_loaded = 1;
    
    return 0; // Success
}

void wasm_instruction_stream_unload_current_function(WasmInstructionStream* stream) {
    if (stream && stream->is_loaded && stream->function_bytecode) {
        free(stream->function_bytecode);
        stream->function_bytecode = NULL;
    }
    if (stream) {
        stream->bytecode_size = 0;
        stream->pc = 0;
        stream->current_function_idx = UINT32_MAX;
        stream->is_loaded = 0;
    }
}

// --- Instruction Pointer, Fetching, and Navigation ---

WasmOpcode wasm_instruction_stream_peek_opcode(WasmInstructionStream* stream) {
    if (!stream || !stream->is_loaded || stream->pc >= stream->bytecode_size) {
        // Consider a more robust error reporting mechanism for a real VM
        return 0xFF; // Example: Return an invalid opcode or handle error
    }
    return stream->function_bytecode[stream->pc];
}

int wasm_instruction_stream_read_byte(WasmInstructionStream* stream, uint8_t* byte) {
    if (!stream || !stream->is_loaded || !byte) {
        return -1;
    }
    if (stream->pc >= stream->bytecode_size) {
        return -1; // PC out of bounds
    }
    *byte = stream->function_bytecode[stream->pc];
    stream->pc++;
    return 0;
}

int wasm_instruction_stream_advance_pc(WasmInstructionStream* stream, uint32_t num_bytes) {
    if (!stream || !stream->is_loaded) {
        return -1;
    }
    if (num_bytes > stream->bytecode_size - stream->pc) { // pc never exceeds the size
        return -1; // New PC would be out of bounds
    }
    stream->pc += num_bytes;
    return 0;
}

int wasm_instruction_stream_set_pc(WasmInstructionStream* stream, uint32_t offset) {
    if (!stream || !stream->is_loaded) {
        return -1;
    }
    if (offset >= stream->bytecode_size) {
        return -1; // Offset out of bounds
    }
    stream->pc = offset;
    return 0;
}

int wasm_instruction_stream_read_uleb128(WasmInstructionStream* stream, uint32_t* value, uint32_t* bytes_read) {
    if (!stream || !stream->is_loaded || !value || !bytes_read) {
        return -1;
    }
    return stream_read_leb32(stream, 0, value, bytes_read);
}

int wasm_instruction_stream_read_sleb128(WasmInstructionStream* stream, int32_t* value, uint32_t* bytes_read) {
    if (!stream || !stream->is_loaded || !value || !bytes_read) {
        return -1;
    }
    uint32_t bits = 0;
    if (stream_read_leb32(stream, 1, &bits, bytes_read) != 0) {
        return -1;
    }
    memcpy(value, &bits, sizeof(bits));
    return 0;
}

// --- Address Mapping and Information ---

int wasm_get_function_details_from_global_offset(WasmModule* module, off_t global_code_offset, uint32_t* out_function_idx, uint32_t* out_offset_in_function) {
    if (!module || !module->functions || !out_function_idx || !out_offset_in_function) {
        return -1;
    }

    for (uint32_t i = 0; i < module->num_functions; ++i) {
        WasmFunction* func = &module->functions[i]; //
        // body_offset is the start of the function (including its size ULEB) in the Code section payload
        // body_size is the size of the actual code and locals.
        // The question is if global_code_offset refers to an offset within the file or within the concatenated
        // function bodies. The `body_offset` in `WasmFunction` as per `fa_wasm.c` is the offset
        // from the start of the file to the function's code.

        if (global_code_offset >= func->body_offset && 
            global_code_offset < (func->body_offset + func->body_size)) {
            *out_function_idx = i;
            *out_offset_in_function = (uint32_t)(global_code_offset - func->body_offset);
            return 0; // Found
        }
    }
    return -1; // Not found
}

uint32_t wasm_instruction_stream_get_current_function_idx(WasmInstructionStream* stream) {
    if (stream && stream->is_loaded) {
        return stream->current_function_idx;
    }
    return UINT32_MAX; // Or some other indicator for "not loaded"
}

uint32_t wasm_instruction_stream_get_pc_offset(WasmInstructionStream* stream) {
    if (stream && stream->is_loaded) {
        return stream->pc;
    }
    return 0; 
}

off_t wasm_instruction_stream_get_global_pc_offset(WasmInstructionStream* stream) {
    if (!stream || !stream->is_loaded || !stream->module || stream->current_function_idx >= stream->module->num_functions) {
        return (off_t)-1;
    }
    
    // Get the base offset of the current function's body in the file
    off_t function_base_offset_in_file = stream->module->functions[stream->current_function_idx].body_offset;
    
    return function_base_offset_in_file + stream->pc;
}
