# CMakeLists.txt per la directory test/
cmake_minimum_required(VERSION 3.10)

# Usa i target definiti nella directory src
if(TARGET fayasm)
    message(STATUS "Usando la libreria condivisa fayasm")
    set(FAYASM_TEST_LIBRARY fayasm)
elseif(TARGET fayasm_static)
    message(STATUS "Usando la libreria statica fayasm")
    set(FAYASM_TEST_LIBRARY fayasm_static)
else()
    message(FATAL_ERROR "Non è stata trovata la libreria fayasm. Assicurati di compilarla prima.")
endif()

# One executable per file: the main harness plus the parser-only stream tests.
# Every target is registered with CTest, from the source root so the harness
# finds wasm_samples/build instead of skipping its fixture tests.
function(fayasm_add_test target source)
    add_executable(${target} ${source})
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(${target} PRIVATE ${FAYASM_TEST_LIBRARY})
    add_test(NAME ${target} COMMAND ${target} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endfunction()

fayasm_add_test(fayasm_test_main main.c)
fayasm_add_test(fayasm_test_stream test_fa_wasm_stream.c)
fayasm_add_test(fayasm_test_stream_branches test_branches_fa_wasm_stream.c)

add_custom_target(check
    COMMAND fayasm_test_main
    COMMAND fayasm_test_stream
    COMMAND fayasm_test_stream_branches
    DEPENDS fayasm_test_main fayasm_test_stream fayasm_test_stream_branches
)
