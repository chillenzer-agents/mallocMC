cmake_minimum_required(VERSION 3.14...3.22)

# The policy matrix needs a CPU accelerator tag for every cell.  The option is
# opt-in, so turning one on here does not affect a normal build.
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(matrix_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${matrix_generated}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/generate.py")

execute_process(
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" --out "${matrix_generated}"
  RESULT_VARIABLE matrix_generate_result
  OUTPUT_VARIABLE matrix_generate_output
  ERROR_VARIABLE matrix_generate_error
)
if(NOT matrix_generate_result EQUAL 0)
  message(FATAL_ERROR "policy matrix generation failed:\n${matrix_generate_output}\n${matrix_generate_error}")
endif()
message(STATUS "${matrix_generate_output}")

include("${matrix_generated}/cells.cmake")

# Pending cells are compiled by the driver, never built here: their outcome is
# allowed to change when PR #2 lands.
foreach(cell IN LISTS MATRIX_PENDING_CELLS)
  if(cell IN_LIST MATRIX_COMPILE_CELLS)
    message(FATAL_ERROR "policy matrix: pending cell '${cell}' must not be an expected-compile target")
  endif()
endforeach()

# Build the combinations that are expected to compile as real executables.  A
# valid combination that stops compiling therefore fails the build.
set(matrix_compile_targets)
foreach(cell IN LISTS MATRIX_COMPILE_CELLS)
  string(REPLACE "." "_" target "matrix_${cell}")
  add_executable(${target} EXCLUDE_FROM_ALL "${matrix_generated}/cells/${cell}.cpp")
  target_link_libraries(${target} PRIVATE mallocMC alpaka::alpaka)
  set_target_properties(
    ${target}
    PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
  )
  list(APPEND matrix_compile_targets ${target})
endforeach()

# The expected-failure combinations must fail *and* with the documented
# diagnostic.  The driver compiles those cells itself with the same include
# paths and definitions that the executable targets get from alpaka.
if(NOT DEFINED alpaka_SOURCE_DIR)
  message(FATAL_ERROR "test/matrix needs the alpaka_SOURCE_DIR variable (CPM provides it).")
endif()
set(matrix_include_args)
foreach(include_dir IN ITEMS "${PROJECT_SOURCE_DIR}/include" "${alpaka_SOURCE_DIR}/include")
  list(APPEND matrix_include_args --include "${include_dir}")
endforeach()

get_target_property(matrix_alpaka_definitions alpaka::alpaka INTERFACE_COMPILE_DEFINITIONS)
set(matrix_define_args)
if(matrix_alpaka_definitions)
  foreach(definition IN LISTS matrix_alpaka_definitions)
    if(NOT definition MATCHES "\\$<")
      list(APPEND matrix_define_args --define "${definition}")
    endif()
  endforeach()
endif()

add_custom_target(
  policyMatrix
  COMMAND
    ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/verify.py" --cxx "${CMAKE_CXX_COMPILER}" ${matrix_include_args}
    ${matrix_define_args} --cells "${matrix_generated}/cells" --manifest "${matrix_generated}/manifest.csv" --objects
    "${CMAKE_CURRENT_BINARY_DIR}/objects" --only fail --only pending-on-pr2 --only pending-on-pr2-diagnostic
  DEPENDS ${matrix_compile_targets}
  COMMENT "Checking expected policy-matrix compile outcomes"
  VERBATIM
)
