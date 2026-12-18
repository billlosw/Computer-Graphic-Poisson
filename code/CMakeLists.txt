cmake_minimum_required(VERSION 3.20)
project(poisson_image_editing LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include(CTest)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen/Eigen/Core" OR
   NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/opencv/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init --recursive from the repository root.")
endif()

add_library(image_dependencies INTERFACE)
target_include_directories(image_dependencies SYSTEM INTERFACE third_party/eigen)

# Limit OpenCV to local PNG/JPEG processing and avoid downloading optional components.
set(BUILD_LIST "core,imgproc,imgcodecs" CACHE STRING "")
set(OPENCV_PYTHON_SKIP_DETECTION ON)
foreach(option BUILD_SHARED_LIBS BUILD_WITH_STATIC_CRT BUILD_TESTS BUILD_PERF_TESTS
        BUILD_opencv_apps WITH_IPP WITH_ITT WITH_FFMPEG WITH_MSMF WITH_OPENEXR
        WITH_OPENJPEG WITH_WEBP WITH_TIFF WITH_ADE WITH_OPENCL WITH_OBSENSOR)
    set(${option} OFF CACHE BOOL "")
endforeach()
add_subdirectory(third_party/opencv EXCLUDE_FROM_ALL)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(image_dependencies SYSTEM INTERFACE
    "${CMAKE_CURRENT_BINARY_DIR}"
    third_party/opencv/modules/core/include
    third_party/opencv/modules/imgproc/include
    third_party/opencv/modules/imgcodecs/include)
target_link_libraries(image_dependencies INTERFACE opencv_imgcodecs opencv_imgproc opencv_core)

add_library(poisson_core STATIC src/image/image_io.cpp
    src/poisson/domain.cpp src/poisson/assembly.cpp src/poisson/reconstruction.cpp
    src/solver/direct.cpp src/solver/gauss_seidel.cpp src/solver/conjugate_gradient.cpp src/solver/ssor.cpp
    src/solver/multigrid.cpp
    src/editing/cloning.cpp src/editing/editing.cpp
    src/image/color.cpp src/editing/color_editing.cpp src/editing/texture_flattening.cpp
    src/editing/illumination.cpp src/editing/seamless_tiling.cpp)
target_include_directories(poisson_core PUBLIC src)
target_link_libraries(poisson_core PUBLIC image_dependencies)
add_executable(poisson_fusion src/main.cpp)
target_link_libraries(poisson_fusion PRIVATE poisson_core)
if(BUILD_TESTING)
    function(poisson_test name)
        add_executable(test_${name} tests/${name}.cpp)
        target_link_libraries(test_${name} PRIVATE poisson_core)
        add_test(NAME ${name} COMMAND test_${name})
    endfunction()
    poisson_test(image_io)
    poisson_test(assembly)
    poisson_test(iterative)
    poisson_test(preconditioner)
    poisson_test(multigrid)
    add_executable(solver_comparison tests/solver_comparison.cpp)
    target_link_libraries(solver_comparison PRIVATE poisson_core)
    target_compile_definitions(solver_comparison PRIVATE SAMPLE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
    add_test(NAME solver_comparison COMMAND solver_comparison)
    poisson_test(reconstruction)
    poisson_test(cloning)
    add_executable(test_editing tests/editing.cpp)
    target_link_libraries(test_editing PRIVATE poisson_core)
    foreach(operation flatten illuminate tile recolor decolor)
        add_test(NAME ${operation} COMMAND test_editing ${operation})
    endforeach()
    add_test(NAME cli_guard COMMAND ${CMAKE_COMMAND}
        -DPROGRAM=$<TARGET_FILE:poisson_fusion> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.cmake)
    add_test(NAME cli_help COMMAND poisson_fusion --help)
    set_tests_properties(cli_help PROPERTIES PASS_REGULAR_EXPRESSION "source.jpg target.jpg mask.png out.jpg mode")
    add_test(NAME cli_bad_arguments COMMAND poisson_fusion)
    set_tests_properties(cli_bad_arguments PROPERTIES WILL_FAIL TRUE)
endif()
