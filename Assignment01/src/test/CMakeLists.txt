add_executable(minirt-test minirt_test.cpp)

target_link_libraries(minirt-test PUBLIC minirt)

#install(TARGETS minirt-test DESTINATION bin/minirt)

add_executable(minirt-test-omp minirt_test.cpp)

target_compile_options(minirt-test-omp PRIVATE
    -Xpreprocessor -fopenmp
)

target_include_directories(minirt-test-omp PRIVATE
    "${LIBOMP_ROOT}/include"
)

target_link_libraries(minirt-test-omp PRIVATE
    minirt
    "${LIBOMP_ROOT}/lib/libomp.dylib"
)
