# The extension declib._core. It is written next to the Python sources so
# that the package can be used in place with PYTHONPATH=<source>/python.
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND ${Python_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
                OUTPUT_VARIABLE _pybind11_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${Python_EXECUTABLE} -c "import petsc4py; print(petsc4py.get_include())"
                OUTPUT_VARIABLE _petsc4py_include OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED HINTS ${_pybind11_dir})

pybind11_add_module(_core MODULE src/core.cpp)
target_include_directories(_core PRIVATE ${_petsc4py_include})
target_link_libraries(_core PRIVATE DecLib::declib)
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/declib)
install(TARGETS _core LIBRARY DESTINATION declib)

if(DECLIB_BUILD_TESTS)
  add_test(NAME python_tests
           COMMAND ${Python_EXECUTABLE} -m pytest -q -rs ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  add_test(NAME example_quickstart_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/quickstart.py)
  add_test(NAME example_mixed_poisson_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/mixed_poisson.py)
  add_test(NAME example_curvilinear_mixed_poisson_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/curvilinear_mixed_poisson.py)
  add_test(NAME example_mgd_cross_paired_poisson_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/mgd_cross_paired_poisson.py)
  add_test(NAME example_nonlinear_poisson_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/nonlinear_poisson.py)
  add_test(NAME example_inverse_coefficient_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/inverse_coefficient.py)
  add_test(NAME example_explicit_advection_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/explicit_advection.py)
  add_test(NAME example_hydrostatic_balance_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/hydrostatic_balance.py)
  add_test(NAME example_trisk_shallow_water_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/trisk_shallow_water.py)
  add_test(NAME example_checkpoint_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/checkpoint.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  # Plots the heat.h5 written by example_checkpoint_py.
  add_test(NAME example_plot_checkpoint_py
           COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/plot_checkpoint.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(example_checkpoint_py PROPERTIES FIXTURES_SETUP heat_h5)
  set_tests_properties(example_plot_checkpoint_py PROPERTIES FIXTURES_REQUIRED heat_h5)
  set_tests_properties(python_tests example_quickstart_py example_mixed_poisson_py example_nonlinear_poisson_py
                       example_inverse_coefficient_py example_curvilinear_mixed_poisson_py example_mgd_cross_paired_poisson_py
                       example_explicit_advection_py example_hydrostatic_balance_py
                       example_trisk_shallow_water_py
                       example_checkpoint_py example_plot_checkpoint_py PROPERTIES
                       ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}:$ENV{PYTHONPATH};OMP_NUM_THREADS=1")
endif()
