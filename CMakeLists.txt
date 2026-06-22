cmake_minimum_required(VERSION 3.21)

if(NOT UNIX OR APPLE)
    message(FATAL_ERROR "QtYoloSystem supports WSL/Linux only.")
endif()

project(QtYoloSystem VERSION 1.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Qt6 6.5 REQUIRED COMPONENTS Widgets Sql)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)

set(_qtyolo_local_uv "${CMAKE_SOURCE_DIR}/.tools/uv/uv")
if(EXISTS "${_qtyolo_local_uv}")
    set(QTYOLO_UV_EXECUTABLE "${_qtyolo_local_uv}" CACHE FILEPATH
        "uv executable used to prepare the Python environment")
else()
    find_program(QTYOLO_UV_EXECUTABLE NAMES uv)
endif()
if(NOT QTYOLO_UV_EXECUTABLE)
    set(QTYOLO_UV_EXECUTABLE uv)
    message(STATUS
        "uv was not found during configuration; the C++ application can still be built. "
        "Install uv before building QtYoloPythonEnvironment.")
endif()

add_custom_target(QtYoloPythonEnvironment
    COMMAND "${CMAKE_COMMAND}" -E env
        "UV_CACHE_DIR=${CMAKE_SOURCE_DIR}/.uv-cache"
        "UV_PROJECT_ENVIRONMENT=${CMAKE_SOURCE_DIR}/.venv"
        "${QTYOLO_UV_EXECUTABLE}" sync --frozen
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Preparing the locked CPU-only Python environment with uv"
    VERBATIM
)

qt_add_executable(QtYoloSystem
    src/main.cpp
    src/mainwindow.cpp src/mainwindow.h
    src/database/databasemanager.cpp src/database/databasemanager.h
    src/dataset/datasetmanager.cpp src/dataset/datasetmanager.h
    src/annotation/annotationview.cpp src/annotation/annotationview.h
    src/process/processmanager.cpp src/process/processmanager.h
    src/infer/onnxdetector.cpp src/infer/onnxdetector.h
    src/widgets/imagepreview.cpp src/widgets/imagepreview.h
    src/utils/runtimepaths.cpp src/utils/runtimepaths.h
)

target_link_libraries(QtYoloSystem PRIVATE
    Qt6::Widgets
    Qt6::Sql
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
    opencv_dnn
)
target_compile_definitions(QtYoloSystem PRIVATE
    QT_NO_KEYWORDS
    QTYOLO_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

if(BUILD_TESTING)
    find_package(Qt6 6.5 REQUIRED COMPONENTS Test)

    qt_add_executable(QtYoloTests
        tests/test_core.cpp
        src/database/databasemanager.cpp src/database/databasemanager.h
        src/dataset/datasetmanager.cpp src/dataset/datasetmanager.h
        src/utils/runtimepaths.cpp src/utils/runtimepaths.h
        src/process/processmanager.cpp src/process/processmanager.h
        src/infer/onnxdetector.cpp src/infer/onnxdetector.h
        src/widgets/imagepreview.cpp src/widgets/imagepreview.h
        src/annotation/annotationview.cpp src/annotation/annotationview.h
    )
    target_include_directories(QtYoloTests PRIVATE src)
    target_link_libraries(QtYoloTests PRIVATE
        Qt6::Test Qt6::Sql Qt6::Widgets
        opencv_core opencv_imgproc opencv_imgcodecs opencv_dnn
    )
    target_compile_definitions(QtYoloTests PRIVATE QT_NO_KEYWORDS QTYOLO_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME QtYoloTests COMMAND QtYoloTests)
    set_tests_properties(QtYoloTests PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
    )

    qt_add_executable(QtYoloInferSmoke
        tests/infer_smoke.cpp
        src/infer/onnxdetector.cpp src/infer/onnxdetector.h
    )
    target_link_libraries(QtYoloInferSmoke PRIVATE
        Qt6::Widgets
        opencv_core
        opencv_imgproc
        opencv_imgcodecs
        opencv_dnn
    )
    target_compile_definitions(QtYoloInferSmoke PRIVATE QT_NO_KEYWORDS)
endif()

install(TARGETS QtYoloSystem RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY python DESTINATION ${CMAKE_INSTALL_DATADIR}/QtYoloSystem)
install(FILES pyproject.toml uv.lock DESTINATION ${CMAKE_INSTALL_DATADIR}/QtYoloSystem)
