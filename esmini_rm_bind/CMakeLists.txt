cmake_minimum_required(VERSION 3.15)
project(esmini_rm_bind CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Path to a checkout of https://github.com/esmini/esmini (only Modules/RoadManager
# + Modules/CommonMini + externals/pugixml + externals/fmt are actually built --
# nothing that needs OpenSceneGraph/OSI/SUMO). Override with -DESMINI_SRC=...
set(ESMINI_SRC
    "/home/a/esmini"
    CACHE PATH "Path to esmini source checkout")

set(RM_DIR ${ESMINI_SRC}/EnvironmentSimulator/Modules/RoadManager)
set(CM_DIR ${ESMINI_SRC}/EnvironmentSimulator/Modules/CommonMini)
set(PUGI_DIR ${ESMINI_SRC}/externals/pugixml)
set(YAML_DIR ${ESMINI_SRC}/externals/yaml)

add_subdirectory(${ESMINI_SRC}/externals/fmt fmt-build)

add_library(pugixml_lib STATIC ${PUGI_DIR}/pugixml.cpp)
target_include_directories(pugixml_lib PUBLIC ${PUGI_DIR})

add_library(
    CommonMini STATIC
    ${CM_DIR}/CommonMini.cpp
    ${CM_DIR}/UDP.cpp
    ${CM_DIR}/version.cpp
    ${CM_DIR}/logger.cpp
    ${CM_DIR}/Config.cpp
    ${CM_DIR}/ConfigParser.cpp
    ${CM_DIR}/EnumConfig.cpp
    ${YAML_DIR}/yaml.cpp)
target_include_directories(CommonMini PUBLIC ${CM_DIR} ${YAML_DIR})
target_link_libraries(CommonMini PUBLIC fmt::fmt)
if(NOT MSVC)
    target_link_libraries(CommonMini PRIVATE dl)
endif()

add_library(
    RoadManager STATIC
    ${RM_DIR}/RoadManager.cpp
    ${RM_DIR}/odrSpiral.cpp
    ${RM_DIR}/LaneIndependentRouter.cpp)
target_include_directories(RoadManager PUBLIC ${RM_DIR})
target_link_libraries(RoadManager PRIVATE CommonMini pugixml_lib fmt::fmt)

find_package(pybind11 REQUIRED)
pybind11_add_module(esmini_rm connectivity_bind.cpp)
target_link_libraries(esmini_rm PRIVATE RoadManager CommonMini pugixml_lib)
