cmake_minimum_required(VERSION 3.24)

set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "" FORCE)
set(CMAKE_OSX_DEPLOYMENT_TARGET 14.0 CACHE STRING "" FORCE)

project(obs-mac-matting VERSION 0.2.0 LANGUAGES CXX)

if(NOT APPLE)
  message(FATAL_ERROR "obs-mac-matting is macOS-only. On Linux use https://github.com/ale200x/obs-ai-matting")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Dependencies (scripts/fetch-deps.sh puts them in deps/)
set(OBS_APP "/Applications/OBS.app" CACHE PATH "OBS.app to link libobs from")
set(OBS_SOURCE_DIR "${CMAKE_SOURCE_DIR}/deps/obs-studio-33.0.3" CACHE PATH "obs-studio sources (libobs headers)")
set(ORT_DIR "${CMAKE_SOURCE_DIR}/deps/onnxruntime-osx-arm64-1.32.0" CACHE PATH "ONNX Runtime macOS arm64 release")

foreach(p "${OBS_APP}/Contents/Frameworks/libobs.framework" "${OBS_SOURCE_DIR}/libobs/obs-module.h"
          "${ORT_DIR}/include/onnxruntime_cxx_api.h")
  if(NOT EXISTS "${p}")
    message(FATAL_ERROR "Missing ${p} - run scripts/fetch-deps.sh (and install OBS Studio)")
  endif()
endforeach()

# libobs headers include SIMDe on ARM (brew install simde)
find_path(SIMDE_INCLUDE_DIR simde/x86/sse2.h HINTS /opt/homebrew/include /usr/local/include)
if(NOT SIMDE_INCLUDE_DIR)
  message(FATAL_ERROR "SIMDe headers not found - brew install simde")
endif()

file(GLOB ORT_DYLIB "${ORT_DIR}/lib/libonnxruntime.*.*.*.dylib")
# Bundled under a private name so it cannot collide with another plugin's ONNX Runtime.
set(ORT_BUNDLED_NAME "libomm-onnxruntime.dylib")

add_library(obs-mac-matting MODULE src/plugin-main.cpp)
target_compile_definitions(obs-mac-matting PRIVATE PLUGIN_VERSION="${PROJECT_VERSION}")
target_compile_options(obs-mac-matting PRIVATE -Wall -Wno-unused-parameter)
target_include_directories(obs-mac-matting PRIVATE
  "${CMAKE_SOURCE_DIR}/cmake" "${OBS_SOURCE_DIR}/libobs" "${ORT_DIR}/include" "${SIMDE_INCLUDE_DIR}")
target_link_options(obs-mac-matting PRIVATE "-F${OBS_APP}/Contents/Frameworks")
target_link_libraries(obs-mac-matting PRIVATE "-framework libobs" "${ORT_DIR}/lib/libonnxruntime.dylib")

set_target_properties(obs-mac-matting PROPERTIES
  BUNDLE TRUE
  BUNDLE_EXTENSION plugin
  MACOSX_BUNDLE_INFO_PLIST "${CMAKE_SOURCE_DIR}/cmake/Info.plist.in"
  BUILD_RPATH "@loader_path/../Frameworks;@executable_path/../Frameworks"
  INSTALL_RPATH "@loader_path/../Frameworks;@executable_path/../Frameworks"
  BUILD_WITH_INSTALL_RPATH TRUE)

set(BUNDLE_DIR "$<TARGET_BUNDLE_DIR:obs-mac-matting>")
add_custom_command(TARGET obs-mac-matting POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${BUNDLE_DIR}/Contents/Frameworks" "${BUNDLE_DIR}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/data" "${BUNDLE_DIR}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E copy "${ORT_DYLIB}" "${BUNDLE_DIR}/Contents/Frameworks/${ORT_BUNDLED_NAME}"
  COMMAND ${CMAKE_COMMAND} -E copy "${ORT_DIR}/LICENSE" "${BUNDLE_DIR}/Contents/Resources/LICENSE-onnxruntime.txt"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/LICENSE" "${BUNDLE_DIR}/Contents/Resources/LICENSE.txt"
  COMMAND install_name_tool -id "@rpath/${ORT_BUNDLED_NAME}" "${BUNDLE_DIR}/Contents/Frameworks/${ORT_BUNDLED_NAME}"
  COMMAND install_name_tool -change "@rpath/libonnxruntime.1.dylib" "@rpath/${ORT_BUNDLED_NAME}" "$<TARGET_FILE:obs-mac-matting>"
  COMMAND codesign --force --sign - "${BUNDLE_DIR}/Contents/Frameworks/${ORT_BUNDLED_NAME}"
  COMMAND codesign --force --sign - "${BUNDLE_DIR}"
  VERBATIM)

# `cmake --install build` -> the current user's OBS plugin folder (no sudo)
install(DIRECTORY "${CMAKE_BINARY_DIR}/obs-mac-matting.plugin"
  DESTINATION "$ENV{HOME}/Library/Application Support/obs-studio/plugins"
  USE_SOURCE_PERMISSIONS)

# Benchmark tool (not shipped)
add_executable(omm-bench EXCLUDE_FROM_ALL tools/bench.cpp)
target_include_directories(omm-bench PRIVATE "${ORT_DIR}/include")
target_link_libraries(omm-bench PRIVATE "${ORT_DIR}/lib/libonnxruntime.dylib")
set_target_properties(omm-bench PROPERTIES BUILD_RPATH "${ORT_DIR}/lib")
