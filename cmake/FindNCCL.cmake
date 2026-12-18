# FindNCCL.cmake - Locate NCCL library and headers
#
# This module defines the following variables:
#   NCCL_FOUND          - True if the NCCL library and headers are found
#   NCCL_INCLUDE_DIRS   - The include directories for NCCL
#   NCCL_LIBRARIES      - The libraries to link against for NCCL
#   NCCL_VERSION        - The version string of NCCL (if available)
#   NCCL_VERSION_CODE   - NCCL's numeric version code (MNNPP)
#   NCCL::nccl          - Imported target for NCCL
#
# Required version: NCCL 2.25 or higher
#
# Usage:
#   find_package(NCCL 2.25)  # Requires 2.25+
#   find_package(NCCL)       # Any version (not recommended)
#
# Search honors NCCL_DIR (cache or environment), CMAKE_PREFIX_PATH, and the
# standard system locations (including a CUDA Toolkit bundled NCCL).

# Early return if target is already defined
if(TARGET NCCL::nccl)
    return()
endif()

set(_NCCL_LIBRARY_SUFFIXES
    lib
    lib64
    lib/${CMAKE_LIBRARY_ARCHITECTURE}
    .
)

# Locate the NCCL header file (nccl.h). The trailing "." lets NCCL_DIR point
# either at a prefix root or directly at the include directory.
find_path(NCCL_INCLUDE_DIR
    NAMES nccl.h
    HINTS ${NCCL_DIR} $ENV{NCCL_DIR} ${CMAKE_PREFIX_PATH}
    PATHS /usr/local/nccl /usr/local/cuda/nccl /opt/nccl
    PATH_SUFFIXES include include/nccl .
    DOC "NCCL include directory containing nccl.h"
)

# Locate the NCCL library. NCCL uses versioned sonames: libnccl.so.2,
# libnccl.so.2.x.x; find_library follows the unversioned link-time name.
find_library(NCCL_LIBRARY
    NAMES nccl
    HINTS ${NCCL_DIR} $ENV{NCCL_DIR} ${CMAKE_PREFIX_PATH}
    PATHS /usr/local/nccl /usr/local/cuda/nccl /opt/nccl
    PATH_SUFFIXES ${_NCCL_LIBRARY_SUFFIXES}
    DOC "NCCL library (libnccl.so)"
)
unset(_NCCL_LIBRARY_SUFFIXES)

# Version detection from nccl.h. Modern headers define NCCL_MAJOR, NCCL_MINOR,
# NCCL_PATCH and NCCL_VERSION_CODE; derive the version from either form.
if(NCCL_INCLUDE_DIR AND EXISTS "${NCCL_INCLUDE_DIR}/nccl.h")
    file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _NCCL_MAJOR_DEF
        REGEX "^#define[ \t]+NCCL_MAJOR[ \t]+[0-9]+" LIMIT_COUNT 1)
    file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _NCCL_MINOR_DEF
        REGEX "^#define[ \t]+NCCL_MINOR[ \t]+[0-9]+" LIMIT_COUNT 1)
    file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _NCCL_PATCH_DEF
        REGEX "^#define[ \t]+NCCL_PATCH[ \t]+[0-9]+" LIMIT_COUNT 1)
    file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _NCCL_CODE_DEF
        REGEX "^#define[ \t]+NCCL_VERSION_CODE[ \t]+[0-9]+" LIMIT_COUNT 1)

    if(_NCCL_MAJOR_DEF)
        string(REGEX REPLACE "^#define[ \t]+NCCL_MAJOR[ \t]+([0-9]+).*" "\\1"
            NCCL_VERSION_MAJOR "${_NCCL_MAJOR_DEF}")
    endif()
    if(_NCCL_MINOR_DEF)
        string(REGEX REPLACE "^#define[ \t]+NCCL_MINOR[ \t]+([0-9]+).*" "\\1"
            NCCL_VERSION_MINOR "${_NCCL_MINOR_DEF}")
    endif()
    if(_NCCL_PATCH_DEF)
        string(REGEX REPLACE "^#define[ \t]+NCCL_PATCH[ \t]+([0-9]+).*" "\\1"
            NCCL_VERSION_PATCH "${_NCCL_PATCH_DEF}")
    endif()
    if(_NCCL_CODE_DEF)
        string(REGEX REPLACE "^#define[ \t]+NCCL_VERSION_CODE[ \t]+([0-9]+).*" "\\1"
            NCCL_VERSION_CODE "${_NCCL_CODE_DEF}")
    endif()

    if(DEFINED NCCL_VERSION_MAJOR AND DEFINED NCCL_VERSION_MINOR AND DEFINED NCCL_VERSION_PATCH)
        set(NCCL_VERSION "${NCCL_VERSION_MAJOR}.${NCCL_VERSION_MINOR}.${NCCL_VERSION_PATCH}")
        if(NOT DEFINED NCCL_VERSION_CODE OR "${NCCL_VERSION_CODE}" STREQUAL "")
            math(EXPR NCCL_VERSION_CODE
                "${NCCL_VERSION_MAJOR} * 10000 + ${NCCL_VERSION_MINOR} * 100 + ${NCCL_VERSION_PATCH}")
        endif()
    elseif(NCCL_VERSION_CODE)
        # MNNPP -> M.NN.PP (e.g. 22507 -> 2.25.7)
        math(EXPR NCCL_VERSION_MAJOR "${NCCL_VERSION_CODE} / 10000")
        math(EXPR NCCL_VERSION_MINOR "(${NCCL_VERSION_CODE} % 10000) / 100")
        math(EXPR NCCL_VERSION_PATCH "${NCCL_VERSION_CODE} % 100")
        set(NCCL_VERSION "${NCCL_VERSION_MAJOR}.${NCCL_VERSION_MINOR}.${NCCL_VERSION_PATCH}")
    endif()
    unset(_NCCL_MAJOR_DEF)
    unset(_NCCL_MINOR_DEF)
    unset(_NCCL_PATCH_DEF)
    unset(_NCCL_CODE_DEF)
endif()

if(NCCL_INCLUDE_DIR)
    set(NCCL_INCLUDE_DIRS "${NCCL_INCLUDE_DIR}")
endif()
if(NCCL_LIBRARY)
    set(NCCL_LIBRARIES "${NCCL_LIBRARY}")
endif()

# Handle the QUIETLY and REQUIRED arguments
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(NCCL
    REQUIRED_VARS
        NCCL_LIBRARY
        NCCL_INCLUDE_DIR
    VERSION_VAR
        NCCL_VERSION
    FAIL_MESSAGE
        "NCCL not found. Set NCCL_DIR or CMAKE_PREFIX_PATH, or install NCCL 2.25+. See https://developer.nvidia.com/nccl for installation instructions."
)

# Create imported target NCCL::nccl
if(NCCL_FOUND AND NOT TARGET NCCL::nccl)
    add_library(NCCL::nccl UNKNOWN IMPORTED)
    set_target_properties(NCCL::nccl PROPERTIES
        IMPORTED_LOCATION "${NCCL_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}"
    )
    if(NCCL_VERSION)
        set_target_properties(NCCL::nccl PROPERTIES
            INTERFACE_NCCL_VERSION "${NCCL_VERSION}"
        )
    endif()
endif()

mark_as_advanced(NCCL_INCLUDE_DIR)
mark_as_advanced(NCCL_LIBRARY)
