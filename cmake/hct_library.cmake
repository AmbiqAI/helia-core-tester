# Applies the run's optimization options to the library target a profile names. The options must reach
# the code the kernels compile from, so the target must compile its own sources: an ALIAS resolves to
# its target, while an INTERFACE library or a static wrapper of other targets' objects is refused.
function(hct_library_compile_options target options)
  get_target_property(_aliased ${target} ALIASED_TARGET)
  if(_aliased)
    set(target ${_aliased})
  endif()
  get_target_property(_type ${target} TYPE)
  if(NOT _type MATCHES "^(STATIC_LIBRARY|SHARED_LIBRARY|OBJECT_LIBRARY)$")
    message(FATAL_ERROR "HCT_LIBRARY_TARGET ${target} is a ${_type}; a profile's build target must be a "
                        "static, shared or object library that compiles the kernels")
  endif()
  get_target_property(_sources ${target} SOURCES)
  set(_own "")
  foreach(_source IN LISTS _sources)
    if(NOT _source MATCHES "^\\$<TARGET_OBJECTS:")
      list(APPEND _own "${_source}")
    endif()
  endforeach()
  if(_own STREQUAL "")
    message(FATAL_ERROR "HCT_LIBRARY_TARGET ${target} compiles no sources of its own, so the run's options "
                        "would not reach the kernels; name the target that compiles them")
  endif()
  if(NOT options STREQUAL "")
    separate_arguments(_options UNIX_COMMAND "${options}")
    target_compile_options(${target} PRIVATE ${_options})
  endif()
endfunction()
