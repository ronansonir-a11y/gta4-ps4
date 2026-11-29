# rexaudio - Audio subsystem library
# Audio processing and XMA decoding for Xbox 360 emulation

add_library(rexaudio OBJECT
    
    audio_driver.cpp
    audio_system.cpp
    xma_context.cpp
    xma_decoder.cpp
    xma_register_file.cpp
    # NOP backend (always available)
    nop/nop_audio_system.cpp
    # SDL backend
    sdl/sdl_audio_system.cpp
    sdl/sdl_audio_driver.cpp
    # (the PS4 uses the PS5 driver too: same sceAudioOut, with a queue)
    $<$<OR:$<BOOL:${PS5}>,$<BOOL:${PS4}>>:ps5/ps5_audio_driver.cpp>
    $<$<BOOL:${PS4}>:orbis/orbis_audio_driver.cpp>
    $<$<BOOL:${PS4}>:orbis/orbis_audio_system.cpp>
)
add_library(rex::audio ALIAS rexaudio)

if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    target_sources(rexaudio PRIVATE
        coreaudio/coreaudio_audio_system.cpp
        coreaudio/coreaudio_audio_driver.cpp
        coreaudio/coreaudio_output.cpp
    )
endif()

target_include_directories(rexaudio PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(rexaudio
    PUBLIC rexcore SDL3::SDL3
    PRIVATE libavcodec libavutil
)

# Allow Clang to auto-vectorize host audio conversion/mixing loops while
# keeping deterministic non-contracted IEEE-754 operations.
target_compile_options(rexaudio PRIVATE
    $<$<CXX_COMPILER_ID:Clang,AppleClang>:-ffp-model=precise>
    $<$<CXX_COMPILER_ID:Clang,AppleClang>:-ffp-contract=off>
)

if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    target_link_libraries(rexaudio PUBLIC
        "-framework AudioToolbox"
        "-framework CoreAudio"
    )
endif()

if(PS4 OR PS5)
    # [ps5 port] With the PS5 target, clang's implicit __va_list_tag from the
    # PCH and the one FFmpeg's <stdarg.h> use in this file don't unify
    # (va_list "__va_list_tag *" != "__va_list_tag *"): no PCH here.
    set_source_files_properties(xma_decoder.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
endif()
