# A host that already carries Geant4 (Athena keeps one copy in its own hub
# library) must not get a second one: two copies in one process register the
# same Geant4 factories twice and hand objects across ODR boundaries, which
# aborts or bus errors inside the cascade. Leave the symbols undefined so the
# loader binds them to the host copy.
option(
    ACTS_FATRAS_GEANT4_HOST_GEANT4
    "Take Geant4 from the host process instead of linking the archives"
    OFF
)

set(_fatras_geant4_sources
    src/Geant4Decay.cpp
    src/PDGtoG4Converter.cpp
    src/G4HadronicInteraction.cpp
    src/StandardInteractionsWithG4Hadronic.cpp
)
if(NOT ACTS_FATRAS_GEANT4_HOST_GEANT4)
    # Only the bootstrap path of the model needs a detector construction, and
    # only a process that owns Geant4 has one.
    list(APPEND _fatras_geant4_sources src/DummyDetectorConstruction.cpp)
endif()

acts_add_library(
    FatrasGeant4
    SHARED
    ${_fatras_geant4_sources}
    ACTS_INCLUDE_FOLDER include/ActsFatras
)
target_compile_definitions(ActsFatrasGeant4 PUBLIC ${Geant4_DEFINITIONS})
target_include_directories(
    ActsFatrasGeant4
    SYSTEM
    PUBLIC ${Geant4_INCLUDE_DIRS}
)
target_include_directories(
    ActsFatrasGeant4
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(ACTS_FATRAS_GEANT4_HOST_GEANT4)
    # CLHEP stays a shared dependency: the host provides its own Geant4, and
    # CLHEP is shared everywhere, so linking it introduces no second copy.
    set(_clhep_libraries)
    foreach(_lib ${Geant4_LIBRARIES})
        if(_lib MATCHES "CLHEP")
            list(APPEND _clhep_libraries ${_lib})
        endif()
    endforeach()
    target_link_libraries(ActsFatrasGeant4 PUBLIC Acts::Fatras ${_clhep_libraries})
    target_compile_definitions(ActsFatrasGeant4 PRIVATE ACTS_FATRAS_GEANT4_HOST_GEANT4=1)
else()
    target_link_libraries(ActsFatrasGeant4 PUBLIC Acts::Fatras ${Geant4_LIBRARIES})
endif()

acts_compile_headers(FatrasGeant4 GLOB include/**/*.hpp)

install(
    TARGETS ActsFatrasGeant4
    EXPORT ActsFatrasTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
