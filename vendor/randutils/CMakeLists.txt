# header-only: interface target exposing the vendor/ root so consumers
# can include via <randutils/randutils.hpp>
add_library(randutils INTERFACE)
add_library(vendor::randutils ALIAS randutils)

target_include_directories(randutils INTERFACE ..)
