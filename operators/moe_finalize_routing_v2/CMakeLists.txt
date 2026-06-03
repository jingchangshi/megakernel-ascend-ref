# First call mk_add_operator for kernel compilation
mk_add_operator(moe_finalize_routing_v2 vec)

# Add tiling.cpp to mk_operators library sources
#target_sources(mk_operators
#    PRIVATE
#        ${CMAKE_CURRENT_SOURCE_DIR}/kernel/moe_finalize_routing_v2_tiling.cpp
#)