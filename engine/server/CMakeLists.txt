# The serving layer (docs/upstream/serving.md): glm54_rank --mode serve.
add_executable(glm54_rank main.cpp cmd.cpp serve.cpp disk.cpp)
target_link_libraries(glm54_rank PRIVATE glm_model)
