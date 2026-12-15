# vulkanengine

The start of a Vulkan renderer in C++20: it opens a 1280x720 GLFW window and draws a triangle.

## Layout

- `src/main.cpp`: entry point.
- `src/vulkan/`: instance, swapchain, pipeline, command and renderer setup.
- `shaders/`: GLSL vertex and fragment shaders, compiled to SPIR-V by the build.

## Building

Needs CMake 3.20+, the [Vulkan SDK](https://vulkan.lunarg.com/) (including `glslc`), GLFW 3 and
GLM.

```sh
cmake -B build
cmake --build build
./build/MyVulkanEngine
```
