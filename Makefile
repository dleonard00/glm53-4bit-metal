CXX := clang++
OBJCXX := clang++

CXXFLAGS := -std=c++20 -O3 -mcpu=apple-m4 -fno-exceptions -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -I./native -I./src
OBJCXXFLAGS := -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I./native
LDFLAGS := -framework Metal -framework Foundation -lpthread

BUILD_DIR := build
NATIVE_OBJ := $(BUILD_DIR)/metal_bridge.o
METALLIB := $(BUILD_DIR)/glm53_4bit.metallib
METAL_SRC := metal/kernels_glm53_4bit.metal
METAL_HDR := metal/common.metal metal/kernels_r4.metal metal/kernels_r6.metal metal/kernels_r8.metal
HAS_METAL := $(shell xcrun -sdk macosx -find metal >/dev/null 2>&1 && echo 1 || echo 0)

.PHONY: all binaries metallib clean

ifeq ($(HAS_METAL),1)
all: metallib binaries
else
all: binaries
endif

binaries: $(BUILD_DIR)/glm53-test $(BUILD_DIR)/libglm53_metal.dylib $(BUILD_DIR)/glm53-http

metallib: $(METALLIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(NATIVE_OBJ): native/metal_bridge.mm native/metal_bridge.h | $(BUILD_DIR)
	$(OBJCXX) $(OBJCXXFLAGS) -c native/metal_bridge.mm -o $@

$(METALLIB): $(METAL_SRC) $(METAL_HDR) | $(BUILD_DIR)
	xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math -I./metal -c $(METAL_SRC) -o $(BUILD_DIR)/glm53_4bit.air
	xcrun -sdk macosx metallib $(BUILD_DIR)/glm53_4bit.air -o $@
	rm -f $(BUILD_DIR)/glm53_4bit.air

$(BUILD_DIR)/glm53-test: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/prefix_cache.hpp src/sampler.hpp native/metal_bridge.h $(NATIVE_OBJ) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/test_main.cpp $(NATIVE_OBJ) $(LDFLAGS) -o $@

$(BUILD_DIR)/libglm53_metal.dylib: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/prefix_cache.hpp src/sampler.hpp native/metal_bridge.h $(NATIVE_OBJ) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC src/c_api.cpp $(NATIVE_OBJ) $(LDFLAGS) -o $@

$(BUILD_DIR)/glm53-http: src/http_server.cpp src/bpe_detok.hpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/prefix_cache.hpp src/sampler.hpp native/metal_bridge.h $(NATIVE_OBJ) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/http_server.cpp $(NATIVE_OBJ) $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)
