# Native Zig Vulkan backend

The top-level `zig build` compiles the Vulkan 1.1 shaders with `glslangValidator`
and embeds the resulting SPIR-V in `zord-engine`. Zig 0.17.1 translates the
Khronos headers for ABI declarations; no C implementation, Python process, or
`libzord_vk` shim is used by the executable. Install the Vulkan headers and
`glslangValidator` at build time (or pass `-Dvulkan-include=DIR` and
`-Dglslang=EXE`). `VULKAN_SDK` can also supply the headers. Apple Silicon
builds still use Xcode's Metal toolchain for the separate Metal backend.
Use `zig build -Dvulkan=false` for a Metal-only build without Vulkan SDK
headers, shader compiler, driver, or loader.

At runtime the Vulkan backend opens the system loader (`libvulkan.so.1`,
`vulkan-1.dll` from System32, or `libvulkan.1.dylib`) dynamically. It requires a
Vulkan GPU with compute BASIC, SHUFFLE and ARITHMETIC subgroup ops and host-visible memory.
The executable can start without the Vulkan loader; requesting Vulkan in this
case is an error. On macOS, install the Vulkan loader and MoltenVK for explicit
Vulkan selection. If normal discovery finds no compatible device, the macOS
build can retry with the Homebrew MoltenVK manifest (`-Dmoltenvk-icd=PATH`),
without overriding explicit driver-selection environment variables.

The native model path is serial B=1 Nano-EXL3 Qwen4 text inference with the
matching HPLE table and a BF16 head (`--lm-head-bits 16`). It supports greedy
or full-logits output, and requires the device's indexed EXL3 compute path.
Weights are copied to Vulkan buffers; devices must have enough memory and
storage-buffer range for the head shards, each expert slab, and the requested
context. No Metal-specific fast path, smaller head, multi-request batch, or
CPU model fallback is substituted. Numerics are not promised to be bit-identical
across hardware and APIs.

- `zig build test-vulkan`: embedded SPIR-V smoke test. This intentionally
  fails if no supported GPU/ICD is available.
- To include the full Nano test, set `ZORD_VULKAN_QWEN4_CHECKPOINT` and
  `ZORD_NANO_HPLE` to the Nano-EXL3 checkpoint directory and its matching
  `layer_1_ple_3.0bpw.hple`, then run `zig build test-vulkan -Doptimize=ReleaseFast`.
- `zig build test-compile -Dtarget=x86_64-linux-gnu` and `zig build
  test-compile -Dtarget=x86_64-windows-gnu` cross-compile the test suites
  without executing them. Cross-builds from macOS can use host Vulkan headers
  and `glslangValidator`; no target Vulkan loader is needed to link.
- The standalone `zord_vk` library retains its existing C ABI and external
  SPIR-V assets. Run its suites from `zord_engine/vulkan/` with
  `zig build test test-gpu`.
