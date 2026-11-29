# GPU-Driven Milestone 3 (Two-Pass Reversed-Z Hi-Z & Multi-Draw Indirect) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver Milestone 3 of [2026-11-28-gpu-driven-occlusion-design.md](file:///D:/Games/vcs-agent/docs/superpowers/specs/2026-11-28-gpu-driven-occlusion-design.md): (1) compute-readable `D32F` scene depth (`UsageDepth | UsageSampled`, incl. MSAA); (2) conservative Reversed-Z Hi-Z pyramid compute builder (`hiz_downsample.hlsl`, `min4` + odd-edge reduction); (3) Two-Pass GPU Frustum + Hi-Z occlusion culling (`gpu_cull.hlsl`) over `WorldArena` (`GpuChunkMeta`/`GpuWorldConstants`) emitting portable 20-byte `DrawIndexedArguments` (`startInstanceLocation -> Stream 1 CHUNK_ID`); (4) collapse `VcsWorld` per-frame draws in `gs_hw.cpp` from ~1,200–5,300 individual draws down to `< 20` indirect bucket calls per frame (`drawIndexedIndirectCount`); (5) verify with `PS2X_GPU_CULL=0`, `PS2X_HIZ_FREEZE`, D3D12/Vulkan selftests, visual parity (`scenes.py compare`), missions, tour, and FPS/draw-call benchmarks.

**RenderWare & Streaming Architecture Alignment:**
- Aligns with RW 3.7 `RwCameraFrustumTestSphere` / homogeneous clip testing (`Vol. I Ch. 5`) while replacing stock `far/near < 1000` Z polarity and offline 360° `RpPVS` (`Vol. II Ch. 28`, absent on RSL `.LVZ` worlds) with real-time **Two-Pass Reversed-Z (`0.0f` clear, `Compare::GreaterEqual`) Hi-Z (`min4`)** culling (`renderware-api-reference.md` §2 & §5).
- Preserves exact contiguous command-stream order around `VcsLit` props and `gs` RT effects (`m_hizTex` updated once in Pass 1 and reused by later batches), keeping `SHADER_DEPTH=0` (no `SV_Depth`) for hardware Early-Z and `endPass()` barriers before all dispatches/uploads.

**Tech Stack:** C++20, HLSL SM 5.1 (`fxc` DXBC + `dxc`/`glslang` SPIR-V via `tools/hlsl_spirv.py` + `[[vk::image_format("r32f")]]`), D3D12 (`ExecuteIndirect`), Vulkan 1.4/1.3 (`vkCmdDrawIndexedIndirectCount`), D3D11/M2 fallbacks (`PS2X_GPU_DRIVEN=0`, `PS2X_HW_INDIRECT=0`, `PS2X_GPU_CULL=0`).

**Build & Test Environment:** Branch `exp/native-cxx` in `D:/Games/vcs-agent`. Build via `python D:/Games/vcs-agent/tools/build.py --opt lto` -> `D:/Games/vcs-agent-build/vcs.exe`. Windows PowerShell 5.1 (`;` separator).

---

## Compute & Indirect Register Contract (Verified Against `hlsl_spirv.py` & `rhi_*.cpp`)

| HLSL Register (`space0`) | SPIR-V `(set, binding)` | Shader Stages | Binding |
|---|---|---|---|
| `b0` | `(0, 0)` | CS | `CullParams` / `HiZParams` CBV (`setComputeConstants(0, ...)`) |
| `t0` | `(0, 16)` | CS | `srcDepth` (`Texture2D<float>` / `Texture2DMS<float>`) or `m_hizTex` (`setStorageTexture(0, ..., true)`) |
| `s0` | `(0, 32)` | CS | PointClamp sampler (`m_defaultSampler` auto-bound at slot 0 in D3D12 & Vulkan) |
| `u0` | `(0, 40)` | CS | `RWStructuredBuffer<GpuDrawIndexedArgs> gIndirectArgs` |
| `u1` | `(0, 41)` | CS | `RWStructuredBuffer<uint> gBucketCounts` (`uint` count per bucket) |
| `u2` | `(0, 42)` | CS | `RWStructuredBuffer<uint> gVisibleChunkIds` (bound as Stream 1 `CHUNK_ID` VB) |
| `u3` | `(0, 43)` | CS | Pass 1: `RWStructuredBuffer<uint> gRetryList` / Pass 2 & UpdateVis: `RWStructuredBuffer<uint> gVisHistory` |
| `t8` | `(0, 48)` | CS / VS / PS | `StructuredBuffer<GpuChunkMeta> gChunkMeta` |
| `t9` | `(0, 49)` | CS / VS / PS | `StructuredBuffer<GpuWorldConstants> gChunkConsts` |
| `t10` | `(0, 50)` | CS | `StructuredBuffer<GpuCullCandidate> gCandidates` |
| `t11` | `(0, 51)` | CS | Pass 1: RO `gVisHistory` / Pass 2: RO `gRetryList` / UpdateVis: RO `gPass1SurvivingCands` |
| `u8` | `(0, 56)` | CS | `RWTexture2D<float> gDstHiZMip` (`[[vk::image_format("r32f")]]` under `VCS_SPIRV`) |

*(Note: Between sequential compute dispatches using `gRetryList` or `gVisHistory` across `u3` <-> `t11`, always clear unused `u3`/`t11`/`t0`/`u8` compute bindings to `nullptr` via `setStorageBuffer`/`setStorageTexture` so RHI SRV-vs-UAV hazard checks never reject a valid dispatch.)*

---

### Task 1: RHI Depth-SRV & Compute Read-Only Depth Support + Multi-Subresource Readiness

**Files:**
- Modify: `D:/Games/vcs-agent/src/rhi/d3d12/rhi_d3d12.cpp`
- Modify: `D:/Games/vcs-agent/src/rhi/vulkan/rhi_vulkan.cpp`
- Modify: `D:/Games/vcs-agent/third_party/PS2Recomp/ps2xRuntime/src/lib/gs/gs_hw.cpp`

- [ ] **Step 1: Allow full-resource (`mip == ~0u`) MSAA `UsageSampled` depth textures in `roTexReadable`**
  - In `rhi_d3d12.cpp` (`~1941`) and `rhi_vulkan.cpp` (`~1558`), update `roTexReadable` from `t->samples == 1u` to `(t->samples == 1u || roMip == ~0u)`.
  - In `rhi_d3d12.cpp` (`2596-2609`), verify `t->srv` creates `D3D12_SRV_DIMENSION_TEXTURE2DMS` with `viewFormat(D32F) == DXGI_FORMAT_R32_FLOAT` cleanly; in `rhi_vulkan.cpp` (`776-783`), verify `t->sampledView` is created for `VK_FORMAT_D32_SFLOAT` (`VK_IMAGE_ASPECT_DEPTH_BIT`).
- [ ] **Step 2: Tag main `D32F` depth targets `UsageDepth | UsageSampled` when GPU-driven is enabled**
  - In `gs_hw.cpp` `makeTarget` (`~2274`), set:
    `d.usage = depth ? (m_gpuWorldReady ? (rhi::UsageDepth | rhi::UsageSampled) : rhi::UsageDepth) : (rhi::UsageRenderTarget | rhi::UsageSampled);`
  - Keep `PS2X_GPU_DRIVEN=0` and D3D11 untouched (`UsageDepth` alone).

---

### Task 2: Reversed-Z Hi-Z Pyramid Compute Shader (`hiz_downsample.hlsl`) + Build Wiring

**Files:**
- Create: `D:/Games/vcs-agent/src/render/shaders/hiz_downsample.hlsl`
- Modify: `D:/Games/vcs-agent/src/render/CMakeLists.txt`
- Modify: `D:/Games/vcs-agent/src/render/gs_shaders.h`
- Modify: `D:/Games/vcs-agent/src/render/gs_shaders.cpp`
- Modify: `D:/Games/vcs-agent/src/debug/selftest.cpp`

- [ ] **Step 1: Write `src/render/shaders/hiz_downsample.hlsl`**
  - `cbuffer HiZParams : register(b0, space0) { uint4 dims; }; // xy: srcWidth, srcHeight; zw: dstWidth, dstHeight`
  - `Texture2D<float> gSrcTex : register(t0, space0);`
  - `Texture2DMS<float> gSrcMsTex : register(t1, space0);`
  - `#ifdef VCS_SPIRV` `[[vk::image_format("r32f")]]` `#endif` `RWTexture2D<float> gDstTex : register(u8, space0);`
  - **`[numthreads(8, 8, 1)] cs_hiz_mip0`**: loads `gSrcTex.Load(int3(gid.xy, 0))` (clamped or bounds-checked `< dims.zw`), writes `gDstTex[gid.xy] = d`.
  - **`[numthreads(8, 8, 1)] cs_hiz_mip0_msaa`**: queries `gSrcMsTex.GetDimensions(w, h, nSamples)`, computes `min` across all `0..nSamples-1` samples per pixel, writes conservative `min` depth.
  - **`[numthreads(8, 8, 1)] cs_hiz_downsample`**: reads `2x2` texels from `p = gid.xy * 2` (`min4`), and if `(dims.x & 1u) != 0u && gid.x + 1u == dims.z` folds extra column `p.x + 2`; if `(dims.y & 1u) != 0u && gid.y + 1u == dims.w` folds extra row `p.y + 2` (plus corner `p + uint2(2, 2)` if both odd).
- [ ] **Step 2: Register `hizMip0CS`, `hizMip0MsaaCS`, and `hizDownsampleCS` in `CMakeLists.txt` (`STAGE cs`, `cs_5_1`) & `gs_shaders.{h,cpp}`**
- [ ] **Step 3: Add `checkHiZPipeline` to `src/debug/selftest.cpp`**
  - Clear an odd-dimension `15x11` `D32F` depth target (`UsageDepth | UsageSampled`) with known near/far depth quads, dispatch `cs_hiz_mip0` -> `cs_hiz_downsample` chain (`15x11 -> 7x5 -> 3x2 -> 1x1`), and verify final `1x1` mip equals conservative `min` (far edge) across both D3D12 & Vulkan with `PS2X_RHI_DEBUG=1`.

---

### Task 3: Two-Pass Reversed-Z Frustum + Hi-Z Culling Shader (`gpu_cull.hlsl`) + Structs

**Files:**
- Modify: `D:/Games/vcs-agent/src/render/world_gpu_types.h`
- Create: `D:/Games/vcs-agent/src/render/shaders/gpu_cull.hlsl`
- Modify: `D:/Games/vcs-agent/src/render/CMakeLists.txt`
- Modify: `D:/Games/vcs-agent/src/render/gs_shaders.h`
- Modify: `D:/Games/vcs-agent/src/render/gs_shaders.cpp`
- Modify: `D:/Games/vcs-agent/src/debug/selftest.cpp`

- [ ] **Step 1: Add C++/HLSL-matched structs in `src/render/world_gpu_types.h`**
  - `GpuDrawIndexedArgs` (`indexCount, instanceCount, firstIndex, baseVertex, startInstance`, 20 B `static_assert`).
  - `GpuCullCandidate` (`chunkId, visSlot, bucketId, flags`, 16 B `static_assert`).
  - `GpuCullParams` (112 B `static_assert`: `targetWidth, targetHeight, pixelCentreOffset, hizMipCount`, `candCount, bucketCount, retryCapacity, flags` [bit0=enableHiZ, bit1=bypassHistory, bit2=freezeVis], `bucketArgBase[4]`, `bucketChunkBase[4]` for dense packing across buckets!).
- [ ] **Step 2: Write `src/render/shaders/gpu_cull.hlsl` (`cs_cull_pass1`, `cs_cull_pass2`, `cs_update_vis`)**
  - Shared `evalChunkScreenBounds(cm, wc, targetSize, pco, out uvMin, out uvMax, out zNear, out touchesNear, out inFrustum)`:
    - Computes exact `nativePosition` transform (`S = wc.nat[0..3] * p`, `C = wc.nat[11..14] * p`, `cx/cy/cz/cw`, `cNear = C.z + C.w`, `cFar = C.w - C.z`) across all 8 AABB corners of `cm.aabbMin..cm.aabbMax`.
    - Exact 6-plane homogeneous frustum rejection (reject only when all 8 corners fail the same half-space).
    - Near-plane guard: `touchesNear = any(cNear <= 0.0 || cw <= 0.0)`; never Hi-Z cull if `touchesNear`.
    - Hardware NDC -> Hi-Z UV: `u = saturate(ndc.x * 0.5 + 0.5)`, `v = saturate(0.5 - ndc.y * 0.5)`, `zNear = saturate(max(ndc.z))`.
  - Shared `isOccludedHiZ(uvMin, uvMax, zNear)`:
    - Computes `rectPx = max((uvMax - uvMin) * float2(hizW, hizH), 1.0)`, `mip = clamp(uint(ceil(log2(max(rectPx.x, rectPx.y)))), 0u, maxMip)`.
    - Samples `gHiZMip0.SampleLevel(gPointSampler, ..., mip)` at the 4 rect corners; `hizMin = min(min(h00, h10), min(h01, h11))`.
    - Occluded iff `zNear + 1e-4 < hizMin` (Reversed-Z: strictly farther than farthest occluder in tile).
  - **`cs_cull_pass1`**: frustum test -> near-plane OR `enableHiZ == 0` OR `bypassHistory` OR `gVisHistory[visSlot] != 0` emits into Pass 1 indirect bucket (`gIndirectArgs` / `gBucketCounts` / `gVisibleChunkIds`); else appends candidate index to `gRetryList`. When `freezeVis` is active and `!touchesNear`, skip emitting `visSlot == 0` chunks directly without pushing retry!
  - **`cs_cull_pass2`**: reads retry indices from `gRetryList`, tests `isOccludedHiZ(...)` against fresh Frame N `m_hizTex`; visible chunks emit into Pass 2 bucket and write `gVisHistory[visSlot] = 1u`.
  - **`cs_update_vis`**: reads Pass 1 surviving candidates, updates `gVisHistory[visSlot] = (isOccludedHiZ ? 0u : 1u)` for next frame (skipped when `freezeVis` is on).
- [ ] **Step 3: Compile & add `checkGpuCullPipeline` to `src/debug/selftest.cpp`**
  - Verify on D3D12 & Vulkan: frustum rejection of off-screen chunk, near-plane force-pass guard, large occluder in Hi-Z culling behind-wall chunk, and `cs_cull_pass2` disocclusion recovery when occluder moves!

---

### Task 4: Wire Multi-Draw Indirect & Two-Pass Hi-Z into `RhiExecutor` (`gs_hw.cpp`)

**Files:**
- Modify: `D:/Games/vcs-agent/third_party/PS2Recomp/ps2xRuntime/src/lib/gs/gs_hw.cpp`
- Modify: `D:/Games/vcs-agent/src/main.cpp` (or `gs_hw.cpp` ps2control hook for `hiz freeze|unfreeze`)

- [ ] **Step 1: Persistent per-chunk `visSlot` & GPU indirect/Hi-Z scratch buffers in `RhiExecutor`**
  - Add `visSlot` allocator (`ArenaFreeList`) on `ArenaMesh`; initialize newly ingested chunks to visible (`visSlot = 1u`) on first batch unless `PS2X_GPU_CULL=0`.
  - Growable GPU buffers: `m_candBuf` (`Storage`), `m_indirectArgsBuf` (`Storage | Indirect`), `m_bucketCountBuf` (`Storage | Indirect`), `m_visibleChunkIdsBuf` (`Vertex | Storage`), `m_retryListBuf[2]` (`Storage`), `m_pass1ListBuf` (`Storage`), `m_visHistoryBuf` (`Storage`), `m_cullCb` (`Constant`), `m_hizCb` (`Constant`), plus `m_hizTex` (`Format::R32F`, full mip chain, `UsageSampled | UsageStorage`, resized cleanly when `depthTarget` grows).
- [ ] **Step 2: Indirect Batch Builder & Two-Pass Execution in `execute()`**
  - Add `indirectEnabled()` (`!(getenv("PS2X_HW_INDIRECT") && *e == '0')`), `gpuCullEnabled()` (`!(getenv("PS2X_GPU_CULL") && *e == '0')`), and `hizFreezeEnabled()`.
  - Add runtime control command `hiz` (`freeze`, `unfreeze`, `toggle`) + optional `PS2X_HIZ_FREEZE` env trigger.
  - When `execute()` enters a contiguous `VcsWorld` `NativeDraw` run of `>= 4` eligible arena draws:
    - Group sub-draws into <= `kMaxIndirectBuckets` (`8`) buckets sharing `(colorTarget, depthTarget, scissor, pipelineKey)`. Fallback immediately to `executeArenaNativeDraw` if `buckets.size() > 8` or `< 4` draws.
    - First major world run on primary `depthTarget`:
      1. `endPass()` -> upload `GpuCullCandidate[]` + `GpuCullParams` + zero `gBucketCounts` & `gRetryList[0]`
      2. Dispatch `cs_cull_pass1` -> `clearComputeBindings()` -> `uavBarrier`
      3. `beginPass(color, depth)` + bind shared state (`drawCb`, `t8` `gChunkMeta`, `t9` `gChunkConsts`, Stream 0 `m_worldVb`, Stream 1 `m_visibleChunkIdsBuf`, IB `m_worldIb`) -> `drawIndexedIndirectCount` once per Pass 1 bucket!
      4. `endPass()` -> Build `m_hizTex` pyramid (`cs_hiz_mip0`/`_msaa` -> `uavBarrier` -> `cs_hiz_downsample` per mip `1..M`) -> `clearComputeBindings()`
      5. `cs_cull_pass2` -> `uavBarrier` -> `cs_update_vis` (unless `hizFreeze`) -> `clearComputeBindings()` -> `uavBarrier`
      6. `beginPass(color, depth)` -> `drawIndexedIndirectCount` once per Pass 2 bucket!
    - Subsequent contiguous runs in the same frame on that `depthTarget`: cull in 1 pass (`bypassHistory = 0`, single Hi-Z cull pass against `m_hizTex`!) -> `drawIndexedIndirectCount`!
  - Update `[world-arena]` `PS2X_HW_ARENA_STATS=1` log with `indirectBatches`, `indirectCalls` (bucket count), `candDraws`, and fallback counts.

---

### Task 5: End-to-End Verification, Benchmarking, Review & Docs

**Files:**
- Verify & Benchmark across `D3D12`, `Vulkan`, and `D3D11` (`PS2X_GPU_DRIVEN=0`)
- Modify: `D:/Games/vcs-agent/docs/NATIVE_RENDERER.md`, `D:/Games/vcs-agent/docs/PERFORMANCE.md`, and mark this plan completed

- [ ] **Step 1:** Build clean ThinLTO (`python D:/Games/vcs-agent/tools/build.py --opt lto`).
- [ ] **Step 2:** `VCS_SELFTEST=1 PS2X_RHI_DEBUG=1` on D3D12 & Vulkan (`0 failure(s)`, `0` D3D12 debug errors/warnings, `checkHiZPipeline` + `checkGpuCullPipeline` pass).
- [ ] **Step 3:** Capture & compare `scenes.py` (`PS2X_GPU_CULL=0` / ref vs M3 Two-Pass Hi-Z + Indirect), `missions.py --only 45,46,50,55,94 --seconds 30`, `cutscene_check.py`, `tour.py --every 6 --limit 12 --settle 2.0`.
- [ ] **Step 4:** Verify `PS2X_HIZ_FREEZE` (`hiz freeze` + camera sidestep behind building in Little Havana / Ocean Drive, visually inspect PNG showing occluded behind-wall chunk gaps cleanly without pop-in when unfrozen).
- [ ] **Step 5:** Measure `PS2X_HW_INDIRECT=0` vs M3 Indirect + Hi-Z across Little Havana / Ocean Drive driving stress (`D3D12` & `Vulkan`: verify `indirectCalls < 20`/frame, compare `draws`, `gs_ms`, `worker_ms`, `host_fps`), plus `VCS_RHI=d3d11 PS2X_GPU_DRIVEN=0` parity smoke check.
- [ ] **Step 6:** Full diff audit, commit clean code changes, update `NATIVE_RENDERER.md`, `PERFORMANCE.md`, and this plan file with exact measured numbers.
