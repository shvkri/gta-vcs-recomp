// VCS_SELFTEST=1: before booting, run a few recompiled libgcc helpers on known
// inputs and compare with native results. Catches recompiler/instruction bugs in
// code every other function depends on.
#include "selftest.h"

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include <ps2_recompiled_functions.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "render/gs_shaders.h"
#include "rhi/rhi.h"
#include "runtime/gs/gs_cpu_backend.h"

namespace vcs
{
    namespace
    {
        using GuestFn = PS2Runtime::RecompiledFunction;

        uint64_t call2(PS2Runtime &runtime, GuestFn fn, uint32_t pc, uint64_t a, uint64_t b)
        {
            uint8_t *rdram = runtime.memory().getRDRAM();
            R5900Context storage{};
            R5900Context *ctx = &storage;
            SET_GPR_U64(ctx, 4, a);
            SET_GPR_U64(ctx, 5, b);
            SET_GPR_U32(ctx, 29, 0x01F00000u); // scratch stack, below the game's
            SET_GPR_U32(ctx, 31, 0u);
            ctx->pc = pc;
            fn(rdram, ctx, &runtime);
            return GPR_U64(ctx, 2);
        }

        // The MMI macros the recompiler emits for PADDUH, PSUBUH, PABSW, PABSH, PSLLVW, PSRLVW and PSRAVW against a
        // scalar model of the EE instruction (GitHub issue 80: all seven gave wrong values). Called the way the
        // generated code calls them: rd = op(rs, rt) for the adds, op(rt) for the abs, op(rt value, rs amount) for the
        // shifts. VCS itself uses none of the seven (none in generated/ee), so this is the only thing that runs them.
        int checkMmi()
        {
            struct Q
            {
                uint32_t w[4];
            };
            auto toVec = [](const Q &q) {
                __m128i v;
                std::memcpy(&v, q.w, sizeof(v));
                return v;
            };
            auto fromVec = [](__m128i v) {
                Q q;
                std::memcpy(q.w, &v, sizeof(q.w));
                return q;
            };
            auto half = [](const Q &q, int i) { return static_cast<uint16_t>(q.w[i / 2] >> ((i & 1) * 16)); };
            auto setHalf = [](Q &q, int i, uint16_t h) {
                const int s = (i & 1) * 16;
                q.w[i / 2] = (q.w[i / 2] & ~(0xFFFFu << s)) | (uint32_t(h) << s);
            };

            const char *names[] = {"PADDUH", "PSUBUH", "PABSW", "PABSH", "PSLLVW", "PSRLVW", "PSRAVW"};
            auto model = [&](int op, const Q &rs, const Q &rt) {
                Q r{};
                switch (op)
                {
                case 0:
                case 1:
                    for (int i = 0; i < 8; ++i)
                    {
                        const int a = half(rs, i), b = half(rt, i);
                        const int v = op == 0 ? (a + b > 0xFFFF ? 0xFFFF : a + b) : (a - b < 0 ? 0 : a - b);
                        setHalf(r, i, static_cast<uint16_t>(v));
                    }
                    break;
                case 2:
                    for (int i = 0; i < 4; ++i)
                    {
                        const int64_t x = static_cast<int32_t>(rt.w[i]);
                        const int64_t a = x < 0 ? -x : x;
                        r.w[i] = static_cast<uint32_t>(a > 0x7FFFFFFF ? 0x7FFFFFFF : a);
                    }
                    break;
                case 3:
                    for (int i = 0; i < 8; ++i)
                    {
                        const int x = static_cast<int16_t>(half(rt, i));
                        const int a = x < 0 ? -x : x;
                        setHalf(r, i, static_cast<uint16_t>(a > 0x7FFF ? 0x7FFF : a));
                    }
                    break;
                default:
                    for (int i = 0; i < 2; ++i)
                    {
                        const uint32_t v = rt.w[i * 2], n = rs.w[i * 2] & 31;
                        const uint32_t s = op == 4 ? v << n
                                         : op == 5 ? v >> n
                                                   : static_cast<uint32_t>(static_cast<int32_t>(v) >> n);
                        r.w[i * 2] = s;
                        r.w[i * 2 + 1] = (s & 0x80000000u) ? 0xFFFFFFFFu : 0u;
                    }
                    break;
                }
                return r;
            };
            auto run = [&](int op, const Q &rs, const Q &rt) {
                const __m128i s = toVec(rs), t = toVec(rt);
                switch (op)
                {
                case 0: return fromVec(PS2_PADDUH(s, t));
                case 1: return fromVec(PS2_PSUBUH(s, t));
                case 2: return fromVec(PS2_PABSW(t));
                case 3: return fromVec(PS2_PABSH(t));
                case 4: return fromVec(PS2_PSLLVW(t, s));
                case 5: return fromVec(PS2_PSRLVW(t, s));
                default: return fromVec(PS2_PSRAVW(t, s));
                }
            };

            // Inputs: the issue's PSLLVW example, then 63 pseudo-random pairs whose words are often edge values
            const uint32_t edges[] = {0, 1, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000u, 0xFFFFFFFFu, 0x80008000u,
                                      0x7FFF8000u, 0x0000FFFFu, 31, 32, 33};
            uint64_t seed = 0x9E3779B97F4A7C15ull;
            auto next = [&]() {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                const uint32_t r = static_cast<uint32_t>(seed >> 32);
                return (r & 3) == 0 ? edges[(r >> 8) % (sizeof(edges) / sizeof(edges[0]))] : r;
            };
            std::vector<std::pair<Q, Q>> inputs{{Q{{1, 0, 4, 0}}, Q{{0x40000000u, 0, 1, 0}}}};
            while (inputs.size() < 64)
            {
                Q rs, rt;
                for (uint32_t &w : rs.w)
                    w = next();
                for (uint32_t &w : rt.w)
                    w = next();
                inputs.push_back({rs, rt});
            }
            int failures = 0;
            for (int op = 0; op < 7; ++op)
            {
                int bad = 0;
                for (const auto &[rs, rt] : inputs)
                {
                    const Q want = model(op, rs, rt), got = run(op, rs, rt);
                    if (std::memcmp(want.w, got.w, sizeof(want.w)) != 0 && bad++ < 2)
                        std::fprintf(stderr,
                                     "[selftest] %s rs %08x %08x %08x %08x rt %08x %08x %08x %08x: got %08x %08x %08x "
                                     "%08x want %08x %08x %08x %08x\n",
                                     names[op], rs.w[0], rs.w[1], rs.w[2], rs.w[3], rt.w[0], rt.w[1], rt.w[2],
                                     rt.w[3], got.w[0], got.w[1], got.w[2], got.w[3], want.w[0], want.w[1], want.w[2],
                                     want.w[3]);
                }
                std::fprintf(stderr, "[selftest] %s mmi %s: %d of %zu inputs differ\n", bad ? "FAIL" : "ok  ", names[op],
                             bad, inputs.size());
                failures += bad ? 1 : 0;
            }
            return failures;
        }

        // [gta-recomp] R5900 COP1 compare / min / max (exp 255 as finite, exp 0 as +-0) and CCollision::TestLineSphere
        // (FUN_00129d70) on zero-length segments where 0/0 saturates to 0x7FFFFFFF (issues/#103).
        int checkFpu(PS2Runtime &runtime)
        {
            auto f = [](uint32_t bits) { return std::bit_cast<float>(bits); };
            const uint32_t vals[] = {
                0xFFFFFFFFu, // -PS2_MAX
                0xFF800001u, // exp 255 negative
                0xFF800000u, // -2^128
                0xBF800000u, // -1.0f
                0x80800000u, // -min_normal
                0x807FFFFFu, // -denorm (R5900 zero)
                0x80000000u, // -0.0f
                0x00000000u, // +0.0f
                0x00000001u, // +denorm (R5900 zero)
                0x00800000u, // +min_normal
                0x3F800000u, // +1.0f
                0x7F7FFFFFu, // +FLT_MAX
                0x7F800000u, // +2^128
                0x7FFFFFFFu, // +PS2_MAX (0/0)
            };
            auto rank = [](uint32_t u) -> int {
                if ((u & 0x7F800000u) == 0u)
                    return 0;
                const int mag = static_cast<int>(u & 0x7FFFFFFFu);
                return (u & 0x80000000u) ? -mag : mag;
            };
            int cmpFail = 0;
            for (uint32_t ua : vals)
            {
                for (uint32_t ub : vals)
                {
                    const float a = f(ua), b = f(ub);
                    const int ra = rank(ua), rb = rank(ub);
                    const bool wantEq = (ra == rb);
                    const bool wantLt = (ra < rb);
                    const bool wantLe = (ra <= rb);
                    const bool gotEq = FPU_C_EQ_S(a, b);
                    const bool gotLt = FPU_C_OLT_S(a, b);
                    const bool gotLe = FPU_C_OLE_S(a, b);
                    const bool gotUn = FPU_C_UN_S(a, b);
                    if (gotEq != wantEq || gotLt != wantLt || gotLe != wantLe || gotUn)
                        ++cmpFail;
                    const float mx = FPU_MAX_S(a, b), mn = FPU_MIN_S(a, b);
                    const int rmx = rank(std::bit_cast<uint32_t>(mx));
                    const int rmn = rank(std::bit_cast<uint32_t>(mn));
                    if (rmx != (ra >= rb ? ra : rb) || rmn != (ra <= rb ? ra : rb))
                        ++cmpFail;
                }
            }
            std::fprintf(stderr, "[selftest] %s r5900 fcmp/fmax/fmin: %d mismatch(es)\n", cmpFail ? "FAIL" : "ok  ", cmpFail);

            int sphFail = 0;
            uint8_t *rdram = runtime.memory().getRDRAM();
            constexpr uint32_t kLine = 0x01F80100u;
            constexpr uint32_t kSph = 0x01F80140u;
            auto testSph = [&](float x0, float y0, float z0, float x1, float y1, float z1, float cx, float cy, float cz, float r,
                               uint32_t want) {
                const float line[7] = {x0, y0, z0, 0.0f, x1, y1, z1};
                const float sph[4] = {cx, cy, cz, r};
                std::memcpy(rdram + kLine, line, sizeof(line));
                std::memcpy(rdram + kSph, sph, sizeof(sph));
                const uint32_t got = static_cast<uint32_t>(call2(runtime, FUN_00129d70_0x129d70, 0x00129D70u, kLine, kSph));
                const bool ok = (got == want);
                if (!ok)
                    ++sphFail;
                std::fprintf(stderr, "[selftest] %s TestLineSphere ([%g,%g,%g]->[%g,%g,%g], sph=[%g,%g,%g r=%g]): %u (want %u)\n",
                             ok ? "ok  " : "FAIL", x0, y0, z0, x1, y1, z1, cx, cy, cz, r, got, want);
            };
            // Exact #103 Hunter spawn geometry: zero-length segment outside and inside sphere -> 0; intersecting segment -> 1
            testSph(-0.0f, 0.0f, -1.5f, -0.0f, 0.0f, -1.5f, -0.0f, -6.360f, 0.071f, 0.610f, 0u);
            testSph(0.0f, -6.360f, 0.071f, 0.0f, -6.360f, 0.071f, 0.0f, -6.360f, 0.071f, 0.610f, 0u);
            testSph(0.0f, -8.0f, 0.0f, 0.0f, -5.0f, 0.0f, 0.0f, -6.360f, 0.071f, 0.610f, 1u);
            testSph(0.0f, 0.0f, -1.5f, 1.0f, 0.0f, -1.5f, 0.0f, -6.360f, 0.071f, 0.610f, 0u);
            return (cmpFail ? 1 : 0) + (sphFail ? 1 : 0);
        }

        // Headless GPU smoke test for compute -> storage texture & UAV barrier -> indirect indexed draw with bindless sampling.
        int checkGpuComputeIndirect()
        {
            int fails = 0;
            const char *rhiDebugEnv = std::getenv("PS2X_RHI_DEBUG");
            const bool rhiDebug = rhiDebugEnv && *rhiDebugEnv && *rhiDebugEnv != '0';
            for (rhi::Backend bk : {rhi::Backend::D3D12, rhi::Backend::Vulkan})
            {
                if (!rhi::backendBuilt(bk))
                    continue;
                std::string err;
                rhi::DeviceDesc dd{};
                dd.backend = bk;
                dd.nativeWindow = nullptr; // headless offscreen
                dd.offscreen = true;
                dd.width = 64;
                dd.height = 64;
                dd.debug = rhiDebug;
                auto dev = rhi::createDevice(dd, err);
                if (!dev)
                {
                    if (bk == rhi::Backend::Vulkan)
                    {
                        std::fprintf(stderr, "[selftest] skip gpu compute->indirect (Vulkan): %s\n", err.c_str());
                        continue; // optional if no Vulkan ICD installed
                    }
                    std::fprintf(stderr, "[selftest] FAIL rhi(%s): %s\n", rhi::backendName(bk), err.c_str());
                    ++fails;
                    continue;
                }
                const auto caps = dev->capabilities();
                if (!caps.compute || !caps.indirectCount || !caps.bindlessTextures)
                {
                    std::fprintf(stderr, "[selftest] FAIL rhi(%s) caps: c=%d ic=%d b=%d\n", rhi::backendName(bk),
                                 int(caps.compute), int(caps.indirectCount), int(caps.bindlessTextures));
                    ++fails;
                    continue;
                }
                const auto &sh = render::gsShaders(bk);
                auto cs = dev->createComputePipeline({sh.gpuSelfTestCS, "gpu selftest cs"});
                struct V
                {
                    float x, y, u, v;
                };
                const V quad[4] = {{-1, -1, 0, 1}, {1, -1, 1, 1}, {1, 1, 1, 0}, {-1, 1, 0, 0}};
                const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
                auto vb = dev->createBuffer({sizeof(quad), rhi::BufferUsage::Vertex, false, "st vb"}, quad);
                auto ib = dev->createBuffer({sizeof(idx), rhi::BufferUsage::Index, false, "st ib"}, idx);
                auto args = dev->createBuffer({20, rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect, false, "st args", 20});
                auto cnt = dev->createBuffer({8, rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect, false, "st cnt", 4});
                auto ids = dev->createBuffer({8, rhi::BufferUsage::Storage | rhi::BufferUsage::Vertex, false, "st ids", 4});
                auto meta = dev->createBuffer({64, rhi::BufferUsage::Storage, false, "st meta", 32});
                auto cb = dev->createBuffer({16, rhi::BufferUsage::Constant, true, "st cb"});
                auto tex = dev->createTexture({2, 2, rhi::Format::RGBA8, rhi::UsageSampled | rhi::UsageStorage, "st tex"});
                auto samp = dev->createSampler({});
                auto rt = dev->createTexture({64, 64, rhi::Format::RGBA8, rhi::UsageRenderTarget | rhi::UsageSampled, "st rt"});
                const uint32_t slot = dev->registerBindlessTexture(tex.get(), samp.get());
                const uint32_t params[4] = {slot, std::bit_cast<uint32_t>(0.5f), std::bit_cast<uint32_t>(1.0f),
                                            std::bit_cast<uint32_t>(1.0f)};
                if (cb)
                    dev->updateBuffer(*cb, params, sizeof(params));

                rhi::PipelineDesc pd{};
                pd.vertex = sh.gpuSelfTestVS;
                pd.pixel = sh.gpuSelfTestPS;
                pd.stride = sizeof(V);
                pd.instanceStride = 4;
                pd.depth.test = false;
                pd.depth.write = false;
                pd.bindless = true;
                pd.attributes = {
                    {"POSITION", 0, rhi::VertexFormat::Float2, 0, 0, false},
                    {"TEXCOORD", 0, rhi::VertexFormat::Float2, 8, 0, false},
                    {"CHUNK_ID", 0, rhi::VertexFormat::UInt1, 0, 1, true},
                };
                pd.name = "gpu selftest gfx";
                auto gp = dev->createPipeline(pd);
                const bool created = cs && gp && vb && ib && args && cnt && ids && meta && cb && tex && samp && rt && slot > 0u;
                std::vector<uint8_t> px(64u * 64u * 4u, 0);
                std::vector<uint8_t> pxZero(64u * 64u * 4u, 0xCCu);
                bool readOk = false;
                bool drawOk = false;
                bool drawZeroOk = false;
                if (created)
                {
                    dev->setComputePipeline(cs.get());
                    dev->setComputeConstants(0, cb.get());
                    dev->setStorageBuffer(0, args.get(), false);
                    dev->setStorageBuffer(1, cnt.get(), false);
                    dev->setStorageBuffer(2, ids.get(), false);
                    dev->setStorageBuffer(3, meta.get(), false);
                    dev->setStorageTexture(0, tex.get(), 0, false);
                    dev->dispatch(1, 1, 1);
                    dev->uavBarrier(args.get(), tex.get());
                    dev->uavBarrier();

                    rhi::PassDesc pass{};
                    pass.color = rt.get();
                    pass.clearColor = true;
                    pass.clearRgba[3] = 0.0f;
                    pass.name = "gpu selftest pass";
                    dev->beginPass(pass);
                    dev->setPipeline(*gp);
                    dev->setVertexBufferSlot(0, vb.get(), 0, sizeof(V));
                    dev->setVertexBufferSlot(1, ids.get(), 0, 4);
                    dev->setIndexBuffer(*ib, false);
                    dev->setGraphicsStorageBuffer(0, meta.get());
                    dev->drawIndexedIndirectCount(*args, 0, *cnt, 0, 1, 20);
                    dev->endPass();

                    readOk = dev->readTexture(*rt, 0, 0, 64, 64, px.data(), 64u * 4u);
                    if (readOk)
                    {
                        drawOk = true;
                        for (size_t i = 0; i < px.size(); i += 4u)
                        {
                            if (std::abs(int(px[i + 0]) - 128) > 2 || std::abs(int(px[i + 1]) - 128) > 2 ||
                                std::abs(int(px[i + 2]) - 64) > 2 || px[i + 3] < 253)
                            {
                                drawOk = false;
                                break;
                            }
                        }
                    }

                    // Zero-count indirect draw (countOffset = 4 -> gOutCount[1] == 0) must keep cleared target untouched.
                    pass.name = "gpu selftest zero-count";
                    dev->beginPass(pass);
                    dev->setPipeline(*gp);
                    dev->setVertexBufferSlot(0, vb.get(), 0, sizeof(V));
                    dev->setVertexBufferSlot(1, ids.get(), 0, 4);
                    dev->setIndexBuffer(*ib, false);
                    dev->setGraphicsStorageBuffer(0, meta.get());
                    dev->drawIndexedIndirectCount(*args, 0, *cnt, 4, 1, 20);
                    dev->endPass();
                    if (dev->readTexture(*rt, 0, 0, 64, 64, pxZero.data(), 64u * 4u))
                    {
                        drawZeroOk = std::all_of(pxZero.begin(), pxZero.end(), [](uint8_t v) { return v == 0u; });
                    }
                    else
                    {
                        readOk = false;
                    }
                }
                const size_t off = (32u * 64u + 32u) * 4u;
                const bool ok = created && readOk && drawOk && drawZeroOk;
                const char *stage = !created ? "create" : !readOk ? "readback" : !drawOk ? "draw" : "zeroCount";
                if (ok)
                    std::fprintf(stderr, "[selftest] ok   gpu compute->indirect (%s): rgba=(%u,%u,%u,%u) slot=%u\n",
                                 rhi::backendName(bk), px[off + 0], px[off + 1], px[off + 2], px[off + 3], slot);
                else
                    std::fprintf(stderr, "[selftest] FAIL gpu compute->indirect (%s) stage=%s: rgba=(%u,%u,%u,%u) slot=%u\n",
                                 rhi::backendName(bk), stage, px[off + 0], px[off + 1], px[off + 2], px[off + 3], slot);
                dev->unregisterBindlessTexture(slot);
                dev->unregisterBindlessTexture(slot);
                fails += ok ? 0 : 1;
            }
            return fails;
        }
    }

    bool runSelfTest(PS2Runtime &runtime)
    {
        if (!std::getenv("VCS_SELFTEST"))
            return true;
        struct Case
        {
            uint64_t a, b;
        };
        const Case cases[] = {
            {100, 7}, {65521ull * 3 + 5, 65521}, {0xFFFFFFFFull, 65521}, {0x123456789ABCDEFull, 65521},
            {0xFFFFFFFFFFFFFFFFull, 3}, {0x100000000ull, 0x10001}, {0x8000000000000000ull, 0xFFFFFFFFull},
            {12345678901234ull, 987654321ull},
        };
        int failures = 0;
        for (const Case &c : cases)
        {
            const uint64_t div = call2(runtime, FUN_00443c30_0x443c30, 0x00443C30u, c.a, c.b);
            const uint64_t mod = call2(runtime, FUN_00444200_0x444200, 0x00444200u, c.a, c.b);
            const uint64_t mul = call2(runtime, FUN_00443bc8_0x443bc8, 0x00443BC8u, c.a, c.b);
            const bool ok = div == c.a / c.b && mod == c.a % c.b && mul == c.a * c.b;
            failures += ok ? 0 : 1;
            std::fprintf(stderr, "[selftest] %s %llx,%llx: udiv %llx (%llx) umod %llx (%llx) mul %llx (%llx)\n",
                         ok ? "ok  " : "FAIL", (unsigned long long)c.a, (unsigned long long)c.b,
                         (unsigned long long)div, (unsigned long long)(c.a / c.b),
                         (unsigned long long)mod, (unsigned long long)(c.a % c.b),
                         (unsigned long long)mul, (unsigned long long)(c.a * c.b));
        }
        // RenderWare's clip-flag helper (0x32E508: VCLIPw.xyz on a clip-space vertex, the flags read back from vi18):
        // bit 0 x > +|w|, bit 1 x < -|w|, then y, z. The recompiler had + / - swapped and compared with w, not |w|, so
        // the Im3D line clipper cut lines at the wrong plane (the plane trails across the screen, game-internals.md 6k)
        {
            struct ClipCase
            {
                float v[4];
                uint32_t flags;
            };
            const ClipCase clipCases[] = {
                {{2, 0, 0, 1}, 0x01},     {{-2, 0, 0, 1}, 0x02},     {{0, 2, 0, 1}, 0x04},  {{0, -2, 0, 1}, 0x08},
                {{0, 0, 2, 1}, 0x10},     {{0, 0, -2, 1}, 0x20},     {{0.5f, 0, 0, 1}, 0},  {{0.5f, -0.5f, 0, -1}, 0},
                {{2, -3, 0.5f, -1}, 0x09}, {{-2, 3, -4, -1}, 0x26}, {{1, 0, 0, 0}, 0x01},  {{0, 0, 0, 0}, 0},
            };
            constexpr uint32_t kScratch = 0x01F80000u; // free before boot
            uint8_t *rdram = runtime.memory().getRDRAM();
            for (const ClipCase &c : clipCases)
            {
                std::memcpy(rdram + kScratch, c.v, sizeof(c.v));
                const uint32_t got = static_cast<uint32_t>(call2(runtime, FUN_0032e508_0x32e508, 0x0032E508u, kScratch, 0));
                const bool ok = got == c.flags;
                failures += ok ? 0 : 1;
                std::fprintf(stderr, "[selftest] %s vclip (%g, %g, %g, %g): flags %02x (%02x)\n", ok ? "ok  " : "FAIL", c.v[0],
                             c.v[1], c.v[2], c.v[3], got, c.flags);
            }
        }
        // GS host->local PSMT8 upload, then T8 reads must give back the linear input
        // (VCS_SELFTEST_XTX=<loading screen .XTX>: 512x512 indices at 0x4B0).
        if (const char *xtx = std::getenv("VCS_SELFTEST_XTX"))
        {
            std::vector<uint8_t> file;
            if (FILE *f = std::fopen(xtx, "rb"))
            {
                file.resize(263372);
                file.resize(std::fread(file.data(), 1, file.size(), f));
                std::fclose(f);
            }
            if (file.size() >= 0x4B0 + 512 * 512)
            {
                std::vector<uint8_t> vram(4u << 20u);
                GSCpuBackend gs;
                gs.Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
                GSTransferCommand t{};
                t.bitbltbuf.dbp = 8960;
                t.bitbltbuf.dbw = 8;
                t.bitbltbuf.dpsm = GS_PSM_T8;
                t.trxreg.rrw = 512;
                t.trxreg.rrh = 512;
                t.direction = 0;
                gs.BeginTransfer(t);
                gs.UploadImage(file.data() + 0x4B0, 512 * 512);
                int bad = 0;
                for (uint32_t y = 0; y < 512; ++y)
                    for (uint32_t x = 0; x < 512; ++x)
                        if (gs.ReadVram(GS_PSM_T8, 8960, 8, x, y) != file[0x4B0 + y * 512 + x] && bad++ < 4)
                            std::fprintf(stderr, "[selftest] T8 mismatch at %u,%u: read %u want %u\n", x, y,
                                         gs.ReadVram(GS_PSM_T8, 8960, 8, x, y), file[0x4B0 + y * 512 + x]);
                std::fprintf(stderr, "[selftest] T8 upload/read round trip: %d mismatches\n", bad);
                failures += bad ? 1 : 0;
            }
        }
        failures += checkMmi();
        failures += checkFpu(runtime);
        failures += checkGpuComputeIndirect();
        std::fprintf(stderr, "[selftest] %d failure(s)\n", failures);
        return failures == 0;
    }
}
