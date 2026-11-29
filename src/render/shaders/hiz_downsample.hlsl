// Conservative Reversed-Z Hi-Z pyramid builder (D32F -> R32F mip 0 -> min4 mips 1..N).
// Scene depth clears to 0.0f (far) and tests GreaterEqual (1.0f = near). Reducing via min()
// keeps the farthest depth in every tile so foreground edges never cull visible background chunks.

cbuffer HiZParams : register(b0, space0)
{
    uint4 dims; // x: srcWidth, y: srcHeight, z: dstWidth, w: dstHeight
};

Texture2D<float> gSrcTex : register(t0, space0);
Texture2DMS<float> gSrcMsTex : register(t1, space0);
#ifdef VCS_SPIRV
[[vk::image_format("r32f")]]
#endif
RWTexture2D<float> gDstTex : register(u8, space0);

[numthreads(8, 8, 1)]
void cs_hiz_mip0(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= dims.z || dtid.y >= dims.w)
        return;
    const uint2 sx = min(dtid.xy, max(dims.xy, uint2(1u, 1u)) - 1u);
    gDstTex[dtid.xy] = gSrcTex.Load(int3(sx, 0));
}

[numthreads(8, 8, 1)]
void cs_hiz_mip0_msaa(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= dims.z || dtid.y >= dims.w)
        return;
    uint w = 1u, h = 1u, samples = 1u;
    gSrcMsTex.GetDimensions(w, h, samples);
    const uint2 sx = min(dtid.xy, uint2(max(w, 1u) - 1u, max(h, 1u) - 1u));
    float d = 1.0;
    [loop] for (uint s = 0u; s < samples; ++s)
        d = min(d, gSrcMsTex.Load(int2(sx), s));
    gDstTex[dtid.xy] = d;
}

[numthreads(8, 8, 1)]
void cs_hiz_downsample(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= dims.z || dtid.y >= dims.w)
        return;
    const int2 maxCoord = int2(max(dims.xy, uint2(1u, 1u)) - 1u);
    const int2 p = int2(dtid.xy * 2u);
    float d = min(
        min(gSrcTex.Load(int3(min(p + int2(0, 0), maxCoord), 0)),
            gSrcTex.Load(int3(min(p + int2(1, 0), maxCoord), 0))),
        min(gSrcTex.Load(int3(min(p + int2(0, 1), maxCoord), 0)),
            gSrcTex.Load(int3(min(p + int2(1, 1), maxCoord), 0)))
    );
    const bool oddX = (dims.x & 1u) != 0u && (dtid.x + 1u == dims.z);
    const bool oddY = (dims.y & 1u) != 0u && (dtid.y + 1u == dims.w);
    if (oddX)
    {
        d = min(d, gSrcTex.Load(int3(min(p + int2(2, 0), maxCoord), 0)));
        d = min(d, gSrcTex.Load(int3(min(p + int2(2, 1), maxCoord), 0)));
    }
    if (oddY)
    {
        d = min(d, gSrcTex.Load(int3(min(p + int2(0, 2), maxCoord), 0)));
        d = min(d, gSrcTex.Load(int3(min(p + int2(1, 2), maxCoord), 0)));
    }
    if (oddX && oddY)
        d = min(d, gSrcTex.Load(int3(min(p + int2(2, 2), maxCoord), 0)));
    gDstTex[dtid.xy] = d;
}
