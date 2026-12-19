// ============================================================================
// kernels_r4.metal — Move 37 R4 High-Throughput Metal 4.1 + NAX Kernels
// Credits:
//   - BM=128 BK=128 Ws[64*136] 0x4300 bitwise dequant & direct-gather MoE FFN
//     and 8-bit byte-radix top-k adapted from @LazyLocalLLM (opt-v8b,
//     https://github.com/LazyLocalLLM/glm53-m5-ultra) building on @u1tra_instinct
//     (drowzeys) and @ashxhart (TensorFold).
// ============================================================================

inline void r4_dequant_u4_32_bf4(uint4 w4, float sc, float bi, threadgroup bfloat4* dst) {
    const float b_off = bi - 128.0f * sc;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
        const uint w = w4[i];
        const ushort4 n0 = ushort4(w & 15u, (w >> 4) & 15u, (w >> 8) & 15u, (w >> 12) & 15u);
        const ushort4 n1 = ushort4((w >> 16) & 15u, (w >> 20) & 15u, (w >> 24) & 15u, (w >> 28) & 15u);
        dst[2 * i + 0] = bfloat4(fma(float4(as_type<bfloat4>(n0 | ushort4(0x4300u))), sc, b_off));
        dst[2 * i + 1] = bfloat4(fma(float4(as_type<bfloat4>(n1 | ushort4(0x4300u))), sc, b_off));
    }
}

inline void r4_dequant_u4_16_bf4(uint2 w2, float sc, float bi, threadgroup bfloat4* dst) {
    const float b_off = bi - 128.0f * sc;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint w = w2[i];
        const ushort4 n0 = ushort4(w & 15u, (w >> 4) & 15u, (w >> 8) & 15u, (w >> 12) & 15u);
        const ushort4 n1 = ushort4((w >> 16) & 15u, (w >> 20) & 15u, (w >> 24) & 15u, (w >> 28) & 15u);
        dst[2 * i + 0] = bfloat4(fma(float4(as_type<bfloat4>(n0 | ushort4(0x4300u))), sc, b_off));
        dst[2 * i + 1] = bfloat4(fma(float4(as_type<bfloat4>(n1 | ushort4(0x4300u))), sc, b_off));
    }
}

inline short2 r4_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

template <typename P>
inline void r4_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r4_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. Direct-Gather BM=128 BN=64(32G+32U) BK=128 NAX MoE Gate+Up+SwiGLU
//    - ZERO moe_pf_gather_x DRAM copy (-402 MB/layer)!
//    - ZERO TG SwiGLU epilogue (each SG holds matching Gate+Up in registers)!
//    - Padded Ws[64*136] (17 KB, zero bank conflicts) + 0x4300 bitwise dequant!
//    - 2D panel swizzle (GT_GROUP=8) for L2 weight reuse across expert tiles!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_up_seg128_mlx4(
    device const bfloat* x_norm     [[buffer(0)]], // [B, 6144]
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* sorted_tok [[buffer(7)]],
    device const uint32_t* tile_exp [[buffer(8)]],
    device const uint32_t* tile_m0  [[buffer(9)]],
    device const uint32_t* tile_mc  [[buffer(10)]],
    device bfloat* act_packed       [[buffer(11)]], // [B*8, 2048]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint n_mtiles = num_tgs >> 6; // 64 N-tiles (2048 / 32)
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid >> 6;
    const uint m_tile = stripe_tile_id(m_tile_raw, n_mtiles);
    const uint n_tile = tgid & 63u;
    const uint e  = tile_exp[m_tile];
    const uint m0 = tile_m0[m_tile];
    const int  mc = (int)tile_mc[m_tile];
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, padded stride 136 = zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            a_off[m][i] = (uint64_t)sorted_tok[m0 + (uint)r] * 6144ull + (uint64_t)home.x;
        }
    }

    const uint rw = tid >> 2;          // 0..63
    const uint ch = tid & 3u;          // 0..3
    const uint goff = ch >> 1;         // 0 or 1
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u); // 0..31
    const uint64_t wrow = (uint64_t)e * 2048ull + n0 + n_loc;
    device const uint32_t* wbase = (is_up ? Wu : Wg) + wrow * 768ull + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   sbase = (is_up ? Su : Sg) + wrow * 96ull + goff;
    device const bfloat*   bbase = (is_up ? Bu : Bg) + wrow * 96ull + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 96u; g += 2u) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = x_norm + (uint64_t)g * 64ull;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r0 = home.y + i * 8;
            if (r0 < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    float gv = (float)(bfloat)c0_acc[i * 4 + j];
                    float uv = (float)(bfloat)c0_acc[8 + i * 4 + j];
                    o4[j] = (bfloat)(silu_f32(gv) * uv);
                }
                *(device bfloat4*)(act_packed + (uint64_t)(m0 + (uint)(tm + r0)) * 2048ull + col_base) = o4;
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r1 = 16 + home.y + i * 8;
                if (r1 < live) {
                    bfloat4 o4;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        float gv = (float)(bfloat)c1_acc[i * 4 + j];
                        float uv = (float)(bfloat)c1_acc[8 + i * 4 + j];
                        o4[j] = (bfloat)(silu_f32(gv) * uv);
                    }
                    *(device bfloat4*)(act_packed + (uint64_t)(m0 + (uint)(tm + r1)) * 2048ull + col_base) = o4;
                }
            }
        }
    }
}

// ============================================================================
// 2. BM=128 BN=64 BK=128 NAX MoE Down (K=2048, N=6144 = 96 N-tiles)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_dn_seg128_mlx4(
    device const bfloat* act_packed [[buffer(0)]], // [B*8, 2048]
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* tile_exp [[buffer(4)]],
    device const uint32_t* tile_m0  [[buffer(5)]],
    device const uint32_t* tile_mc  [[buffer(6)]],
    device bfloat* y_packed         [[buffer(7)]], // [B*8, 6144]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint n_mtiles = num_tgs / 96u; // 96 N-tiles (6144 / 64)
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid / 96u;
    const uint n_tile = tgid - m_tile_raw * 96u;
    const uint m_tile = stripe_tile_id(m_tile_raw, n_mtiles);
    const uint e  = tile_exp[m_tile];
    const uint m0 = tile_m0[m_tile];
    const int  mc = (int)tile_mc[m_tile];
    const uint h0 = n_tile * 64u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = act_packed + (uint64_t)(m0 + (uint)r0) * 2048ull + home.x;
    device const bfloat* xr1 = act_packed + (uint64_t)(m0 + (uint)r1) * 2048ull + home.x;
    device const bfloat* xr2 = act_packed + (uint64_t)(m0 + (uint)r2) * 2048ull + home.x;
    device const bfloat* xr3 = act_packed + (uint64_t)(m0 + (uint)r3) * 2048ull + home.x;

    const uint rw = tid >> 2;          // 0..63
    const uint ch = tid & 3u;          // 0..3
    const uint goff = ch >> 1;         // 0 or 1
    const uint64_t wrow = (uint64_t)e * 6144ull + h0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   sbase = Sd + wrow * 32ull + goff;
    device const bfloat*   bbase = Bd + wrow * 32ull + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 32u; g += 2u) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = y_packed + (uint64_t)(m0 + (uint)(tm + rr)) * 6144ull;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = y_packed + (uint64_t)(m0 + (uint)(tm + rr)) * 6144ull;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 3. Dense BM=128 BN=64 BK=128 NAX Q4 GEMM (K % 128 == 0, handles arbitrary N & M)
//    Grid = (ceil(N/64), ceil(M/128), 1), TG = (256)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_mlx4_nax_seg128(
    device const bfloat* A   [[buffer(0)]],
    device const uint32_t* W [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]],
    device void* C           [[buffer(5)]],
    constant MlxParams& p    [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    const int mc = (int)min(128u, p.M - m0);
    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* xr1 = A + (uint64_t)r1 * p.K + home.x;
    device const bfloat* xr2 = A + (uint64_t)r2 * p.K + home.x;
    device const bfloat* xr3 = A + (uint64_t)r3 * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint goff = ch >> 1;
    const uint r_glob = n0 + rw;
    const bool valid_r = (r_glob < p.N);
    const uint kw = p.K >> 3;
    const uint kg = p.K >> 6;
    device const uint32_t* wbase = W + (uint64_t)r_glob * kw + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   sbase = S + (uint64_t)r_glob * kg + goff;
    device const bfloat*   bbase = B_bias + (uint64_t)r_glob * kg + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < kg; g += 2u) {
        uint4 w4 = uint4(0u);
        float sc = 0.0f, bi = 0.0f;
        if (valid_r) {
            w4 = *(device const uint4*)(wbase + g * 8u);
            sc = (float)sbase[g]; bi = (float)bbase[g];
        }
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) wdst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const bool is_bf = (p.flags & 1u) != 0u;
        const bool add_r = (p.flags & 2u) != 0u;
        const bool qhead = (p.flags & 4u) != 0u;
        if (qhead) {
            const uint h = n0 >> 8;
            const uint hc0 = (n0 & 255u) + (uint)tn + (uint)home.x;
            const uint hc1 = hc0 + 16u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = (device bfloat*)C + ((uint64_t)h * p.M + (m0 + (uint)(tm + rr))) * 256ull;
                    *(device bfloat4*)(dst + hc0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                    *(device bfloat4*)(dst + hc1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
                }
            }
            if (live > 16) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int rr = 16 + home.y + i * 8;
                    if (rr < live) {
                        device bfloat* dst = (device bfloat*)C + ((uint64_t)h * p.M + (m0 + (uint)(tm + rr))) * 256ull;
                        *(device bfloat4*)(dst + hc0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                        *(device bfloat4*)(dst + hc1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                    }
                }
            }
            return;
        }
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = 0 + home.y + i * 8;
            if (rr < live) {
                const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                if (is_bf && !add_r) {
                    if (col0 + 3u < p.N) {
                        *(device bfloat4*)((device bfloat*)C + row_off + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                    } else {
                        for (short j = 0; j < 4; ++j) if (col0 + (uint)j < p.N) ((device bfloat*)C)[row_off + col0 + (uint)j] = (bfloat)c0_acc[i*4+j];
                    }
                    if (col1 + 3u < p.N) {
                        *(device bfloat4*)((device bfloat*)C + row_off + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
                    } else {
                        for (short j = 0; j < 4; ++j) if (col1 + (uint)j < p.N) ((device bfloat*)C)[row_off + col1 + (uint)j] = (bfloat)c0_acc[8+i*4+j];
                    }
                } else {
                    for (short j = 0; j < 4; ++j) {
                        if (col0 + (uint)j < p.N) {
                            uint64_t off = row_off + col0 + (uint)j;
                            float v = c0_acc[i*4+j] + (add_r ? (float)aux[off] : 0.0f);
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
                        }
                        if (col1 + (uint)j < p.N) {
                            uint64_t off = row_off + col1 + (uint)j;
                            float v = c0_acc[8+i*4+j] + (add_r ? (float)aux[off] : 0.0f);
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
                        }
                    }
                }
            }
        }
        if (live > 16) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = 16 + home.y + i * 8;
            if (rr < live) {
                const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                if (is_bf && !add_r) {
                    if (col0 + 3u < p.N) {
                        *(device bfloat4*)((device bfloat*)C + row_off + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    } else {
                        for (short j = 0; j < 4; ++j) if (col0 + (uint)j < p.N) ((device bfloat*)C)[row_off + col0 + (uint)j] = (bfloat)c1_acc[i*4+j];
                    }
                    if (col1 + 3u < p.N) {
                        *(device bfloat4*)((device bfloat*)C + row_off + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                    } else {
                        for (short j = 0; j < 4; ++j) if (col1 + (uint)j < p.N) ((device bfloat*)C)[row_off + col1 + (uint)j] = (bfloat)c1_acc[8+i*4+j];
                    }
                } else {
                    for (short j = 0; j < 4; ++j) {
                        if (col0 + (uint)j < p.N) {
                            uint64_t off = row_off + col0 + (uint)j;
                            float v = c1_acc[i*4+j] + (add_r ? (float)aux[off] : 0.0f);
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
                        }
                        if (col1 + (uint)j < p.N) {
                            uint64_t off = row_off + col1 + (uint)j;
                            float v = c1_acc[8+i*4+j] + (add_r ? (float)aux[off] : 0.0f);
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
                        }
                    }
                }
            }
        }
        }
    }
}

// ============================================================================
// 4. High-Throughput 8-SG BM=128 MLA embed_q + RoPE (BK=64, Ws[64*72], ZERO smQ!)
//    Grid = (8, ceil(B/128), 64), TG = (256)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_absorb_q_rope_seg128_mlx4(
    device const bfloat* Q         [[buffer(0)]], // [B, 64, 256]
    device const uint32_t* W       [[buffer(1)]], // [64, 512, 24]
    device const bfloat* S         [[buffer(2)]], // [64, 512, 3]
    device const bfloat* B_bias    [[buffer(3)]], // [64, 512, 3]
    device const float* inv_freq   [[buffer(4)]], // [32]
    device const uint32_t* pos_ids [[buffer(5)]], // [B]
    device bfloat* q_lat           [[buffer(6)]], // [B, 64, 576]
    constant MlaHeadProjParams& p  [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x; // 0..7 -> n0 = n_tile * 64
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.B || h >= 64u) return;
    const int mc = (int)min(128u, p.B - m0);
    const uint n0 = n_tile * 64u;
    const uint tid = sg * 32u + lane;

    if (n_tile == 0u) {
        const uint pair = lane;
        for (uint r = sg; r < (uint)mc; r += 8u) {
            device const bfloat* qpe = Q + ((uint64_t)(m0 + r) * 64u + h) * 256u + 192u;
            float x0 = (float)qpe[pair * 2u + 0u];
            float x1 = (float)qpe[pair * 2u + 1u];
            float ang = (float)pos_ids[m0 + r] * inv_freq[pair];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            device bfloat* dst_pe = q_lat + ((uint64_t)(m0 + r) * 64u + h) * 576u + 512u;
            dst_pe[pair * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            dst_pe[pair * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        }
    }

    threadgroup bfloat Ws[64 * 72]; // 9.0 KiB, padded stride 72 = zero bank conflicts

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* qr0 = Q + ((uint64_t)r0 * 64u + h) * 256u + home.x;
    device const bfloat* qr1 = Q + ((uint64_t)r1 * 64u + h) * 256u + home.x;
    device const bfloat* qr2 = Q + ((uint64_t)r2 * 64u + h) * 256u + home.x;
    device const bfloat* qr3 = Q + ((uint64_t)r3 * 64u + h) * 256u + home.x;

    const uint rw = tid >> 2;          // 0..63
    const uint ch = tid & 3u;          // 0..3 -> 16 elements each = 64 total!
    const uint r_glob_w = n0 + rw;
    device const uint32_t* wh = W + ((uint64_t)h * 512u + r_glob_w) * 24u + ch * 2u;
    device const bfloat*   sh = S + ((uint64_t)h * 512u + r_glob_w) * 3u;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 512u + r_glob_w) * 3u;
    threadgroup bfloat4*   wdst = (threadgroup bfloat4*)(Ws + rw * 72u + ch * 16u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 3u; ++g) {
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint2 w2 = *(device const uint2*)(wh + g * 8u);
        r4_dequant_u4_16_bf4(w2, (float)sh[g], (float)bh[g], wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r4_load_b_tg(pb, Ws, 72, tn, koff, home);
                r4_load_a_dev(pa, qr0 + kbase + koff, qr1 + kbase + koff);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r4_load_a_dev(pa, qr2 + kbase + koff, qr3 + kbase + koff);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = q_lat + ((uint64_t)(m0 + (uint)(tm + rr)) * 64u + h) * 576u;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = q_lat + ((uint64_t)(m0 + (uint)(tm + rr)) * 64u + h) * 576u;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 5. High-Throughput 8-SG BM=128 MLA unembed_out (BK=128, Ws[64*136], ZERO smO!)
//    Grid = (4, ceil(B/128), 64), TG = (256)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_unembed_out_seg128_mlx4(
    device const bfloat* o_lat     [[buffer(0)]], // [B, 64, 512]
    device const uint32_t* W       [[buffer(1)]], // [64, 256, 64]
    device const bfloat* S         [[buffer(2)]], // [64, 256, 8]
    device const bfloat* B_bias    [[buffer(3)]], // [64, 256, 8]
    device bfloat* out             [[buffer(4)]], // [B, 64, 256]
    constant MlaHeadProjParams& p  [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x; // 0..3 -> n0 = n_tile * 64
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.B || h >= 64u) return;
    const int mc = (int)min(128u, p.B - m0);
    const uint n0 = n_tile * 64u;
    const uint tid = sg * 32u + lane;

    threadgroup bfloat Ws[64 * 136];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* oh = o_lat + (uint64_t)h * p.B * 512ull + home.x;
    device const bfloat* or0 = oh + (uint64_t)r0 * 512ull;
    device const bfloat* or1 = oh + (uint64_t)r1 * 512ull;
    device const bfloat* or2 = oh + (uint64_t)r2 * 512ull;
    device const bfloat* or3 = oh + (uint64_t)r3 * 512ull;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint goff = ch >> 1;
    const uint r_glob_w = n0 + rw;
    device const uint32_t* wh = W + ((uint64_t)h * 256u + r_glob_w) * 64u + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   sh = S + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    threadgroup bfloat4*   wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 8u; g += 2u) {
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 w4 = *(device const uint4*)(wh + g * 8u);
        r4_dequant_u4_32_bf4(w4, (float)sh[g], (float)bh[g], wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, or0 + kbase + koff, or1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, or2 + kbase + koff, or3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = out + ((uint64_t)(m0 + (uint)(tm + rr)) * 64u + h) * 256u;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = out + ((uint64_t)(m0 + (uint)(tm + rr)) * 64u + h) * 256u;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 6. 8-bit (256-bin) Exact Byte-Radix Top-2048 Selection (4 passes vs 8!)
//    Grid = (B_blk), TG = (256)
// ============================================================================
kernel void mla_index_topk_r8(
    device const float* scores     [[buffer(0)]],
    device const uint32_t* pos_ids [[buffer(1)]],
    device int32_t* sel_idx        [[buffer(2)]],
    constant IdxTopkParams& p      [[buffer(3)]],
    uint b_loc                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (b_loc >= p.B) return;
    uint b = p.row_off + b_loc;
    uint vis = pos_ids[b] + 1u;
    device int32_t* dst = sel_idx + (uint64_t)b * p.topk;
    if (vis <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) dst[i] = (i < vis) ? (int32_t)i : -1;
        return;
    }

    device const float* sc = scores + (uint64_t)b_loc * p.score_stride;
    threadgroup atomic_uint hist[256];
    threadgroup uint s_prefix, s_mask, s_rem, s_done;
    if (tid == 0u) { s_prefix = 0u; s_mask = 0u; s_rem = p.topk; s_done = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (s_done != 0u) break;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = s_prefix;
        uint mask = s_mask;
        for (uint i = tid; i < vis; i += 256u) {
            uint key = float_to_order_key(sc[i]);
            if ((key & mask) == pref) {
                atomic_fetch_add_explicit(&hist[(key >> (uint)shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint first = 255u - 8u * lane;
            uint counts[8];
            uint sum = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                counts[j] = atomic_load_explicit(&hist[first - j], memory_order_relaxed);
                sum += counts[j];
            }
            uint prior = simd_prefix_exclusive_sum(sum);
            uint need = s_rem;
            if (prior < need && need <= prior + sum) {
                for (uint j = 0u; j < 8u; ++j) {
                    if (prior + counts[j] >= need) {
                        uint chosen = first - j;
                        s_prefix = pref | (chosen << (uint)shift);
                        s_mask = mask | (255u << (uint)shift);
                        s_rem = need - prior;
                        if (prior + counts[j] == need) s_done = 1u;
                        break;
                    }
                    prior += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thresh = s_prefix;

    threadgroup atomic_uint out_cnt;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < vis; i += 256u) {
        if (float_to_order_key(sc[i]) > thresh) {
            uint k = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (k < p.topk) dst[k] = (int32_t)i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < vis; i += 256u) {
        if (float_to_order_key(sc[i]) == thresh) {
            uint k = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (k < p.topk) dst[k] = (int32_t)i;
        }
    }
}

// ============================================================================
// 7. 4-Row Batched Indexer NAX Scoring (4x fewer idx_k_cache reads!)
//    Grid = (ceil(max_vis / 64), ceil(B_blk / 4)), TG = (128)
// ============================================================================
kernel void mla_index_score_nax_4r(
    device bfloat* iq               [[buffer(0)]], // [B_tot, 32, 128]
    device const bfloat* x_proj     [[buffer(1)]], // [B_tot, x_stride] (iw at +2752)
    device const bfloat* idx_k_cache[[buffer(2)]], // [n_slots, max_ctx, 128]
    device const uint32_t* pos_ids  [[buffer(3)]], // [B_tot]
    device const uint32_t* slot_ids [[buffer(4)]], // [B_tot]
    device float* scores            [[buffer(5)]], // [B_blk, score_stride]
    constant IdxScoreParams& p      [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint b_loc0 = tgid.y * 4u;
    if (b_loc0 >= p.B) return;
    const uint n_rows = min(4u, p.B - b_loc0);
    const uint k0 = tgid.x * 64u;

    // Check max pos & common slot across the 4 rows
    uint max_p = 0u;
    uint slot0 = slot_ids[p.row_off + b_loc0];
    bool same_slot = true;
    for (uint r = 0u; r < n_rows; ++r) {
        uint pos = pos_ids[p.row_off + b_loc0 + r];
        if (pos > max_p) max_p = pos;
        if (slot_ids[p.row_off + b_loc0 + r] != slot0) same_slot = false;
    }
    if (k0 > max_p) return;

    // Stage K[k0..k0+63, 0..127] ONCE into TG memory if same_slot (always true during prefill!)
    threadgroup bfloat smK[64 * 128]; // 16 KB
    threadgroup float smW[32];
    threadgroup float smS[32 * 64];   // 8 KB

    const uint k_cnt_max = min(64u, max_p + 1u - k0);
    if (same_slot) {
        device const ulong2* ksrc = (device const ulong2*)(idx_k_cache + (uint64_t)slot0 * p.idx_stride + (uint64_t)k0 * 128u);
        threadgroup ulong2* kdst = (threadgroup ulong2*)smK;
        uint n_u2 = k_cnt_max * 16u; // 128 bfloats = 16 ulong2 per key
        for (uint i = tid; i < 64u * 16u; i += 128u) {
            kdst[i] = (i < n_u2) ? ksrc[i] : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tSmK = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smK, extents<int32_t, 128, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint r = 0u; r < n_rows; ++r) {
        const uint b_loc = b_loc0 + r;
        const uint b = p.row_off + b_loc;
        const uint pos = pos_ids[b];
        if (k0 > pos) continue;
        const uint k_cnt = min(64u, pos + 1u - k0);
        const uint slot = slot_ids[b];

        if (!same_slot) {
            device const ulong2* ksrc = (device const ulong2*)(idx_k_cache + (uint64_t)slot * p.idx_stride + (uint64_t)k0 * 128u);
            threadgroup ulong2* kdst = (threadgroup ulong2*)smK;
            uint n_u2 = k_cnt * 16u;
            for (uint i = tid; i < 64u * 16u; i += 128u) {
                kdst[i] = (i < n_u2) ? ksrc[i] : ulong2(0ull);
            }
        }
        device const bfloat* wb = x_proj + (uint64_t)b * p.x_stride + 2752u;
        if (tid < 32u) smW[tid] = (float)wb[tid] * p.wscale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* qb = iq + (uint64_t)b * 32u * 128u;
        auto tQ = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qb, extents<int32_t, 128, 32>());
        auto cS = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tSmK), float>();
        op.run(tQ, tSmK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                uint ki = (uint)idx[0];
                uint hi = (uint)idx[1];
                if (ki < 64u && hi < 32u) {
                    smS[ki * 32u + hi] = max(cS[i], 0.0f) * smW[hi];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ki_red = tid >> 1;
        uint h_half = (tid & 1u) * 16u;
        float acc = 0.0f;
        if (ki_red < k_cnt) {
            uint base = ki_red * 32u + h_half;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 16u; ++h) acc += smS[base + h];
        }
        acc += simd_shuffle_xor(acc, ushort(1));
        if ((tid & 1u) == 0u && ki_red < k_cnt) {
            scores[(uint64_t)b_loc * p.score_stride + k0 + ki_red] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. Optimized Absorbed FlashMLA Prefill:
//    - Reversed row scheduling (longest 16-tile rows first -> zero tail wave!)
//    - Homogeneous native NAX PV (half*half or bfloat*bfloat vs mixed half*bfloat!)
//    - Hoisted V row pointers outside np loop
// ============================================================================
template <typename PVType>
inline void mla_sdpa_mpp_pf_v2_impl(
    device const bfloat* q_lat,
    device const bfloat* kv_cache,
    device const int32_t* sel_idx,
    device const uint32_t* pos_ids,
    device const uint32_t* slot_ids,
    device bfloat* o_lat,
    constant MlaNaxPfParams& p,
    threadgroup int (*key_at)[128],
    threadgroup float (*red_max)[4][16],
    threadgroup float (*red_sum)[4][16],
    threadgroup PVType (*p_hi)[8][256],
    uint2 group,
    uint sg,
    uint lane
) {
    constexpr int GM_D = 576, GM_RANK = 512, GM_HEADS = 64, GM_BK = 128;
    const uint row = p.B - 1u - group.y; // Schedule longest rows first!
    const uint half_heads = group.x;
    if (group.y >= p.B || half_heads >= 2u) return;

    const uint pos = pos_ids[row];
    const uint slot = slot_ids[row];
    const uint vis = pos + 1u;
    const bool use_sparse = (vis > p.topk);
    const int count = (int)(use_sparse ? p.topk : vis);
    const int tiles = (count + GM_BK - 1) / GM_BK;

    device const bfloat* keys = kv_cache + (uint64_t)slot * p.kv_stride;
    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.topk) : nullptr;

    const float scale_log2 = p.scale * 1.44269504088896341f;
    const uint tid = sg * 32u + lane;
    const int hg = (int)sg / 4;
    const int j4 = (int)sg % 4;
    const int head0 = (int)half_heads * 32 + hg * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<PVType, PVType, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<PVType, PVType, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    device const bfloat* query = q_lat + (uint64_t)row * GM_HEADS * GM_D;
    device const bfloat* qr0 = query + (uint64_t)(head0 + fm) * GM_D + fn;
    device const bfloat* qr1 = query + (uint64_t)(head0 + fm + 8) * GM_D + fn;

    const auto stage = [&](int t, int b) {
        if (tid < uint(GM_BK)) {
            const int at = t * GM_BK + (int)tid;
            int k = -1;
            if (at < count) {
                k = use_sparse ? (int)list[at] : at;
                if (k < 0 || k > (int)pos) k = -1;
            }
            key_at[b][tid] = k;
        }
    };

    if (tiles > 0) stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(GM_BK, count - t * GM_BK);

        auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            device const bfloat* kr[2][2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int k = key_at[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    kr[tn][i] = keys + (int64_t)max(k, 0) * GM_D + fn;
                }
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_D; kk += 16) {
                const bfloat4 qv0 = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 qv1 = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = qv0[j]; qa[4 + j] = qv1[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kr[tn][i] + kk);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0 && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            vec<PVType, 8> h;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    h[i * 4 + j] = PVType(e);
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<PVType, 8>*>(&p_hi[hg][step][lane * 8]) = h;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<PVType, 8> h = *reinterpret_cast<const threadgroup vec<PVType, 8>*>(&p_hi[hg][step][lane * 8]);
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);
            device const bfloat* v0 = keys + k0 * GM_D + j4 * 128 + fn;
            device const bfloat* v1 = keys + k1 * GM_D + j4 * 128 + fn;

            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                const int at0 = np * 32;
                const bfloat4 a0 = *(device const bfloat4*)(v0 + at0);
                const bfloat4 b0 = *(device const bfloat4*)(v1 + at0);
                const bfloat4 a1 = *(device const bfloat4*)(v0 + at0 + 16);
                const bfloat4 b1 = *(device const bfloat4*)(v1 + at0 + 16);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pb[0 + j]  = PVType(a0[j]);
                    pb[4 + j]  = PVType(b0[j]);
                    pb[8 + j]  = PVType(a1[j]);
                    pb[12 + j] = PVType(b1[j]);
                }
                if (np == 0)      pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else              pv_op.run(pa, pb, o3);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint h_out = head0 + (uint)fm + (uint)i * 8u;
        device bfloat* o = (p.B > 32u)
            ? (o_lat + ((uint64_t)h_out * p.B + (uint64_t)row) * GM_RANK + j4 * 128 + fn)
            : (o_lat + ((uint64_t)row * GM_HEADS + (uint64_t)h_out) * GM_RANK + j4 * 128 + fn);
        const float inv_l = l_run[i] > 0.0f ? (1.0f / l_run[i]) : 0.0f;
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
                o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
            }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_mpp_pf_bf(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* kv_cache [[buffer(1)]],
    device const int32_t* sel_idx [[buffer(2)]], device const uint32_t* pos_ids [[buffer(3)]],
    device const uint32_t* slot_ids [[buffer(4)]], device bfloat* o_lat [[buffer(5)]],
    constant MlaNaxPfParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int key_at[2][128]; threadgroup float red_max[2][4][16]; threadgroup float red_sum[2][4][16]; threadgroup bfloat p_hi[2][8][256];
    mla_sdpa_mpp_pf_v2_impl<bfloat>(q_lat, kv_cache, sel_idx, pos_ids, slot_ids, o_lat, p, key_at, red_max, red_sum, p_hi, group, sg, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_mpp_pf_fp16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* kv_cache [[buffer(1)]],
    device const int32_t* sel_idx [[buffer(2)]], device const uint32_t* pos_ids [[buffer(3)]],
    device const uint32_t* slot_ids [[buffer(4)]], device bfloat* o_lat [[buffer(5)]],
    constant MlaNaxPfParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int key_at[2][128]; threadgroup float red_max[2][4][16]; threadgroup float red_sum[2][4][16]; threadgroup half p_hi[2][8][256];
    mla_sdpa_mpp_pf_v2_impl<half>(q_lat, kv_cache, sel_idx, pos_ids, slot_ids, o_lat, p, key_at, red_max, red_sum, p_hi, group, sg, lane);
}

// ============================================================================
// 9. Non-Absorbed Masked FlashMLA (D_qk=256, D_v=256 -> 2.125x fewer FLOPs!)
//    Used for L_kv <= 4096 (covers 100% of 4K prefill & Chunk 0 of 16K!)
//    100% mathematically lossless (exact causal + exact sel_idx sparse bitmask).
// ============================================================================
struct MlaNonAbsParams {
    uint32_t B;
    uint32_t L_kv;
    uint32_t kv_stride; // max_ctx * 576
    uint32_t slot;
    uint32_t topk;      // 2048
    uint32_t mask_words;// ceil(L_kv / 32) <= 128
    uint32_t use_mask;  // 1 if max_pos >= topk
    float scale;        // 0.0625
};

// 9a. In-place RoPE on Q_full[b, h, 192..255]
// Grid = (64, ceil(B/8), 1), TG = (256 = 8 SGs x 32 pairs)
kernel void mla_q_rope_inplace(
    device bfloat* Q               [[buffer(0)]], // [B, 64, 256]
    device const float* inv_freq   [[buffer(1)]], // [32]
    device const uint32_t* pos_ids [[buffer(2)]], // [B]
    constant MlaNonAbsParams& p    [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint b = tgid.y * 8u + sg;
    if (h >= 64u || b >= p.B) return;
    device bfloat* qpe = Q + ((uint64_t)b * 64u + h) * 256u + 192u;
    const float x0 = (float)qpe[lane * 2u + 0u];
    const float x1 = (float)qpe[lane * 2u + 1u];
    const float ang = (float)pos_ids[b] * inv_freq[lane];
    const float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
    qpe[lane * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
    qpe[lane * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
}

// 9b. Project c_kv[0..L_kv-1, 0..511] @ embed_q[h, 0..511, 0..191] -> K_full[h, t, 0..191] (head-major!)
//     Tile 0 also copies k_pe[t, 512..575] -> K_full[h, t, 192..255]
//     Grid = (3, ceil(L_kv/128), 64), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_kv_proj_k_seg128_mlx4(
    device const bfloat* kv_cache [[buffer(0)]], // [n_slots, max_ctx, 576]
    device const uint32_t* W      [[buffer(1)]], // [64, 512, 24] (embed_q: N=512, K=192)
    device const bfloat* S        [[buffer(2)]], // [64, 512, 3]
    device const bfloat* B_bias   [[buffer(3)]], // [64, 512, 3]
    device bfloat* K_full         [[buffer(4)]], // [64, L_kv, 256] head-major!
    constant MlaNonAbsParams& p   [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint j_tile = tgid.x; // 0..2 (each 64 dims = 1 exact Q4 group of 64!)
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.L_kv || h >= 64u || j_tile >= 3u) return;
    const int mc = (int)min(128u, p.L_kv - m0);
    const uint j0 = j_tile * 64u;
    const uint tid = sg * 32u + lane;
    device const bfloat* kv_base = kv_cache + (uint64_t)p.slot * p.kv_stride;
    device bfloat* k_head = K_full + (uint64_t)h * p.L_kv * 256ull;

    // Tile 0 copies k_pe[m0..m0+mc-1, 512..575] -> K_full[h, m0..m0+mc-1, 192..255]
    if (j_tile == 0u) {
        const uint c4 = (tid & 15u) * 4u; // 0, 4, ..., 60 (16 threads per row = 64 bfloats!)
        for (uint r = (tid >> 4); r < (uint)mc; r += 16u) {
            *(device bfloat4*)(k_head + (uint64_t)(m0 + r) * 256ull + 192u + c4) =
                *(device const bfloat4*)(kv_base + (uint64_t)(m0 + r) * 576ull + 512u + c4);
        }
    }

    threadgroup bfloat Ws[128 * 72]; // [d=0..127, j=0..63] padded stride 72 = 18.0 KiB, halves barriers (8 vs 16)!

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* kr0 = kv_base + (uint64_t)r0 * 576ull + home.x;
    device const bfloat* kr1 = kv_base + (uint64_t)r1 * 576ull + home.x;
    device const bfloat* kr2 = kv_base + (uint64_t)r2 * 576ull + home.x;
    device const bfloat* kr3 = kv_base + (uint64_t)r3 * 576ull + home.x;

    const uint rw = tid >> 2;  // 0..63
    const uint ch = tid & 3u;  // 0..3 (16 elements within j_tile*64..j_tile*64+63)
    threadgroup bfloat4* wdst0 = (threadgroup bfloat4*)(Ws + rw * 72u + ch * 16u);
    threadgroup bfloat4* wdst1 = (threadgroup bfloat4*)(Ws + (rw + 64u) * 72u + ch * 16u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint d0 = 0u; d0 < 512u; d0 += 128u) {
        const uint64_t dg0 = (uint64_t)h * 512ull + d0 + rw;
        const uint64_t dg1 = dg0 + 64ull;
        const uint2 w2_0 = *(device const uint2*)(W + dg0 * 24ull + j_tile * 8u + ch * 2u);
        const float sc0 = (float)S[dg0 * 3ull + j_tile], bi0 = (float)B_bias[dg0 * 3ull + j_tile];
        const uint2 w2_1 = *(device const uint2*)(W + dg1 * 24ull + j_tile * 8u + ch * 2u);
        const float sc1 = (float)S[dg1 * 3ull + j_tile], bi1 = (float)B_bias[dg1 * 3ull + j_tile];
        if (d0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_16_bf4(w2_0, sc0, bi0, wdst0);
        r4_dequant_u4_16_bf4(w2_1, sc1, bi1, wdst1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    const threadgroup bfloat* b0 = Ws + (koff + home.y) * 72 + (tn + home.x);
                    const threadgroup bfloat* b1 = b0 + 8 * 72;
                    const bfloat4 v0 = *(const threadgroup bfloat4*)(b0);
                    const bfloat4 v1 = *(const threadgroup bfloat4*)(b1);
                    const bfloat4 v2 = *(const threadgroup bfloat4*)(b0 + 16);
                    const bfloat4 v3 = *(const threadgroup bfloat4*)(b1 + 16);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        pb[0 + j] = v0[j]; pb[4 + j] = v1[j];
                        pb[8 + j] = v2[j]; pb[12 + j] = v3[j];
                    }
                    r4_load_a_dev(pa, kr0 + d0 + koff, kr1 + d0 + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, kr2 + d0 + koff, kr3 + d0 + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = j0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = k_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = k_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// 9c. Project c_kv[0..L_kv-1, 0..511] @ unembed_out[h, 0..255, 0..511]^T -> V_full[h, t, 0..255] (head-major!)
//     Grid = (4, ceil(L_kv/128), 64), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_kv_proj_v_seg128_mlx4(
    device const bfloat* kv_cache [[buffer(0)]], // [n_slots, max_ctx, 576]
    device const uint32_t* W      [[buffer(1)]], // [64, 256, 64]
    device const bfloat* S        [[buffer(2)]], // [64, 256, 8]
    device const bfloat* B_bias   [[buffer(3)]], // [64, 256, 8]
    device bfloat* V_full         [[buffer(4)]], // [64, L_kv, 256] head-major!
    constant MlaNonAbsParams& p   [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x; // 0..3
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.L_kv || h >= 64u) return;
    const int mc = (int)min(128u, p.L_kv - m0);
    const uint n0 = n_tile * 64u;
    const uint tid = sg * 32u + lane;
    device const bfloat* kv_base = kv_cache + (uint64_t)p.slot * p.kv_stride;
    device bfloat* v_head = V_full + (uint64_t)h * p.L_kv * 256ull;

    threadgroup bfloat Ws[64 * 136];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* vr0 = kv_base + (uint64_t)r0 * 576ull + home.x;
    device const bfloat* vr1 = kv_base + (uint64_t)r1 * 576ull + home.x;
    device const bfloat* vr2 = kv_base + (uint64_t)r2 * 576ull + home.x;
    device const bfloat* vr3 = kv_base + (uint64_t)r3 * 576ull + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint goff = ch >> 1;
    const uint r_glob_w = n0 + rw;
    device const uint32_t* wh = W + ((uint64_t)h * 256u + r_glob_w) * 64u + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   sh = S + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    threadgroup bfloat4*   wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 8u; g += 2u) {
        const uint4 w4 = *(device const uint4*)(wh + g * 8u);
        const float sc = (float)sh[g], bi = (float)bh[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, vr0 + kbase + koff, vr1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, vr2 + kbase + koff, vr3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = v_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = v_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// 9d. Build exact [B, mask_words] bitmask from sel_idx[B, 2048]
//     Grid = (B, 1, 1), TG = (256)
kernel void mla_build_sparse_mask(
    device const int32_t* sel_idx  [[buffer(0)]], // [B, 2048]
    device const uint32_t* pos_ids [[buffer(1)]], // [B]
    device uint32_t* mask_out      [[buffer(2)]], // [B, mask_words]
    constant MlaNonAbsParams& p    [[buffer(3)]],
    uint b                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (b >= p.B) return;
    threadgroup atomic_uint m[272];
    for (uint i = tid; i < p.mask_words; i += 256u) atomic_store_explicit(&m[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pos = pos_ids[b];
    const uint vis = pos + 1u;
    if (vis <= p.topk) {
        for (uint i = tid; i < p.mask_words; i += 256u) {
            uint k0 = i * 32u;
            uint bits = 0u;
            if (k0 + 32u <= vis) bits = 0xFFFFFFFFu;
            else if (k0 < vis)   bits = (1u << (vis - k0)) - 1u;
            mask_out[(uint64_t)b * p.mask_words + i] = bits;
        }
        return;
    }

    device const int32_t* row = sel_idx + (uint64_t)b * p.topk;
    for (uint i = tid; i < p.topk; i += 256u) {
        int32_t k = row[i];
        if (k >= 0 && (uint)k <= pos && (uint)k < p.L_kv) {
            atomic_fetch_or_explicit(&m[(uint)k >> 5], 1u << ((uint)k & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.mask_words; i += 256u) {
        mask_out[(uint64_t)b * p.mask_words + i] = atomic_load_explicit(&m[i], memory_order_relaxed);
    }
}

// 9e. Non-Absorbed Masked FlashMLA (BQ=64, BK=64, D_qk=256, D_v=256, 8 SGs = 4x2, 9.2 KB TG mem!)
//     Grid = (64, ceil(B/64), 1), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_dense_nax_256(
    device const bfloat* Q_full    [[buffer(0)]], // [B, 64, 256]
    device const bfloat* K_full    [[buffer(1)]], // [64, L_kv, 256] head-major!
    device const bfloat* V_full    [[buffer(2)]], // [64, L_kv, 256] head-major!
    device const uint32_t* pos_ids [[buffer(3)]], // [B]
    device const uint32_t* mask_in [[buffer(4)]], // [B, mask_words]
    device bfloat* O_full          [[buffer(5)]], // [B, 64, 256]
    constant MlaNonAbsParams& p    [[buffer(6)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint h = group.x;
    const uint n_qblks = (p.B + 63u) >> 6;
    if (h >= 64u || group.y >= n_qblks) return;
    // Reverse Q-block order so longest blocks run first (zero causal wave tail!)
    const uint q_blk = n_qblks - 1u - group.y;
    const uint q0 = q_blk * 64u;
    const int qc = (int)min(64u, p.B - q0);

    threadgroup float red_max[4][2][16];
    threadgroup float red_sum[4][2][16];
    threadgroup bfloat p_hi[4][4][256]; // 4 query-SGs x 4 steps of 16 keys x 256 = 8 KiB!

    const int sg_m = int(sg >> 1);  // 0..3 (16 queries each)
    const int sg_n = int(sg & 1u);  // 0..1 (32 keys in QK / 128 V-dims in PV)
    const int qm = sg_m * 16;
    const int live = clamp(qc - qm, 0, 16);
    const short2 home = r4_frag_home(lane);
    const short fm = home.y, fn = home.x;
    const bool row_writer = (lane & 9u) == 0u;
    const float scale_log2 = p.scale * 1.44269504088896341f;

    const uint qr_idx0 = q0 + (uint)min(qm + fm, qc - 1);
    const uint qr_idx1 = q0 + (uint)min(qm + fm + 8, qc - 1);
    const uint qpos0 = pos_ids[qr_idx0];
    const uint qpos1 = pos_ids[qr_idx1];
    const uint max_qpos_blk = pos_ids[q0 + (uint)(qc - 1)];
    const uint max_k_tiles = (min(max_qpos_blk + 1u, p.L_kv) + 63u) >> 6;

    device const bfloat* q_head = Q_full + (uint64_t)h * p.B * 256ull;
    device const bfloat* qr0 = q_head + (uint64_t)qr_idx0 * 256ull + fn;
    device const bfloat* qr1 = q_head + (uint64_t)qr_idx1 * 256ull + fn;
    device const bfloat* k_head = K_full + (uint64_t)h * p.L_kv * 256ull;
    device const bfloat* v_head = V_full + (uint64_t)h * p.L_kv * 256ull;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    const uint min_qpos_blk = pos_ids[q0];
    const bool use_mask = (p.use_mask != 0u) && (max_qpos_blk >= p.topk);
    device const uint32_t* mrow0 = use_mask ? (mask_in + (uint64_t)qr_idx0 * p.mask_words) : nullptr;
    device const uint32_t* mrow1 = use_mask ? (mask_in + (uint64_t)qr_idx1 * p.mask_words) : nullptr;

    for (uint kt = 0u; kt < max_k_tiles; ++kt) {
        const uint k0 = kt * 64u;
        const uint k_cnt = min(64u, p.L_kv - k0);
        const uint k_sg0 = k0 + (uint)sg_n * 32u;

        // Check sparse mask for this SG's 16 queries x 32 keys!
        uint32_t mb0 = 0xFFFFFFFFu, mb1 = 0xFFFFFFFFu;
        bool sg_any = (live > 0) && (k_sg0 < p.L_kv);
        if (sg_any && use_mask) {
            const uint mw = (k_sg0 >> 5);
            mb0 = (mw < p.mask_words) ? mrow0[mw] : 0u;
            mb1 = (mw < p.mask_words) ? mrow1[mw] : 0u;
            uint32_t any_w = simd_or(mb0 | mb1);
            sg_any = (any_w != 0u);
        } else if (sg_any) {
            // Pure causal skip if all 16 queries in this SG have pos < k_sg0
            uint32_t max_qp = simd_max(max(qpos0, qpos1));
            sg_any = (k_sg0 <= max_qp);
        }

        auto sc = qk_op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>())>,
            metal::remove_addrspace_t<decltype(qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>())>,
            float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (sg_any) {
            auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            const uint k_lim = p.L_kv - 1u;
            device const bfloat* kr00 = k_head + (uint64_t)min(k_sg0 + 0u + (uint)fm, k_lim) * 256ull + fn;
            device const bfloat* kr01 = k_head + (uint64_t)min(k_sg0 + 0u + (uint)(fm + 8), k_lim) * 256ull + fn;
            device const bfloat* kr10 = k_head + (uint64_t)min(k_sg0 + 16u + (uint)fm, k_lim) * 256ull + fn;
            device const bfloat* kr11 = k_head + (uint64_t)min(k_sg0 + 16u + (uint)(fm + 8), k_lim) * 256ull + fn;

            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < 256; kk += 16) {
                const bfloat4 qv0 = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 qv1 = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = qv0[j]; qa[4 + j] = qv1[j]; }
                const bfloat4 kv00 = *(device const bfloat4*)(kr00 + kk);
                const bfloat4 kv01 = *(device const bfloat4*)(kr01 + kk);
                const bfloat4 kv10 = *(device const bfloat4*)(kr10 + kk);
                const bfloat4 kv11 = *(device const bfloat4*)(kr11 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    kb[0 + j] = kv00[j]; kb[4 + j] = kv01[j];
                    kb[8 + j] = kv10[j]; kb[12 + j] = kv11[j];
                }
                qk_op.run(qa, kb, sc);
            }
        }

        // Fast interior causal path (zero bitmask/bounds checks for 95% of dense causal tiles!)
        const bool interior_dense = !use_mask && sg_any && (k_sg0 + 31u <= min_qpos_blk) && (k_sg0 + 31u < p.L_kv);
        bool ok0[2][4], ok1[2][4];
        if (interior_dense) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { ok0[tn][j] = true; ok1[tn][j] = true; }
        } else {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint kbit = (uint)tn * 16u + (uint)fn + (uint)j;
                    const uint kabs = k_sg0 + kbit;
                    const bool in_b = sg_any && (kabs < p.L_kv);
                    ok0[tn][j] = in_b && (kabs <= qpos0) && (!use_mask || ((mb0 >> kbit) & 1u) != 0u);
                    ok1[tn][j] = in_b && (kabs <= qpos1) && (!use_mask || ((mb1 >> kbit) & 1u) != 0u);
                }
            }
        }

        float pmx[2] = {-FLT_MAX, -FLT_MAX};
        if (sg_any) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    if (ok0[tn][j]) pmx[0] = max(pmx[0], float(sc[tn * 8 + 0 + j]));
                    if (ok1[tn][j]) pmx[1] = max(pmx[1], float(sc[tn * 8 + 4 + j]));
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                pmx[i] = max(pmx[i], simd_shuffle_xor(pmx[i], ushort(1)));
                pmx[i] = max(pmx[i], simd_shuffle_xor(pmx[i], ushort(8)));
            }
        }
        if (row_writer) {
            red_max[sg_m][sg_n][fm]     = pmx[0];
            red_max[sg_m][sg_n][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(red_max[sg_m][0][r], red_max[sg_m][1][r]);
            const float cand = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], cand);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        if (sg_any) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                vec<bfloat, 8> h8;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float e0 = ok0[tn][j] ? fast::exp2(float(sc[tn * 8 + 0 + j]) * scale_log2 - mnew[0]) : 0.0f;
                    const float e1 = ok1[tn][j] ? fast::exp2(float(sc[tn * 8 + 4 + j]) * scale_log2 - mnew[1]) : 0.0f;
                    h8[0 + j] = (bfloat)e0;
                    h8[4 + j] = (bfloat)e1;
                    rs[0] += e0;
                    rs[1] += e1;
                }
                const int step = sg_n * 2 + tn;
                *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][step][lane * 8]) = h8;
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                rs[i] += simd_shuffle_xor(rs[i], ushort(1));
                rs[i] += simd_shuffle_xor(rs[i], ushort(8));
            }
        } else {
            const vec<bfloat, 8> z8 = vec<bfloat, 8>((bfloat)0.0f);
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][sg_n * 2 + 0][lane * 8]) = z8;
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][sg_n * 2 + 1][lane * 8]) = z8;
        }
        if (row_writer) {
            red_sum[sg_m][sg_n][fm]     = rs[0];
            red_sum[sg_m][sg_n][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            const float sum0 = red_sum[sg_m][0][fm] + red_sum[sg_m][1][fm];
            const float sum1 = red_sum[sg_m][0][fm + 8] + red_sum[sg_m][1][fm + 8];
            const bool tile_has_prob = simd_any((sum0 + sum1) > 0.0f);
            if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 16; ++e) {
                    const float f = factor[(e >> 2) & 1];
                    o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
                }
            }
            l_run[0] = l_run[0] * factor[0] + sum0;
            l_run[1] = l_run[1] * factor[1] + sum1;

            if (tile_has_prob) {
                const int steps = (int)((k_cnt + 15u) >> 4);
                const uint k_lim = p.L_kv - 1u;
                for (short step = 0; step < steps; ++step) {
                    const vec<bfloat, 8> h8 = *reinterpret_cast<const threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][step][lane * 8]);
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 8; ++e) pa[e] = h8[e];
                    const uint kv0 = min(k0 + (uint)step * 16u + (uint)fm, k_lim);
                    const uint kv1 = min(k0 + (uint)step * 16u + (uint)(fm + 8), k_lim);
                    device const bfloat* v0 = v_head + (uint64_t)kv0 * 256ull + (uint)sg_n * 128u + fn;
                    device const bfloat* v1 = v_head + (uint64_t)kv1 * 256ull + (uint)sg_n * 128u + fn;

                    #pragma clang loop unroll(full)
                    for (short np = 0; np < 4; ++np) {
                        const int at0 = np * 32;
                        const bfloat4 a0 = *(device const bfloat4*)(v0 + at0);
                        const bfloat4 b0 = *(device const bfloat4*)(v1 + at0);
                        const bfloat4 a1 = *(device const bfloat4*)(v0 + at0 + 16);
                        const bfloat4 b1 = *(device const bfloat4*)(v1 + at0 + 16);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            pb[0 + j]  = a0[j]; pb[4 + j]  = b0[j];
                            pb[8 + j]  = a1[j]; pb[12 + j] = b1[j];
                        }
                        if (np == 0)      pv_op.run(pa, pb, o0);
                        else if (np == 1) pv_op.run(pa, pb, o1);
                        else if (np == 2) pv_op.run(pa, pb, o2);
                        else              pv_op.run(pa, pb, o3);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col_base = (uint)sg_n * 128u + (uint)fn;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = fm + i * 8;
            if (rr < live) {
                device bfloat* o = O_full + ((uint64_t)(q0 + (uint)(qm + rr)) * 64u + h) * 256u + col_base;
                const float inv_l = l_run[i] > 0.0f ? (1.0f / l_run[i]) : 0.0f;
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const short b = tn * 8 + i * 4;
                    *(device bfloat4*)(o + 0  + tn * 16) = bfloat4((bfloat)(o0[b+0]*inv_l), (bfloat)(o0[b+1]*inv_l), (bfloat)(o0[b+2]*inv_l), (bfloat)(o0[b+3]*inv_l));
                    *(device bfloat4*)(o + 32 + tn * 16) = bfloat4((bfloat)(o1[b+0]*inv_l), (bfloat)(o1[b+1]*inv_l), (bfloat)(o1[b+2]*inv_l), (bfloat)(o1[b+3]*inv_l));
                    *(device bfloat4*)(o + 64 + tn * 16) = bfloat4((bfloat)(o2[b+0]*inv_l), (bfloat)(o2[b+1]*inv_l), (bfloat)(o2[b+2]*inv_l), (bfloat)(o2[b+3]*inv_l));
                    *(device bfloat4*)(o + 96 + tn * 16) = bfloat4((bfloat)(o3[b+0]*inv_l), (bfloat)(o3[b+1]*inv_l), (bfloat)(o3[b+2]*inv_l), (bfloat)(o3[b+3]*inv_l));
                }
            }
        }
    }
}





// ============================================================================
// Move 37 R5: Contiguous Head-Major Q RoPE + Zero-Spill 2x4 BK=128 FlashMLA
// ============================================================================
kernel void mla_q_rope_head_inplace(
    device bfloat* Q_head          [[buffer(0)]], // [64, B, 256] contiguous head-major!
    device const float* inv_freq   [[buffer(1)]], // [32]
    device const uint32_t* pos_ids [[buffer(2)]], // [B]
    constant MlaNonAbsParams& p    [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint b = tgid.y * 8u + sg;
    if (h >= 64u || b >= p.B) return;
    device bfloat* qpe = Q_head + ((uint64_t)h * p.B + b) * 256u + 192u;
    const float x0 = (float)qpe[lane * 2u + 0u];
    const float x1 = (float)qpe[lane * 2u + 1u];
    const float ang = (float)pos_ids[b] * inv_freq[lane];
    const float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
    qpe[lane * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
    qpe[lane * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
}

// Move 37 R5: Zero-Spill 2x4 SG (BQ=32, BK=128, D_qk=256, D_v=256, 9.0 KB TG mem = 3 TGs/core!)
// - Only 2 output accumulators o0, o1 (32 floats vs 64 -> -32 regs, ZERO register spill!)
// - In-place score masking (eliminates 16-reg ok0/ok1 bool arrays!)
// - 2x fewer K-tiles (BK=128 vs 64 -> 2x fewer barriers, rescales, and Q reloads!)
// - Reads zero-copy contiguous head-major Q_head[64, B, 256] written directly by q_b_proj!
// Grid = (64, ceil(B/32), 1), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_dense_nax_256_bk128(
    device const bfloat* Q_head    [[buffer(0)]], // [64, B, 256] contiguous head-major!
    device const bfloat* K_full    [[buffer(1)]], // [64, L_kv, 256] head-major!
    device const bfloat* V_full    [[buffer(2)]], // [64, L_kv, 256] head-major!
    device const uint32_t* pos_ids [[buffer(3)]], // [B]
    device const uint32_t* mask_in [[buffer(4)]], // [B, mask_words]
    device bfloat* O_full          [[buffer(5)]], // [B, 64, 256]
    constant MlaNonAbsParams& p    [[buffer(6)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint h = group.x;
    const uint n_qblks = (p.B + 31u) >> 5;
    if (h >= 64u || group.y >= n_qblks) return;
    // Reverse Q-block order so longest blocks run first (zero causal wave tail!)
    const uint q_blk = n_qblks - 1u - group.y;
    const uint q0 = q_blk * 32u;
    const int qc = (int)min(32u, p.B - q0);

    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup bfloat p_hi[2][8][256]; // 2 query-SGs x 8 steps of 16 keys x 256 = 8 KiB!

    const int sg_m = int(sg >> 2);  // 0..1 (16 queries each)
    const int sg_n = int(sg & 3u);  // 0..3 (32 keys in QK / 64 V-dims in PV)
    const int qm = sg_m * 16;
    const int live = clamp(qc - qm, 0, 16);
    const short2 home = r4_frag_home(lane);
    const short fm = home.y, fn = home.x;
    const bool row_writer = (lane & 9u) == 0u;
    const float scale_log2 = p.scale * 1.44269504088896341f;

    const uint qr_idx0 = q0 + (uint)min(qm + fm, qc - 1);
    const uint qr_idx1 = q0 + (uint)min(qm + fm + 8, qc - 1);
    const uint qpos0 = pos_ids[qr_idx0];
    const uint qpos1 = pos_ids[qr_idx1];
    const uint min_qpos_blk = pos_ids[q0];
    const uint max_qpos_blk = pos_ids[q0 + (uint)(qc - 1)];
    const uint max_k_tiles = (min(max_qpos_blk + 1u, p.L_kv) + 127u) >> 7;

    device const bfloat* q_head = Q_head + (uint64_t)h * p.B * 256ull;
    device const bfloat* qr0 = q_head + (uint64_t)qr_idx0 * 256ull + fn;
    device const bfloat* qr1 = q_head + (uint64_t)qr_idx1 * 256ull + fn;
    device const bfloat* k_head = K_full + (uint64_t)h * p.L_kv * 256ull;
    device const bfloat* v_head = V_full + (uint64_t)h * p.L_kv * 256ull;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    const bool use_mask = (p.use_mask != 0u) && (max_qpos_blk >= p.topk);
    device const uint32_t* mrow0 = use_mask ? (mask_in + (uint64_t)qr_idx0 * p.mask_words) : nullptr;
    device const uint32_t* mrow1 = use_mask ? (mask_in + (uint64_t)qr_idx1 * p.mask_words) : nullptr;
    const uint k_lim = p.L_kv - 1u;

    for (uint kt = 0u; kt < max_k_tiles; ++kt) {
        const uint k0 = kt * 128u;
        const uint k_cnt = min(128u, p.L_kv - k0);
        const uint k_sg0 = k0 + (uint)sg_n * 32u;

        uint32_t mb0 = 0xFFFFFFFFu, mb1 = 0xFFFFFFFFu;
        bool sg_any = (live > 0) && (k_sg0 < p.L_kv);
        if (sg_any && use_mask) {
            const uint mw = (k_sg0 >> 5);
            mb0 = (mw < p.mask_words) ? mrow0[mw] : 0u;
            mb1 = (mw < p.mask_words) ? mrow1[mw] : 0u;
            sg_any = (simd_or(mb0 | mb1) != 0u);
        } else if (sg_any) {
            uint32_t max_qp = simd_max(max(qpos0, qpos1));
            sg_any = (k_sg0 <= max_qp);
        }

        auto sc = qk_op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>())>,
            metal::remove_addrspace_t<decltype(qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>())>,
            float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (sg_any) {
            auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            device const bfloat* kr00 = k_head + (uint64_t)min(k_sg0 + 0u + (uint)fm, k_lim) * 256ull + fn;
            device const bfloat* kr01 = k_head + (uint64_t)min(k_sg0 + 0u + (uint)(fm + 8), k_lim) * 256ull + fn;
            device const bfloat* kr10 = k_head + (uint64_t)min(k_sg0 + 16u + (uint)fm, k_lim) * 256ull + fn;
            device const bfloat* kr11 = k_head + (uint64_t)min(k_sg0 + 16u + (uint)(fm + 8), k_lim) * 256ull + fn;

            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < 256; kk += 16) {
                const bfloat4 qv0 = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 qv1 = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = qv0[j]; qa[4 + j] = qv1[j]; }
                const bfloat4 kv00 = *(device const bfloat4*)(kr00 + kk);
                const bfloat4 kv01 = *(device const bfloat4*)(kr01 + kk);
                const bfloat4 kv10 = *(device const bfloat4*)(kr10 + kk);
                const bfloat4 kv11 = *(device const bfloat4*)(kr11 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    kb[0 + j] = kv00[j]; kb[4 + j] = kv01[j];
                    kb[8 + j] = kv10[j]; kb[12 + j] = kv11[j];
                }
                qk_op.run(qa, kb, sc);
            }
        }

        // In-place score masking (ZERO ok0/ok1 register array!) + fast interior dense path
        const bool interior_dense = !use_mask && sg_any && (k_sg0 + 31u <= min_qpos_blk) && (k_sg0 + 31u < p.L_kv);
        float pmx[2] = {-FLT_MAX, -FLT_MAX};
        if (sg_any) {
            if (interior_dense) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        pmx[0] = max(pmx[0], float(sc[tn * 8 + 0 + j]));
                        pmx[1] = max(pmx[1], float(sc[tn * 8 + 4 + j]));
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const uint kbit = (uint)tn * 16u + (uint)fn + (uint)j;
                        const uint kabs = k_sg0 + kbit;
                        const bool in_b = (kabs < p.L_kv);
                        const bool ok0 = in_b && (kabs <= qpos0) && (!use_mask || ((mb0 >> kbit) & 1u) != 0u);
                        const bool ok1 = in_b && (kabs <= qpos1) && (!use_mask || ((mb1 >> kbit) & 1u) != 0u);
                        if (ok0) pmx[0] = max(pmx[0], float(sc[tn * 8 + 0 + j]));
                        else     sc[tn * 8 + 0 + j] = -FLT_MAX;
                        if (ok1) pmx[1] = max(pmx[1], float(sc[tn * 8 + 4 + j]));
                        else     sc[tn * 8 + 4 + j] = -FLT_MAX;
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                pmx[i] = max(pmx[i], simd_shuffle_xor(pmx[i], ushort(1)));
                pmx[i] = max(pmx[i], simd_shuffle_xor(pmx[i], ushort(8)));
            }
        }
        if (row_writer) {
            red_max[sg_m][sg_n][fm]     = pmx[0];
            red_max[sg_m][sg_n][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m01 = max(red_max[sg_m][0][r], red_max[sg_m][1][r]);
            const float m23 = max(red_max[sg_m][2][r], red_max[sg_m][3][r]);
            const float m = max(m01, m23);
            const float cand = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], cand);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        if (sg_any) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                vec<bfloat, 8> h8;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float s0 = float(sc[tn * 8 + 0 + j]);
                    const float s1 = float(sc[tn * 8 + 4 + j]);
                    const float e0 = (s0 > -1e30f) ? fast::exp2(s0 * scale_log2 - mnew[0]) : 0.0f;
                    const float e1 = (s1 > -1e30f) ? fast::exp2(s1 * scale_log2 - mnew[1]) : 0.0f;
                    h8[0 + j] = (bfloat)e0;
                    h8[4 + j] = (bfloat)e1;
                    rs[0] += e0;
                    rs[1] += e1;
                }
                const int step = sg_n * 2 + tn;
                *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][step][lane * 8]) = h8;
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                rs[i] += simd_shuffle_xor(rs[i], ushort(1));
                rs[i] += simd_shuffle_xor(rs[i], ushort(8));
            }
        } else {
            const vec<bfloat, 8> z8 = vec<bfloat, 8>((bfloat)0.0f);
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][sg_n * 2 + 0][lane * 8]) = z8;
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][sg_n * 2 + 1][lane * 8]) = z8;
        }
        if (row_writer) {
            red_sum[sg_m][sg_n][fm]     = rs[0];
            red_sum[sg_m][sg_n][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            const float sum0 = (red_sum[sg_m][0][fm] + red_sum[sg_m][1][fm]) + (red_sum[sg_m][2][fm] + red_sum[sg_m][3][fm]);
            const float sum1 = (red_sum[sg_m][0][fm + 8] + red_sum[sg_m][1][fm + 8]) + (red_sum[sg_m][2][fm + 8] + red_sum[sg_m][3][fm + 8]);
            const bool tile_has_prob = simd_any((sum0 + sum1) > 0.0f);
            if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 16; ++e) {
                    const float f = factor[(e >> 2) & 1];
                    o0[e] *= f; o1[e] *= f;
                }
            }
            l_run[0] = l_run[0] * factor[0] + sum0;
            l_run[1] = l_run[1] * factor[1] + sum1;

            if (tile_has_prob) {
                const int steps = (int)((k_cnt + 15u) >> 4);
                const uint v_col = (uint)sg_n * 64u + (uint)fn;
                for (short step = 0; step < steps; ++step) {
                    const vec<bfloat, 8> h8 = *reinterpret_cast<const threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][step][lane * 8]);
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 8; ++e) pa[e] = h8[e];
                    const uint kv0 = min(k0 + (uint)step * 16u + (uint)fm, k_lim);
                    const uint kv1 = min(k0 + (uint)step * 16u + (uint)(fm + 8), k_lim);
                    device const bfloat* v0 = v_head + (uint64_t)kv0 * 256ull + v_col;
                    device const bfloat* v1 = v_head + (uint64_t)kv1 * 256ull + v_col;

                    #pragma clang loop unroll(full)
                    for (short np = 0; np < 2; ++np) {
                        const int at0 = np * 32;
                        const bfloat4 a0 = *(device const bfloat4*)(v0 + at0);
                        const bfloat4 b0 = *(device const bfloat4*)(v1 + at0);
                        const bfloat4 a1 = *(device const bfloat4*)(v0 + at0 + 16);
                        const bfloat4 b1 = *(device const bfloat4*)(v1 + at0 + 16);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            pb[0 + j]  = a0[j]; pb[4 + j]  = b0[j];
                            pb[8 + j]  = a1[j]; pb[12 + j] = b1[j];
                        }
                        if (np == 0) pv_op.run(pa, pb, o0);
                        else         pv_op.run(pa, pb, o1);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col_base = (uint)sg_n * 64u + (uint)fn;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = fm + i * 8;
            if (rr < live) {
                device bfloat* o = O_full + ((uint64_t)(q0 + (uint)(qm + rr)) * 64u + h) * 256u + col_base;
                const float inv_l = l_run[i] > 0.0f ? (1.0f / l_run[i]) : 0.0f;
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const short b = tn * 8 + i * 4;
                    *(device bfloat4*)(o + 0  + tn * 16) = bfloat4((bfloat)(o0[b+0]*inv_l), (bfloat)(o0[b+1]*inv_l), (bfloat)(o0[b+2]*inv_l), (bfloat)(o0[b+3]*inv_l));
                    *(device bfloat4*)(o + 32 + tn * 16) = bfloat4((bfloat)(o1[b+0]*inv_l), (bfloat)(o1[b+1]*inv_l), (bfloat)(o1[b+2]*inv_l), (bfloat)(o1[b+3]*inv_l));
                }
            }
        }
    }
}
