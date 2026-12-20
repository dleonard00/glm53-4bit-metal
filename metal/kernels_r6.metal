// ============================================================================
// kernels_r6.metal — Move 37 R6 High-Throughput Metal 4.1 + NAX Kernels
//   1. Register-Shuffle 16-Row Batched NAX DSA Indexer (mla_index_score_nax_r6)
//      - 16 KB smK[64*128], ZERO smS, 1 barrier per 16 query rows x 64 keys!
//      - 8 SGs x 2 query rows = 16 query rows/TG sharing ONE K_idx load (16x less K traffic!)
//      - Transposed K[16,128] x Q[32,128]^T -> S[16 keys, 32 heads] in registers
//      - Direct 2-instruction simd_shuffle_xor(1, 8) weighted ReLU reduction!
//   2. Count-Split Double-Buffered BM=16 Q4 NAX MoE (B=2..64, MAX_DEC_B=64)
//      - moe_dedup_split_r6: 1-TG dedup splitting light (c<=th) vs heavy (c>th) experts
//      - moe_up_dedup_r6 / moe_dn_dedup_r6: stride-64 zero-barrier GEMV for c<=th
//      - moe_up_nax16_db_r6 / moe_dn_nax16_db_r6: TG=64 (2-SG), 17 KB Ws[2][64*68]
//        double-buffered BM=16 Hardware NAX, 1 barrier/K64, 0x4300 bitwise dequant!
// ============================================================================

// ============================================================================
// 1. Move 37 R6: Register-Shuffle 16-Row Batched NAX DSA Indexer
//    Grid = (ceil(max_vis / 64), ceil(B_blk / 16)), TG = (256 = 8 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_index_score_nax_r6(
    device const bfloat* iq          [[buffer(0)]], // [B_tot, 32, 128]
    device const bfloat* x_proj      [[buffer(1)]], // [B_tot, x_stride] (iw at +2752)
    device const uint64_t* idx_ptrs  [[buffer(2)]], // [MAX_SLOTS] per-slot idx_k_cache ptrs
    device const uint32_t* pos_ids   [[buffer(3)]], // [B_tot]
    device const uint32_t* slot_ids  [[buffer(4)]], // [B_tot]
    device float* scores             [[buffer(5)]], // [B_blk, score_stride]
    constant IdxScoreParams& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint b_loc0 = tgid.y * 16u;
    if (b_loc0 >= p.B) return;
    const uint n_rows = min(16u, p.B - b_loc0);
    const uint k0 = tgid.x * 64u;

    uint max_p = 0u;
    const uint slot0 = slot_ids[p.row_off + b_loc0];
    for (uint r = 0u; r < n_rows; ++r) {
        uint pos = pos_ids[p.row_off + b_loc0 + r];
        if (pos > max_p) max_p = pos;
    }
    if (max_p < 2048u || k0 > max_p) return;

    // Stage K[k0..k0+63, 0..127] ONCE into 16 KB threadgroup memory (shared by all 16 query rows!)
    threadgroup bfloat smK[64 * 128]; // 16.0 KiB -> 2 TGs/core!
    const uint k_cnt_max = min(64u, max_p + 1u - k0);
    device const bfloat* idx_base = (device const bfloat*)idx_ptrs[slot0];
    device const ulong2* ksrc = (device const ulong2*)(idx_base + (uint64_t)k0 * 128u);
    threadgroup ulong2* kdst = (threadgroup ulong2*)smK;
    const uint n_u2 = k_cnt_max * 16u; // 128 bfloats = 16 ulong2 per key
    for (uint i = tid; i < 64u * 16u; i += 256u) {
        kdst[i] = (i < n_u2) ? ksrc[i] : ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apple M5 NAX execution_simdgroup 16x32x16 lane layout (identical to FlashMLA):
    //   A = K[16 keys, 128], B = Q[32 heads, 128]^T -> C = S[16 keys, 32 heads]
    //   Each lane holds 2 keys (fm, fm+8) x 8 heads (fn..fn+3 and 16+fn..16+fn+3).
    //   Summing across all 32 heads per key requires ONLY 2 simd_shuffle_xor(1, 8)!
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    auto ka = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    // Each of the 8 SGs processes 2 query rows (r = sg, sg + 8) with ZERO extra barriers!
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint r = sg + pass * 8u;
        if (r >= n_rows) continue;
        const uint b_loc = b_loc0 + r;
        const uint b = p.row_off + b_loc;
        const uint pos = pos_ids[b];
        if (pos < 2048u || k0 > pos) continue;
        const uint k_cnt = min(64u, pos + 1u - k0);

        // Preload head weights w0[fn..fn+3] and w1[16+fn..16+fn+3] into registers
        device const bfloat* wb = x_proj + (uint64_t)b * p.x_stride + 2752u;
        const float4 w0 = float4(*(device const bfloat4*)(wb + fn)) * p.wscale;
        const float4 w1 = float4(*(device const bfloat4*)(wb + 16u + fn)) * p.wscale;

        // Precompute Q head row pointers for this query row (4 rows per lane: tn=0..1, i=0..1)
        device const bfloat* qbase = iq + (uint64_t)b * 32u * 128u + fn;
        device const bfloat* qr00 = qbase + (uint)(fm) * 128u;
        device const bfloat* qr01 = qbase + (uint)(fm + 8) * 128u;
        device const bfloat* qr10 = qbase + (uint)(16 + fm) * 128u;
        device const bfloat* qr11 = qbase + (uint)(16 + fm + 8) * 128u;

        // Process up to 2 pairs of 32 keys (64 keys total) -> 2x fewer Q device reads!
        const uint n_kb2 = (k_cnt + 31u) >> 5;
        for (uint kb2 = 0u; kb2 < n_kb2; ++kb2) {
            const uint k_off0 = kb2 * 32u;
            const bool has_hi = (k_off0 + 16u < k_cnt);
            auto sc0 = qk_op.get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ka)>, metal::remove_addrspace_t<decltype(qb)>, float>();
            auto sc1 = qk_op.get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ka)>, metal::remove_addrspace_t<decltype(qb)>, float>();
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) { sc0[e] = 0.0f; sc1[e] = 0.0f; }

            const threadgroup bfloat* kp00 = smK + (k_off0 + (uint)fm) * 128u + fn;
            const threadgroup bfloat* kp01 = smK + (k_off0 + (uint)(fm + 8)) * 128u + fn;
            const threadgroup bfloat* kp10 = smK + (k_off0 + 16u + (uint)fm) * 128u + fn;
            const threadgroup bfloat* kp11 = smK + (k_off0 + 16u + (uint)(fm + 8)) * 128u + fn;

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 128u; kk += 16u) {
                const bfloat4 qv00 = *(device const bfloat4*)(qr00 + kk);
                const bfloat4 qv01 = *(device const bfloat4*)(qr01 + kk);
                const bfloat4 qv10 = *(device const bfloat4*)(qr10 + kk);
                const bfloat4 qv11 = *(device const bfloat4*)(qr11 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    qb[0 + j]  = qv00[j];
                    qb[4 + j]  = qv01[j];
                    qb[8 + j]  = qv10[j];
                    qb[12 + j] = qv11[j];
                }

                const bfloat4 kv00 = *(const threadgroup bfloat4*)(kp00 + kk);
                const bfloat4 kv01 = *(const threadgroup bfloat4*)(kp01 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { ka[j] = kv00[j]; ka[4 + j] = kv01[j]; }
                qk_op.run(ka, qb, sc0);

                if (has_hi) {
                    const bfloat4 kv10 = *(const threadgroup bfloat4*)(kp10 + kk);
                    const bfloat4 kv11 = *(const threadgroup bfloat4*)(kp11 + kk);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) { ka[j] = kv10[j]; ka[4 + j] = kv11[j]; }
                    qk_op.run(ka, qb, sc1);
                }
            }

            // In-register ReLU * w + 2-shuffle head reduction -> direct coalesced write!
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc = fma(max(float(sc0[0 * 8 + i * 4 + j]), 0.0f), w0[j], acc);
                    acc = fma(max(float(sc0[1 * 8 + i * 4 + j]), 0.0f), w1[j], acc);
                }
                acc += simd_shuffle_xor(acc, ushort(1));
                acc += simd_shuffle_xor(acc, ushort(8));
                const uint kl = k_off0 + (uint)(fm + i * 8);
                if (row_writer && kl < k_cnt) {
                    scores[(uint64_t)b_loc * p.score_stride + k0 + kl] = acc;
                }
            }
            if (has_hi) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        acc = fma(max(float(sc1[0 * 8 + i * 4 + j]), 0.0f), w0[j], acc);
                        acc = fma(max(float(sc1[1 * 8 + i * 4 + j]), 0.0f), w1[j], acc);
                    }
                    acc += simd_shuffle_xor(acc, ushort(1));
                    acc += simd_shuffle_xor(acc, ushort(8));
                    const uint kl = k_off0 + 16u + (uint)(fm + i * 8);
                    if (row_writer && kl < k_cnt) {
                        scores[(uint64_t)b_loc * p.score_stride + k0 + kl] = acc;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Move 37 R6: Count-Split Double-Buffered BM=16 Q4 NAX MoE (B=2..64)
// ============================================================================

struct MoeSplitDedupParams {
    uint32_t R;          // B <= 64
    uint32_t topk;       // 8
    uint32_t up_tiles_lo;// N/8 = 256 (for GEMV)
    uint32_t dn_tiles_lo;// H/16 = 384 (for GEMV)
    uint32_t up_tiles_hi;// N/32 = 64 (for NAX16)
    uint32_t dn_tiles_hi;// H/64 = 96 (for NAX16)
    uint32_t split_th;   // count <= split_th -> GEMV, count > split_th -> NAX16 (999 = pure GEMV)
};

// 1-TG (256 threads) Deduplicator & Count-Splitter for B <= 64 (stride = 64 per expert!)
kernel void moe_dedup_split_r6(
    device const uint32_t* moe_idx   [[buffer(0)]],  // [R, 8]
    device const bfloat* moe_wts     [[buffer(1)]],  // [R, 8]
    device uint32_t* u_exp           [[buffer(2)]],  // [256] low-count experts
    device uint32_t* u_cnt           [[buffer(3)]],  // [256]
    device uint32_t* u_rows          [[buffer(4)]],  // [256, 64] (indexed by exp_id for BOTH lo & hi!)
    device uint32_t* u_slots         [[buffer(5)]],  // [256, 64]
    device bfloat* u_scores          [[buffer(6)]],  // [256, 64]
    device uint32_t* u_num           [[buffer(7)]],  // [4]: [0]=U_lo, [1]=T_hi
    device uint32_t* ind_lo_up       [[buffer(8)]],  // [3] indirect grid
    device uint32_t* ind_lo_dn       [[buffer(9)]],  // [3] indirect grid
    device uint32_t* hi_exp          [[buffer(10)]], // [320] BM=16 tiles for c > split_th
    device uint32_t* hi_m0           [[buffer(11)]], // [320] start offset in u_rows[exp*64 + m0]
    device uint32_t* hi_mc           [[buffer(12)]], // [320] count in tile (1..16)
    device uint32_t* ind_hi_up       [[buffer(13)]], // [3] indirect grid
    device uint32_t* ind_hi_dn       [[buffer(14)]], // [3] indirect grid
    constant MoeSplitDedupParams& p  [[buffer(15)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t cnt_tg[256];
    threadgroup uint32_t lo_flag[256];
    threadgroup uint32_t hi_tiles[256];

    // Each thread e in 0..255 scans R*topk pairs (max 64*8 = 512) and writes directly into slot e*64!
    uint e = tid;
    uint c = 0u;
    uint tot = p.R * p.topk;
    uint base = e * 256u;
    for (uint s = 0u; s < tot; ++s) {
        if (moe_idx[s] == e && c < 256u) {
            u_rows[base + c]   = s / p.topk;
            u_slots[base + c]  = s;
            u_scores[base + c] = moe_wts[s];
            c++;
        }
    }
    cnt_tg[e] = c;
    lo_flag[e]  = (c > 0u && c <= p.split_th) ? 1u : 0u;
    hi_tiles[e] = (c > p.split_th) ? ((c + 15u) >> 4) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel exclusive prefix sum over 256 experts (only 8 iterations!)
    for (uint off = 1u; off < 256u; off <<= 1) {
        uint vl = (e >= off) ? lo_flag[e - off] : 0u;
        uint vh = (e >= off) ? hi_tiles[e - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lo_flag[e]  += vl;
        hi_tiles[e] += vh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c > 0u && c <= p.split_th) {
        uint u = lo_flag[e] - 1u;
        u_exp[u] = e;
        u_cnt[u] = c;
    } else if (c > p.split_th) {
        uint nt = (c + 15u) >> 4;
        uint t0 = hi_tiles[e] - nt;
        for (uint t = 0u; t < nt; ++t) {
            uint m0 = t * 16u;
            hi_exp[t0 + t] = e;
            hi_m0[t0 + t]  = m0;
            hi_mc[t0 + t]  = min(16u, c - m0);
        }
    }

    if (e == 255u) {
        uint U_lo = lo_flag[255];
        uint T_hi = hi_tiles[255];
        u_num[0] = U_lo;
        u_num[1] = T_hi;
        ind_lo_up[0] = U_lo * p.up_tiles_lo; ind_lo_up[1] = 1u; ind_lo_up[2] = 1u;
        ind_lo_dn[0] = U_lo * p.dn_tiles_lo; ind_lo_dn[1] = 1u; ind_lo_dn[2] = 1u;
        ind_hi_up[0] = T_hi * p.up_tiles_hi; ind_hi_up[1] = 1u; ind_hi_up[2] = 1u;
        ind_hi_dn[0] = T_hi * p.dn_tiles_hi; ind_hi_dn[1] = 1u; ind_hi_dn[2] = 1u;
    }
}

// Helper for stride-64 deduplicated MoE Up+SwiGLU (2 rows/SG for c=1..3, 1 row for c=4..8 chunks)
template <uint NC>
inline void r6_moe_up_2r_nc(
    device const bfloat* x,
    device const uint32_t* wg0, device const uint32_t* wg1,
    device const bfloat* sg0, device const bfloat* sg1,
    device const bfloat* bg0, device const bfloat* bg1,
    device const uint32_t* wu0, device const uint32_t* wu1,
    device const bfloat* su0, device const bfloat* su1,
    device const bfloat* bu0, device const bfloat* bu1,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint e_base, uint rb, constant MoeDecParams& p, uint lane
) {
    uint r_tok[NC], slot[NC];
    float ag0[NC], ag1[NC], au0[NC], au1[NC];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        r_tok[j] = u_rows[e_base + j];
        slot[j]  = u_slots[e_base + j];
        ag0[j] = 0.0f; ag1[j] = 0.0f; au0[j] = 0.0f; au1[j] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        uint2 qg0 = *(device const uint2*)(wg0 + ko), qg1 = *(device const uint2*)(wg1 + ko);
        uint2 qu0 = *(device const uint2*)(wu0 + ko), qu1 = *(device const uint2*)(wu1 + ko);
        float fsg0 = (float)sg0[g], fbg0 = (float)bg0[g], fsg1 = (float)sg1[g], fbg1 = (float)bg1[g];
        float fsu0 = (float)su0[g], fbu0 = (float)bu0[g], fsu1 = (float)su1[g], fbu1 = (float)bu1[g];
        half4 g0e0 = half4(as_type<uchar4>(qg0.x & 0x0F0F0F0Fu)), g0o0 = half4(as_type<uchar4>((qg0.x >> 4) & 0x0F0F0F0Fu));
        half4 g0e1 = half4(as_type<uchar4>(qg0.y & 0x0F0F0F0Fu)), g0o1 = half4(as_type<uchar4>((qg0.y >> 4) & 0x0F0F0F0Fu));
        half4 g1e0 = half4(as_type<uchar4>(qg1.x & 0x0F0F0F0Fu)), g1o0 = half4(as_type<uchar4>((qg1.x >> 4) & 0x0F0F0F0Fu));
        half4 g1e1 = half4(as_type<uchar4>(qg1.y & 0x0F0F0F0Fu)), g1o1 = half4(as_type<uchar4>((qg1.y >> 4) & 0x0F0F0F0Fu));
        half4 u0e0 = half4(as_type<uchar4>(qu0.x & 0x0F0F0F0Fu)), u0o0 = half4(as_type<uchar4>((qu0.x >> 4) & 0x0F0F0F0Fu));
        half4 u0e1 = half4(as_type<uchar4>(qu0.y & 0x0F0F0F0Fu)), u0o1 = half4(as_type<uchar4>((qu0.y >> 4) & 0x0F0F0F0Fu));
        half4 u1e0 = half4(as_type<uchar4>(qu1.x & 0x0F0F0F0Fu)), u1o0 = half4(as_type<uchar4>((qu1.x >> 4) & 0x0F0F0F0Fu));
        half4 u1e1 = half4(as_type<uchar4>(qu1.y & 0x0F0F0F0Fu)), u1o1 = half4(as_type<uchar4>((qu1.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NC; ++j) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)r_tok[j] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            ag0[j] = fma(((float)dot(g0e0, xe0) + (float)dot(g0o0, xo0)) + ((float)dot(g0e1, xe1) + (float)dot(g0o1, xo1)), fsg0, fma(sx, fbg0, ag0[j]));
            ag1[j] = fma(((float)dot(g1e0, xe0) + (float)dot(g1o0, xo0)) + ((float)dot(g1e1, xe1) + (float)dot(g1o1, xo1)), fsg1, fma(sx, fbg1, ag1[j]));
            au0[j] = fma(((float)dot(u0e0, xe0) + (float)dot(u0o0, xo0)) + ((float)dot(u0e1, xe1) + (float)dot(u0o1, xo1)), fsu0, fma(sx, fbu0, au0[j]));
            au1[j] = fma(((float)dot(u1e0, xe0) + (float)dot(u1o0, xo0)) + ((float)dot(u1e1, xe1) + (float)dot(u1o1, xo1)), fsu1, fma(sx, fbu1, au1[j]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        float gv0 = (float)(bfloat)simd_sum(ag0[j]), uv0 = (float)(bfloat)simd_sum(au0[j]);
        float gv1 = (float)(bfloat)simd_sum(ag1[j]), uv1 = (float)(bfloat)simd_sum(au1[j]);
        if (lane == 0u) {
            act_out[(uint64_t)slot[j] * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
            act_out[(uint64_t)slot[j] * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
        }
    }
}

template <uint NC>
inline void r6_moe_up_1r_nc(
    device const bfloat* x,
    device const uint32_t* wg, device const bfloat* sg_p, device const bfloat* bg_p,
    device const uint32_t* wu, device const bfloat* su_p, device const bfloat* bu_p,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint e_base, uint c0, uint row, constant MoeDecParams& p, uint lane
) {
    uint r_tok[NC], slot[NC];
    float ag[NC], au[NC];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        r_tok[j] = u_rows[e_base + c0 + j];
        slot[j]  = u_slots[e_base + c0 + j];
        ag[j] = 0.0f; au[j] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        uint2 qg = *(device const uint2*)(wg + ko);
        uint2 qu = *(device const uint2*)(wu + ko);
        float fsg = (float)sg_p[g], fbg = (float)bg_p[g];
        float fsu = (float)su_p[g], fbu = (float)bu_p[g];
        half4 ge0 = half4(as_type<uchar4>(qg.x & 0x0F0F0F0Fu)), go0 = half4(as_type<uchar4>((qg.x >> 4) & 0x0F0F0F0Fu));
        half4 ge1 = half4(as_type<uchar4>(qg.y & 0x0F0F0F0Fu)), go1 = half4(as_type<uchar4>((qg.y >> 4) & 0x0F0F0F0Fu));
        half4 ue0 = half4(as_type<uchar4>(qu.x & 0x0F0F0F0Fu)), uo0 = half4(as_type<uchar4>((qu.x >> 4) & 0x0F0F0F0Fu));
        half4 ue1 = half4(as_type<uchar4>(qu.y & 0x0F0F0F0Fu)), uo1 = half4(as_type<uchar4>((qu.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NC; ++j) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)r_tok[j] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            ag[j] = fma(((float)dot(ge0, xe0) + (float)dot(go0, xo0)) + ((float)dot(ge1, xe1) + (float)dot(go1, xo1)), fsg, fma(sx, fbg, ag[j]));
            au[j] = fma(((float)dot(ue0, xe0) + (float)dot(uo0, xo0)) + ((float)dot(ue1, xe1) + (float)dot(uo1, xo1)), fsu, fma(sx, fbu, au[j]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        float gv = (float)(bfloat)simd_sum(ag[j]);
        float uv = (float)(bfloat)simd_sum(au[j]);
        if (lane == 0u) act_out[(uint64_t)slot[j] * p.N + row] = (bfloat)(silu_f32(gv) * uv);
    }
}

kernel void moe_up_dedup_r6(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* u_exp    [[buffer(7)]],
    device const uint32_t* u_cnt    [[buffer(8)]],
    device const uint32_t* u_rows   [[buffer(9)]],
    device const uint32_t* u_slots  [[buffer(10)]],
    device const uint32_t* u_num    [[buffer(11)]],
    device bfloat* act_out          [[buffer(12)]],
    constant MoeDecParams& p        [[buffer(13)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.N >> 3;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint e_base = exp_id * 256u;
    uint kw = p.H >> 3, kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb;
    uint64_t r1 = r0 + 1ull;
    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;
    if (cnt == 1u) { r6_moe_up_2r_nc<1u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, e_base, rb, p, lane); return; }
    if (cnt == 2u) { r6_moe_up_2r_nc<2u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, e_base, rb, p, lane); return; }
    if (cnt == 3u) { r6_moe_up_2r_nc<3u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, e_base, rb, p, lane); return; }
    for (uint rr = 0u; rr < 2u; ++rr) {
        uint row = rb + rr;
        uint64_t rg = (uint64_t)exp_id * p.N + row;
        for (uint c0 = 0u; c0 < cnt; c0 += 8u) {
            uint cn = min(8u, cnt - c0);
            switch (cn) {
                case 1u: r6_moe_up_1r_nc<1u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 2u: r6_moe_up_1r_nc<2u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 3u: r6_moe_up_1r_nc<3u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 4u: r6_moe_up_1r_nc<4u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 5u: r6_moe_up_1r_nc<5u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 6u: r6_moe_up_1r_nc<6u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 7u: r6_moe_up_1r_nc<7u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                default: r6_moe_up_1r_nc<8u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
            }
        }
    }
}

template <uint NC>
inline void r6_moe_dn_4r_nc(
    device const bfloat* act_in,
    device const uint32_t* Wd, device const bfloat* Sd, device const bfloat* Bd,
    device const uint32_t* u_slots, device const bfloat* u_scores,
    device float* yslot, uint e_base, uint c0, uint exp_id, uint rb, constant MoeDecParams& p, uint lane
) {
    uint kw = p.N >> 3, kg = p.N >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.H + rb;
    device const uint32_t* wd0 = Wd + r0 * kw, *wd1 = wd0 + kw, *wd2 = wd1 + kw, *wd3 = wd2 + kw;
    device const bfloat*   sd0 = Sd + r0 * kg, *sd1 = sd0 + kg, *sd2 = sd1 + kg, *sd3 = sd2 + kg;
    device const bfloat*   bd0 = Bd + r0 * kg, *bd1 = bd0 + kg, *bd2 = bd1 + kg, *bd3 = bd2 + kg;
    uint slot[NC];
    float sc_w[NC], a0[NC], a1[NC], a2[NC], a3[NC];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        slot[j] = u_slots[e_base + c0 + j];
        sc_w[j] = (float)u_scores[e_base + c0 + j];
        a0[j] = 0.0f; a1[j] = 0.0f; a2[j] = 0.0f; a3[j] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.N; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        uint2 q0 = *(device const uint2*)(wd0 + ko), q1 = *(device const uint2*)(wd1 + ko);
        uint2 q2 = *(device const uint2*)(wd2 + ko), q3 = *(device const uint2*)(wd3 + ko);
        float fs0 = (float)sd0[g], fb0 = (float)bd0[g], fs1 = (float)sd1[g], fb1 = (float)bd1[g];
        float fs2 = (float)sd2[g], fb2 = (float)bd2[g], fs3 = (float)sd3[g], fb3 = (float)bd3[g];
        half4 w0e0 = half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), w0o0 = half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu));
        half4 w0e1 = half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), w0o1 = half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu));
        half4 w1e0 = half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), w1o0 = half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu));
        half4 w1e1 = half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), w1o1 = half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu));
        half4 w2e0 = half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), w2o0 = half4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu));
        half4 w2e1 = half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), w2o1 = half4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu));
        half4 w3e0 = half4(as_type<uchar4>(q3.x & 0x0F0F0F0Fu)), w3o0 = half4(as_type<uchar4>((q3.x >> 4) & 0x0F0F0F0Fu));
        half4 w3e1 = half4(as_type<uchar4>(q3.y & 0x0F0F0F0Fu)), w3o1 = half4(as_type<uchar4>((q3.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NC; ++j) {
            device const ulong2* xp = (device const ulong2*)(act_in + (uint64_t)slot[j] * p.N + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            a0[j] = fma(((float)dot(w0e0, xe0) + (float)dot(w0o0, xo0)) + ((float)dot(w0e1, xe1) + (float)dot(w0o1, xo1)), fs0, fma(sx, fb0, a0[j]));
            a1[j] = fma(((float)dot(w1e0, xe0) + (float)dot(w1o0, xo0)) + ((float)dot(w1e1, xe1) + (float)dot(w1o1, xo1)), fs1, fma(sx, fb1, a1[j]));
            a2[j] = fma(((float)dot(w2e0, xe0) + (float)dot(w2o0, xo0)) + ((float)dot(w2e1, xe1) + (float)dot(w2o1, xo1)), fs2, fma(sx, fb2, a2[j]));
            a3[j] = fma(((float)dot(w3e0, xe0) + (float)dot(w3o0, xo0)) + ((float)dot(w3e1, xe1) + (float)dot(w3o1, xo1)), fs3, fma(sx, fb3, a3[j]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        float y0 = (float)(bfloat)simd_sum(a0[j]) * sc_w[j];
        float y1 = (float)(bfloat)simd_sum(a1[j]) * sc_w[j];
        float y2 = (float)(bfloat)simd_sum(a2[j]) * sc_w[j];
        float y3 = (float)(bfloat)simd_sum(a3[j]) * sc_w[j];
        if (lane == 0u) {
            uint row_b = slot[j] / p.topk;
            uint s_k   = slot[j] - row_b * p.topk;
            uint64_t b0 = ((uint64_t)row_b * p.H + rb) * p.topk + s_k;
            yslot[b0 + 0u * p.topk] = y0;
            yslot[b0 + 1u * p.topk] = y1;
            yslot[b0 + 2u * p.topk] = y2;
            yslot[b0 + 3u * p.topk] = y3;
        }
    }
}

kernel void moe_dn_dedup_r6(
    device const bfloat* act_in     [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* u_exp    [[buffer(4)]],
    device const uint32_t* u_cnt    [[buffer(5)]],
    device const uint32_t* u_slots  [[buffer(6)]],
    device const bfloat* u_scores   [[buffer(7)]],
    device const uint32_t* u_num    [[buffer(8)]],
    device float* yslot             [[buffer(9)]],
    constant MoeDecParams& p        [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.H >> 4;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 16u + sg * 4u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint e_base = exp_id * 256u;
    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        uint cn = min(4u, cnt - c0);
        switch (cn) {
            case 1u: r6_moe_dn_4r_nc<1u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
            case 2u: r6_moe_dn_4r_nc<2u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
            case 3u: r6_moe_dn_4r_nc<3u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
            default: r6_moe_dn_4r_nc<4u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
        }
    }
}

// ============================================================================
// 3. Double-Buffered BM=16 BN=32(G+U) BK=64 Q4 NAX MoE Up+SwiGLU (TG=64 = 2 SGs)
//    - 17.0 KiB Ws[2][64*68] double-buffered -> ONLY 1 barrier per K=64 group!
//    - 1 thread per weight row (loads 1 full Q4 group g=64 with zero scale duplication)
//    - Runs concurrently with moe_up_dedup_r6 in the same GPU wave!
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_up_nax16_db_r6(
    device const bfloat* x_norm     [[buffer(0)]], // [B, 6144]
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* u_rows   [[buffer(7)]], // [256, 64]
    device const uint32_t* u_slots  [[buffer(8)]], // [256, 64]
    device const uint32_t* hi_exp   [[buffer(9)]],
    device const uint32_t* hi_m0    [[buffer(10)]],
    device const uint32_t* hi_mc    [[buffer(11)]],
    device bfloat* act_out          [[buffer(12)]], // [B*8, 2048]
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
    const uint e  = hi_exp[m_tile];
    const uint m0 = hi_m0[m_tile];
    const int  mc = (int)hi_mc[m_tile];
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[2][64 * 68]; // 17.0 KiB double-buffered, zero bank conflicts!

    const uint tid = sg * 32u + lane;
    const int tn = int(sg) * 32;
    const short2 home = r4_frag_home(lane);

    const uint e_base = e * 256u + m0;
    const int r0 = min(int(home.y), mc - 1);
    const int r1 = min(int(home.y) + 8, mc - 1);
    const uint64_t a_off0 = (uint64_t)u_rows[e_base + (uint)r0] * 6144ull + (uint64_t)home.x;
    const uint64_t a_off1 = (uint64_t)u_rows[e_base + (uint)r1] * 6144ull + (uint64_t)home.x;

    // 64 threads -> 1 thread per row in [0..63]: rows 0..15=G0, 16..31=U0, 32..47=G1, 48..63=U1
    const uint rw = tid;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * 2048ull + n0 + n_loc;
    device const uint32_t* wbase = (is_up ? Wu : Wg) + wrow * 768ull;
    device const bfloat*   sbase = (is_up ? Su : Sg) + wrow * 96ull;
    device const bfloat*   bbase = (is_up ? Bu : Bg) + wrow * 96ull;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    // Prologue: load group 0 into buf 0
    {
        const uint4 w0 = *(device const uint4*)(wbase);
        const uint4 w1 = *(device const uint4*)(wbase + 4u);
        const float sc = (float)sbase[0], bi = (float)bbase[0];
        r4_dequant_u4_32_bf4(w0, sc, bi, (threadgroup bfloat4*)(Ws[0] + rw * 68u));
        r4_dequant_u4_32_bf4(w1, sc, bi, (threadgroup bfloat4*)(Ws[0] + rw * 68u + 32u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < 96u; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        uint4 nw0 = uint4(0u), nw1 = uint4(0u);
        float nsc = 0.0f, nbi = 0.0f;
        if (g + 1u < 96u) {
            nw0 = *(device const uint4*)(wbase + (g + 1u) * 8u);
            nw1 = *(device const uint4*)(wbase + (g + 1u) * 8u + 4u);
            nsc = (float)sbase[g + 1u];
            nbi = (float)bbase[g + 1u];
        }
        device const bfloat* xg = x_norm + (uint64_t)g * 64ull;
        #pragma clang loop unroll(full)
        for (int koff = 0; koff < 64; koff += 16) {
            r4_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r4_load_a_dev(pa, xg + koff + a_off0, xg + koff + a_off1);
            mma_op.run(pa, pb, c_acc);
        }
        if (g + 1u < 96u) {
            r4_dequant_u4_32_bf4(nw0, nsc, nbi, (threadgroup bfloat4*)(Ws[nxt] + rw * 68u));
            r4_dequant_u4_32_bf4(nw1, nsc, nbi, (threadgroup bfloat4*)(Ws[nxt] + rw * 68u + 32u));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col_base = n0 + sg * 16u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r = int(home.y) + i * 8;
        if (r < mc) {
            bfloat4 o4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                float gv = (float)(bfloat)c_acc[i * 4 + j];
                float uv = (float)(bfloat)c_acc[8 + i * 4 + j];
                o4[j] = (bfloat)(silu_f32(gv) * uv);
            }
            const uint sl = u_slots[e_base + (uint)r];
            *(device bfloat4*)(act_out + (uint64_t)sl * 2048ull + col_base) = o4;
        }
    }
}

// ============================================================================
// 4. Double-Buffered BM=16 BN=64 BK=64 Q4 NAX MoE Down (TG=64 = 2 SGs)
//    - 17.0 KiB Ws[2][64*68] double-buffered -> ONLY 1 barrier per K=64 group!
//    - Applies routing weight u_scores in registers -> writes yslot[row, col, s_k]!
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_dn_nax16_db_r6(
    device const bfloat* act_in     [[buffer(0)]], // [B*8, 2048]
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* u_slots  [[buffer(4)]], // [256, 64]
    device const bfloat* u_scores   [[buffer(5)]], // [256, 64]
    device const uint32_t* hi_exp   [[buffer(6)]],
    device const uint32_t* hi_m0    [[buffer(7)]],
    device const uint32_t* hi_mc    [[buffer(8)]],
    device float* yslot             [[buffer(9)]], // [B, 6144, 8]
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
    const uint e  = hi_exp[m_tile];
    const uint m0 = hi_m0[m_tile];
    const int  mc = (int)hi_mc[m_tile];
    const uint n0 = n_tile * 64u;

    threadgroup bfloat Ws[2][64 * 68]; // 17.0 KiB double-buffered!

    const uint tid = sg * 32u + lane;
    const int tn = int(sg) * 32;
    const short2 home = r4_frag_home(lane);

    const uint e_base = e * 256u + m0;
    const int r0 = min(int(home.y), mc - 1);
    const int r1 = min(int(home.y) + 8, mc - 1);
    const uint sl0 = u_slots[e_base + (uint)r0];
    const uint sl1 = u_slots[e_base + (uint)r1];
    const uint64_t a_off0 = (uint64_t)sl0 * 2048ull + (uint64_t)home.x;
    const uint64_t a_off1 = (uint64_t)sl1 * 2048ull + (uint64_t)home.x;

    const uint rw = tid;
    const uint64_t wrow = (uint64_t)e * 6144ull + n0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull;
    device const bfloat*   sbase = Sd + wrow * 32ull;
    device const bfloat*   bbase = Bd + wrow * 32ull;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    {
        const uint4 w0 = *(device const uint4*)(wbase);
        const uint4 w1 = *(device const uint4*)(wbase + 4u);
        const float sc = (float)sbase[0], bi = (float)bbase[0];
        r4_dequant_u4_32_bf4(w0, sc, bi, (threadgroup bfloat4*)(Ws[0] + rw * 68u));
        r4_dequant_u4_32_bf4(w1, sc, bi, (threadgroup bfloat4*)(Ws[0] + rw * 68u + 32u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < 32u; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        uint4 nw0 = uint4(0u), nw1 = uint4(0u);
        float nsc = 0.0f, nbi = 0.0f;
        if (g + 1u < 32u) {
            nw0 = *(device const uint4*)(wbase + (g + 1u) * 8u);
            nw1 = *(device const uint4*)(wbase + (g + 1u) * 8u + 4u);
            nsc = (float)sbase[g + 1u];
            nbi = (float)bbase[g + 1u];
        }
        device const bfloat* ag = act_in + (uint64_t)g * 64ull;
        #pragma clang loop unroll(full)
        for (int koff = 0; koff < 64; koff += 16) {
            r4_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r4_load_a_dev(pa, ag + koff + a_off0, ag + koff + a_off1);
            mma_op.run(pa, pb, c_acc);
        }
        if (g + 1u < 32u) {
            r4_dequant_u4_32_bf4(nw0, nsc, nbi, (threadgroup bfloat4*)(Ws[nxt] + rw * 68u));
            r4_dequant_u4_32_bf4(nw1, nsc, nbi, (threadgroup bfloat4*)(Ws[nxt] + rw * 68u + 32u));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col_base = n0 + sg * 32u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r = int(home.y) + i * 8;
        if (r < mc) {
            const uint sl = (i == 0) ? sl0 : sl1;
            const float w_sc = (float)u_scores[e_base + (uint)r];
            const uint row_b = sl >> 3;
            const uint s_k   = sl & 7u;
            uint64_t ybase0 = ((uint64_t)row_b * 6144ull + col_base) * 8ull + s_k;
            uint64_t ybase1 = ((uint64_t)row_b * 6144ull + col_base + 16u) * 8ull + s_k;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                yslot[ybase0 + (uint64_t)j * 8ull] = (float)(bfloat)c_acc[i * 4 + j] * w_sc;
                yslot[ybase1 + (uint64_t)j * 8ull] = (float)(bfloat)c_acc[8 + i * 4 + j] * w_sc;
            }
        }
    }
}
