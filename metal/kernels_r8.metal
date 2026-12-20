// ============================================================================
// kernels_r8.metal — Move 37 R8 High-Throughput Metal 4.1 + NAX Kernels
//   1. gemm_mlx4_nax_bm64_bn32_sk_r8: 8.5 KiB 3-TG/Core 4-SG BM=64 BN=32 BK=128
//      Split-K Q4 NAX (SK>=1, 0x4300 bitwise dequant, ZERO register spill!)
//      Upgrades o_proj, x_proj, q_b_proj, shared_mlp, and lm_head across M=17..192!
//   2. moe_dedup_split3_r8: 1-TG 3-Way Concurrent Wave Deduplicator (stride=192,
//      MAX_DEC_B=192): c<=lo GEMV + lo<c<=hi BM=16 NAX + c>hi BM=64 3-TG NAX!
//   3. moe_up_dedup_r8 / moe_dn_dedup_r8: Stride-192 zero-barrier light-expert GEMV
//   4. moe_up_nax16_8k_r8 / moe_dn_nax16_8k_r8: 8.5 KiB 3-TG/Core BM=16 Q4 NAX
//      + moe_up_nax16_db_r8 / moe_dn_nax16_db_r8: 17 KiB DB BM=16 Q4 NAX (A/B)
//   5. moe_up_nax64_3tg_r8 / moe_dn_nax64_3tg_r8: 8.5 KiB 3-TG/Core BM=64 Q4 NAX
//      for hot experts (c > 16) at c16/c32/c64 & K=127 PLD — reads weights ONCE!
// ============================================================================

// ============================================================================
// 1. 8.5 KiB 3-TG/Core 4-SG BM=64 BN=32 BK=128 Split-K Q4 NAX (M=17..192)
//    Grid = (ceil(N/32), SK, ceil(M/64)), TG = (128 = 4 SGs)
//    Each SG handles 16 M-rows x 32 N-cols (ONLY 1 c_acc = 16 floats -> 3 TGs/core!)
//    Supports SK == 1 (direct BF16/F32 + optional aux add) AND SK > 1 (F32 partial).
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_mlx4_nax_bm64_bn32_sk_r8(
    device const bfloat* A         [[buffer(0)]], // [M, K]
    device const uint32_t* W       [[buffer(1)]], // [N, K/8]
    device const bfloat* S         [[buffer(2)]], // [N, K/64]
    device const bfloat* B_bias    [[buffer(3)]], // [N, K/64]
    device const bfloat* aux       [[buffer(4)]], // [M, N] (if SK==1 && (flags&2))
    device void* Y_or_part         [[buffer(5)]], // [M, N] if SK==1 else [SK, M, N] F32
    constant MlxSkParams& p        [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    const uint sk_id = tgid.y;
    const uint m0 = tgid.z * 64u;
    if (n0 >= p.N || sk_id >= p.SK || m0 >= p.M) return;

    const uint k_pairs = p.K >> 7; // number of 128-elem (2x64) K tiles
    const uint p_beg = (k_pairs * sk_id) / p.SK;
    const uint p_end = (k_pairs * (sk_id + 1u)) / p.SK;
    if (p_beg >= p_end) return;

    const int mc = (int)min(64u, p.M - m0);
    const int tm = int(sg) * 16;
    const int live = clamp(mc - tm, 0, 16);

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core, zero bank conflicts!

    const uint tid = sg * 32u + lane;
    const short2 home = r4_frag_home(lane);
    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;

    // 128 threads -> 32 rows x 4 chunks of 32 elements (2 Q4 groups of 64 per K=128 tile!)
    const uint rw = tid >> 2;         // 0..31
    const uint ch = tid & 3u;         // 0..3
    const uint goff = ch >> 1;        // 0 or 1
    const uint gr = n0 + rw;
    const bool valid_w = (gr < p.N);
    const uint kw = p.K >> 3;
    const uint kg = p.K >> 6;
    const uint64_t gr_safe = (uint64_t)min(gr, p.N - 1u);
    device const uint32_t* wrow = W + gr_safe * kw + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   srow = S + gr_safe * kg + goff;
    device const bfloat*   brow = B_bias + gr_safe * kg + goff;
    threadgroup bfloat4*   wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    const uint g_beg = p_beg << 1;
    const uint g_end = p_end << 1;
    for (uint g = g_beg; g < g_end; g += 2u) {
        uint4 w4 = uint4(0u);
        float sc = 0.0f, bi = 0.0f;
        if (valid_w) {
            w4 = *(device const uint4*)(wrow + g * 8u);
            sc = (float)srow[g];
            bi = (float)brow[g];
        }
        if (g > g_beg) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r4_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                    mma_op.run(pa, pb, c_acc);
                }
            }
        }
    }

    if (live <= 0) return;

    const uint col0 = n0 + (uint)home.x;
    const uint col1 = col0 + 16u;
    if (p.SK > 1u) {
        device float* part = (device float*)Y_or_part + (uint64_t)sk_id * (uint64_t)p.M * p.N;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device float* rp = part + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                if (col0 + 3u < p.N) *(device float4*)(rp + col0) = float4(c_acc[i*4+0], c_acc[i*4+1], c_acc[i*4+2], c_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device float4*)(rp + col1) = float4(c_acc[8+i*4+0], c_acc[8+i*4+1], c_acc[8+i*4+2], c_acc[8+i*4+3]);
            }
        }
    } else {
        const bool is_bf = (p.flags & 1u) != 0u;
        const bool add_r = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                float4 v0 = float4(c_acc[i*4+0], c_acc[i*4+1], c_acc[i*4+2], c_acc[i*4+3]);
                float4 v1 = float4(c_acc[8+i*4+0], c_acc[8+i*4+1], c_acc[8+i*4+2], c_acc[8+i*4+3]);
                if (add_r) {
                    if (col0 + 3u < p.N) v0 += float4(*(device const bfloat4*)(aux + row_off + col0));
                    if (col1 + 3u < p.N) v1 += float4(*(device const bfloat4*)(aux + row_off + col1));
                }
                if (is_bf) {
                    device bfloat* rp = (device bfloat*)Y_or_part + row_off;
                    if (col0 + 3u < p.N) *(device bfloat4*)(rp + col0) = bfloat4(v0);
                    if (col1 + 3u < p.N) *(device bfloat4*)(rp + col1) = bfloat4(v1);
                } else {
                    device float* rp = (device float*)Y_or_part + row_off;
                    if (col0 + 3u < p.N) *(device float4*)(rp + col0) = v0;
                    if (col1 + 3u < p.N) *(device float4*)(rp + col1) = v1;
                }
            }
        }
    }
}

// ============================================================================
// 2. Move 37 R8: 3-Way Concurrent Wave MoE Deduplicator (stride = 192!)
//    Bucket 0 (1..split_lo):      GEMV (zero-barrier)
//    Bucket 1 (split_lo+1..hi):   BM=16 Q4 NAX
//    Bucket 2 (> split_hi):       BM=64 8.5 KiB 3-TG/Core Q4 NAX
// ============================================================================
struct MoeSplit3R8Params {
    uint32_t R;           // B <= 192
    uint32_t topk;        // 8
    uint32_t up_tiles_lo; // 256 (N/8)
    uint32_t dn_tiles_lo; // 384 (H/16)
    uint32_t up_tiles_hi; // 64  (N/32)
    uint32_t dn_tiles_hi; // 96  (H/64)
    uint32_t split_lo;    // default 2 (c <= split_lo -> GEMV)
    uint32_t split_hi;    // default 16 (split_lo < c <= split_hi -> BM=16, c > split_hi -> BM=64)
};

kernel void moe_dedup_split3_r8(
    device const uint32_t* moe_idx   [[buffer(0)]],  // [R, 8]
    device const bfloat* moe_wts     [[buffer(1)]],  // [R, 8]
    device uint32_t* u_exp           [[buffer(2)]],  // [256]
    device uint32_t* u_cnt           [[buffer(3)]],  // [256]
    device uint32_t* u_rows          [[buffer(4)]],  // [256, 256]
    device uint32_t* u_slots         [[buffer(5)]],  // [256, 256]
    device bfloat* u_scores          [[buffer(6)]],  // [256, 256]
    device uint32_t* u_num           [[buffer(7)]],  // [4]: [0]=U_lo, [1]=T_mid, [2]=T_mega
    device uint32_t* ind_lo_up       [[buffer(8)]],  // [3]
    device uint32_t* ind_lo_dn       [[buffer(9)]],  // [3]
    device uint32_t* hi_exp          [[buffer(10)]], // [1024]: [0..511]=BM16, [512..1023]=BM64
    device uint32_t* hi_m0           [[buffer(11)]], // [1024]
    device uint32_t* hi_mc           [[buffer(12)]], // [1024]
    device uint32_t* ind_hi_up       [[buffer(13)]], // [8]: [0..2]=BM16_up, [4..6]=BM64_up
    device uint32_t* ind_hi_dn       [[buffer(14)]], // [8]: [0..2]=BM16_dn, [4..6]=BM64_dn
    constant MoeSplit3R8Params& p    [[buffer(15)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t lo_flag[256];
    threadgroup uint32_t mid_tiles[256];
    threadgroup uint32_t mega_tiles[256];

    const uint e = tid;
    uint c = 0u;
    const uint tot = p.R * p.topk;
    const uint base = e * 256u;
    for (uint s = 0u; s < tot; ++s) {
        if (moe_idx[s] == e && c < 256u) {
            u_rows[base + c]   = s / p.topk;
            u_slots[base + c]  = s;
            u_scores[base + c] = moe_wts[s];
            c++;
        }
    }
    lo_flag[e]    = (c > 0u && c <= p.split_lo) ? 1u : 0u;
    mid_tiles[e]  = (c > p.split_lo && c <= p.split_hi) ? ((c + 15u) >> 4) : 0u;
    mega_tiles[e] = (c > p.split_hi) ? ((c + 63u) >> 6) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 1u; off < 256u; off <<= 1) {
        uint vl = (e >= off) ? lo_flag[e - off] : 0u;
        uint vm = (e >= off) ? mid_tiles[e - off] : 0u;
        uint vg = (e >= off) ? mega_tiles[e - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lo_flag[e]    += vl;
        mid_tiles[e]  += vm;
        mega_tiles[e] += vg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c > 0u && c <= p.split_lo) {
        uint u = lo_flag[e] - 1u;
        u_exp[u] = e;
        u_cnt[u] = c;
    } else if (c > p.split_lo && c <= p.split_hi) {
        uint nt = (c + 15u) >> 4;
        uint t0 = mid_tiles[e] - nt;
        for (uint t = 0u; t < nt; ++t) {
            uint m0 = t * 16u;
            hi_exp[t0 + t] = e;
            hi_m0[t0 + t]  = m0;
            hi_mc[t0 + t]  = min(16u, c - m0);
        }
    } else if (c > p.split_hi) {
        uint nt = (c + 63u) >> 6;
        uint t0 = 512u + (mega_tiles[e] - nt);
        for (uint t = 0u; t < nt; ++t) {
            uint m0 = t * 64u;
            hi_exp[t0 + t] = e;
            hi_m0[t0 + t]  = m0;
            hi_mc[t0 + t]  = min(64u, c - m0);
        }
    }

    if (e == 255u) {
        uint U_lo   = lo_flag[255];
        uint T_mid  = mid_tiles[255];
        uint T_mega = mega_tiles[255];
        u_num[0] = U_lo;
        u_num[1] = T_mid;
        u_num[2] = T_mega;
        ind_lo_up[0] = U_lo * p.up_tiles_lo;   ind_lo_up[1] = 1u; ind_lo_up[2] = 1u;
        ind_lo_dn[0] = U_lo * p.dn_tiles_lo;   ind_lo_dn[1] = 1u; ind_lo_dn[2] = 1u;
        ind_hi_up[0] = T_mid * p.up_tiles_hi;  ind_hi_up[1] = 1u; ind_hi_up[2] = 1u;
        ind_hi_up[4] = T_mega * p.up_tiles_hi; ind_hi_up[5] = 1u; ind_hi_up[6] = 1u;
        ind_hi_dn[0] = T_mid * p.dn_tiles_hi;  ind_hi_dn[1] = 1u; ind_hi_dn[2] = 1u;
        ind_hi_dn[4] = T_mega * p.dn_tiles_hi; ind_hi_dn[5] = 1u; ind_hi_dn[6] = 1u;
    }
}

// ============================================================================
// 3. Move 37 R8: Batched Multi-Stream Single-CB GPU Draft Chain Prep (c2..c64!)
//    Chains Sync+Draft0 -> Draft1 -> Draft2 for ALL n_active streams inside ONE
//    Bank-2 CB (eliminates 2 CPU-GPU round trips + host memcpys per step!).
//    Grid = (n_active, 1, 1), TG = (256)
// ============================================================================
struct MtpBatchChainR8Params {
    uint32_t n_active;
    uint32_t d;
    uint32_t copy_next;
    uint32_t H;
    uint32_t use_draft;
    uint32_t draft_lo;
    uint32_t draft_hi;
    uint32_t vocab_size;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_batch_chain_prep_r8(
    device const int32_t* am_out     [[buffer(0)]], // [n_active]
    device const float* am_prob      [[buffer(1)]], // [n_active]
    device const bfloat* h_src       [[buffer(2)]], // [n_active, H]
    device int32_t* draft_out        [[buffer(3)]], // [max_k, n_active]
    device float* draft_prob         [[buffer(4)]], // [max_k, n_active]
    device int32_t* tok_ids          [[buffer(5)]], // [n_active]
    device uint32_t* pos_ids         [[buffer(6)]], // [n_active]
    device uint32_t* slot_ids        [[buffer(7)]], // [n_active]
    device const uint32_t* base_pos  [[buffer(8)]], // [n_active]
    device const uint32_t* base_slot [[buffer(9)]], // [n_active]
    device bfloat* h_dst             [[buffer(10)]], // [n_active, H]
    constant MtpBatchChainR8Params& p [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint i = tgid;
    if (i >= p.n_active) return;
    if (tid == 0u) {
        int32_t raw = am_out[i];
        int32_t tok = raw;
        if (p.use_draft != 0u) {
            uint32_t u = (uint32_t)raw;
            tok = (u < p.draft_lo) ? raw : (int32_t)(p.vocab_size - p.draft_hi + (u - p.draft_lo));
        }
        const uint out_idx = p.d * p.n_active + i;
        draft_out[out_idx]  = tok;
        draft_prob[out_idx] = am_prob[i];
        if (p.copy_next != 0u) {
            tok_ids[i]  = tok;
            pos_ids[i]  = base_pos[i] + p.d;
            slot_ids[i] = base_slot[i];
        }
    }
    if (p.copy_next != 0u) {
        const uint n_u2 = p.H >> 3; // 8 bfloats per ulong2
        device const ulong2* src = (device const ulong2*)(h_src + (uint64_t)i * p.H);
        device ulong2*       dst = (device ulong2*)(h_dst + (uint64_t)i * p.H);
        for (uint k = tid; k < n_u2; k += 256u) {
            dst[k] = src[k];
        }
    }
}

// ============================================================================
// 5. 8.5 KiB 3-TG/Core 4-SG BM=64 BK=64 Q4 NAX MoE (Bucket 2: c > split_hi!)
//    Reads hot expert weights ONCE per 64 tokens (2-4x fewer DRAM reads at c32/c64/PLD!)
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_up_nax64_3tg_r8(
    device const bfloat* x_norm     [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* u_rows   [[buffer(7)]],
    device const uint32_t* u_slots  [[buffer(8)]],
    device const uint32_t* hi_exp   [[buffer(9)]],
    device const uint32_t* hi_m0    [[buffer(10)]],
    device const uint32_t* hi_mc    [[buffer(11)]],
    device bfloat* act_out          [[buffer(12)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint n_mtiles = num_tgs >> 6;
    if (n_mtiles == 0u) return;
    const uint m_tile = 512u + stripe_tile_id(tgid >> 6, n_mtiles);
    const uint n_tile = tgid & 63u;
    const uint e  = hi_exp[m_tile];
    const uint m0 = hi_m0[m_tile];
    const int  mc = (int)hi_mc[m_tile];
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB (8,704 B >= 8,192 B Ubuf!) -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * int(sg >> 1);
    const int is_u = int(sg & 1u);
    const int tn   = 32 * is_u;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint e_base = e * 256u + m0;
    const uint r0 = (uint)min(tm + home.y, mc - 1);
    const uint r1 = (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = x_norm + (uint64_t)u_rows[e_base + r0] * 6144ull + home.x;
    device const bfloat* xr1 = x_norm + (uint64_t)u_rows[e_base + r1] * 6144ull + home.x;
    device const bfloat* xr2 = x_norm + (uint64_t)u_rows[e_base + r2] * 6144ull + home.x;
    device const bfloat* xr3 = x_norm + (uint64_t)u_rows[e_base + r3] * 6144ull + home.x;

    const uint rw   = tid >> 1; // 0..63
    const uint ch   = tid & 1u; // 0..1 (32 elems each)
    const bool wu   = (rw >= 32u);
    const uint lrow = rw & 31u;
    const uint64_t wrow = (uint64_t)e * 2048ull + n0 + lrow;
    device const uint32_t* wbase = (wu ? Wu : Wg) + wrow * 768ull + ch * 4u;
    device const bfloat*   sbase = (wu ? Su : Sg) + wrow * 96ull;
    device const bfloat*   bbase = (wu ? Bu : Bg) + wrow * 96ull;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 68u + ch * 32u);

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

    for (uint g = 0u; g < 96u; ++g) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r4_load_b_tg(pb, Ws, 68, tn, koff, home);
                r4_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r4_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Ubuf = (threadgroup float*)Ws;
    const uint sm_base = (uint)(sg >> 1) * 1024u;
    if (is_u == 1 && live > 0) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                *(threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x)       = float4((float)(bfloat)c0_acc[i*4+0], (float)(bfloat)c0_acc[i*4+1], (float)(bfloat)c0_acc[i*4+2], (float)(bfloat)c0_acc[i*4+3]);
                *(threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x + 16u) = float4((float)(bfloat)c0_acc[8+i*4+0], (float)(bfloat)c0_acc[8+i*4+1], (float)(bfloat)c0_acc[8+i*4+2], (float)(bfloat)c0_acc[8+i*4+3]);
            }
            if (rr + 16 < live) {
                *(threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x)       = float4((float)(bfloat)c1_acc[i*4+0], (float)(bfloat)c1_acc[i*4+1], (float)(bfloat)c1_acc[i*4+2], (float)(bfloat)c1_acc[i*4+3]);
                *(threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x + 16u) = float4((float)(bfloat)c1_acc[8+i*4+0], (float)(bfloat)c1_acc[8+i*4+1], (float)(bfloat)c1_acc[8+i*4+2], (float)(bfloat)c1_acc[8+i*4+3]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_u == 0 && live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint sl = u_slots[e_base + (uint)(tm + rr)];
                device bfloat* mrow = act_out + (uint64_t)sl * 2048ull;
                const float4 g0 = float4((float)(bfloat)c0_acc[i*4+0], (float)(bfloat)c0_acc[i*4+1], (float)(bfloat)c0_acc[i*4+2], (float)(bfloat)c0_acc[i*4+3]);
                const float4 u0 = *(const threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x);
                *(device bfloat4*)(mrow + col0) = bfloat4((g0 / (1.0f + exp(-g0))) * u0);
                const float4 g1 = float4((float)(bfloat)c0_acc[8+i*4+0], (float)(bfloat)c0_acc[8+i*4+1], (float)(bfloat)c0_acc[8+i*4+2], (float)(bfloat)c0_acc[8+i*4+3]);
                const float4 u1 = *(const threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x + 16u);
                *(device bfloat4*)(mrow + col1) = bfloat4((g1 / (1.0f + exp(-g1))) * u1);
            }
            if (rr + 16 < live) {
                const uint sl = u_slots[e_base + (uint)(tm + 16 + rr)];
                device bfloat* mrow = act_out + (uint64_t)sl * 2048ull;
                const float4 g0 = float4((float)(bfloat)c1_acc[i*4+0], (float)(bfloat)c1_acc[i*4+1], (float)(bfloat)c1_acc[i*4+2], (float)(bfloat)c1_acc[i*4+3]);
                const float4 u0 = *(const threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x);
                *(device bfloat4*)(mrow + col0) = bfloat4((g0 / (1.0f + exp(-g0))) * u0);
                const float4 g1 = float4((float)(bfloat)c1_acc[8+i*4+0], (float)(bfloat)c1_acc[8+i*4+1], (float)(bfloat)c1_acc[8+i*4+2], (float)(bfloat)c1_acc[8+i*4+3]);
                const float4 u1 = *(const threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x + 16u);
                *(device bfloat4*)(mrow + col1) = bfloat4((g1 / (1.0f + exp(-g1))) * u1);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_dn_nax64_3tg_r8(
    device const bfloat* act_in     [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* u_slots  [[buffer(4)]],
    device const bfloat* u_scores   [[buffer(5)]],
    device const uint32_t* hi_exp   [[buffer(6)]],
    device const uint32_t* hi_m0    [[buffer(7)]],
    device const uint32_t* hi_mc    [[buffer(8)]],
    device float* yslot             [[buffer(9)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint n_mtiles = num_tgs / 96u;
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid / 96u;
    const uint n_tile = tgid - m_tile_raw * 96u;
    const uint m_tile = 512u + stripe_tile_id(m_tile_raw, n_mtiles);
    const uint e  = hi_exp[m_tile];
    const uint m0 = hi_m0[m_tile];
    const int  mc = (int)hi_mc[m_tile];
    const uint n0 = n_tile * 64u;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint e_base = e * 256u + m0;
    const uint r0 = (uint)min(tm + home.y, mc - 1);
    const uint r1 = (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = (uint)min(tm + 16 + home.y + 8, mc - 1);
    const uint sl0 = u_slots[e_base + r0];
    const uint sl1 = u_slots[e_base + r1];
    const uint sl2 = u_slots[e_base + r2];
    const uint sl3 = u_slots[e_base + r3];
    device const bfloat* xr0 = act_in + (uint64_t)sl0 * 2048ull + home.x;
    device const bfloat* xr1 = act_in + (uint64_t)sl1 * 2048ull + home.x;
    device const bfloat* xr2 = act_in + (uint64_t)sl2 * 2048ull + home.x;
    device const bfloat* xr3 = act_in + (uint64_t)sl3 * 2048ull + home.x;

    const uint rw = tid >> 1;
    const uint ch = tid & 1u;
    const uint64_t wrow = (uint64_t)e * 6144ull + n0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull + ch * 4u;
    device const bfloat*   sbase = Sd + wrow * 32ull;
    device const bfloat*   bbase = Bd + wrow * 32ull;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 68u + ch * 32u);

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

    for (uint g = 0u; g < 32u; ++g) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r4_load_b_tg(pb, Ws, 68, tn, koff, home);
                r4_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r4_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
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
                const uint sl = (i == 0) ? sl0 : sl1;
                const float w_sc = (float)u_scores[e_base + (uint)(tm + rr)];
                const uint row_b = sl >> 3;
                const uint s_k   = sl & 7u;
                uint64_t ybase0 = ((uint64_t)row_b * 6144ull + col0) * 8ull + s_k;
                uint64_t ybase1 = ((uint64_t)row_b * 6144ull + col1) * 8ull + s_k;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    yslot[ybase0 + (uint64_t)j * 8ull] = (float)(bfloat)c0_acc[i * 4 + j] * w_sc;
                    yslot[ybase1 + (uint64_t)j * 8ull] = (float)(bfloat)c0_acc[8 + i * 4 + j] * w_sc;
                }
            }
            if (rr + 16 < live) {
                const uint sl = (i == 0) ? sl2 : sl3;
                const float w_sc = (float)u_scores[e_base + (uint)(tm + 16 + rr)];
                const uint row_b = sl >> 3;
                const uint s_k   = sl & 7u;
                uint64_t ybase0 = ((uint64_t)row_b * 6144ull + col0) * 8ull + s_k;
                uint64_t ybase1 = ((uint64_t)row_b * 6144ull + col1) * 8ull + s_k;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    yslot[ybase0 + (uint64_t)j * 8ull] = (float)(bfloat)c1_acc[i * 4 + j] * w_sc;
                    yslot[ybase1 + (uint64_t)j * 8ull] = (float)(bfloat)c1_acc[8 + i * 4 + j] * w_sc;
                }
            }
        }
    }
}
