# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused random Hadamard transform + NVFP4 cast (rowwise and columnwise), for SM 10.7.

A CuTeDSL implementation of hadamard_transform_cast_fusion
(common/hadamard_transform/row_cast_col_hadamard_transform_cast_fusion.cu) for BF16 inputs that
quantize both usages with per-tensor amaxes and E4M3 block scales. Its outputs are bit-identical
to the CUTLASS kernel's: data, scales, and, with stochastic rounding, the same Philox keys,
counters and draw order. It issues fewer instructions per value:

* The block-scale reciprocal min(1 / (fp8(sf) * dec), FLT_MAX) depends only on the 8-bit scale code
  and the per-tensor dec, so each CTA builds a 256-entry table once and every block reads it.
* value * scale uses the packed mul.rn.ftz.f32x2.
* The Philox sequence base is computed once per tile by the TMA warp.
* Rowwise scales of a warp form one contiguous 128 B segment and are stored directly; columnwise
  scales are transposed in shared memory with an XOR swizzle.

Warp roles (608 threads): columnwise epilogue 0-7, rowwise epilogue 8-15, TMA 16, MMA 17, CLC tile
scheduler 18. A tile is 128 hidden x 128 tokens; the RHT is a 16x16 tcgen05 MMA into TMEM.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

_RHT_DIM = 16
# M and N must be multiples of the tile (see the C++ dispatcher for the other conditions).
TILE = 128

_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57


def _ptx_global_scales() -> str:
    return (
        "{\n"
        ".reg .pred p;\n"
        ".reg .f32 t, e;\n"
        "setp.gt.ftz.f32 p, {$r0}, 0f00000000;\n"
        "div.rn.f32 t, 0f45280000, {$r0};\n"
        "min.ftz.f32 t, t, 0f7F7FFFFF;\n"
        "selp.f32 e, t, 0f3F800000, p;\n"
        "div.rn.f32 {$w1}, 0f3F800000, e;\n"
        "mul.ftz.f32 {$w2}, e, 0f3E2AAAAB;\n"
        "mov.b32 {$w0}, e;\n"
        "}"
    )


_PTX_CVT_BF16X2 = "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};"
_PTX_ST_B32 = "st.global.L1::no_allocate.b32 [{$r0}], {$r1};"
_PTX_ST_V8 = (
    "st.global.L1::no_allocate.v8.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7},"
    " {$r8}};"
)


def _philox_keys(seed: Uint64, rounds: int):
    k0 = seed.to(Uint32)
    k1 = (seed >> Uint64(32)).to(Uint32)
    keys = []
    for r in range(rounds):
        a = Uint32((r * _PHILOX_W0) & 0xFFFFFFFF)
        b = Uint32((r * _PHILOX_W1) & 0xFFFFFFFF)
        keys.append((k0 + a, k1 + b))
    return keys


def _philox4(ctr: Uint64, seq: Uint64, keys):
    c0 = ctr.to(Uint32)
    c1 = (ctr >> Uint64(32)).to(Uint32)
    c2 = seq.to(Uint32)
    c3 = (seq >> Uint64(32)).to(Uint32)
    m0 = Uint32(_PHILOX_M0)
    m1 = Uint32(_PHILOX_M1)
    for r in range(len(keys)):
        k0, k1 = keys[r]
        lo0 = c0 * m0
        hi0 = cute.arch.mul_hi(c0, m0)
        lo1 = c2 * m1
        hi1 = cute.arch.mul_hi(c2, m1)
        c0, c1, c2, c3 = (hi1 ^ c1) ^ k0, lo1, (hi0 ^ c3) ^ k1, lo0
    return c0, c1, c2, c3


def _rng_state(rng_addr: Int64):
    """Philox seed and offset from TE's device RNG state, an int64[2] of (seed, offset)."""
    mRng = cute.make_tensor(
        cute.make_ptr(Int64, rng_addr, cute.AddressSpace.gmem, assumed_align=8),
        cute.make_layout((2,)),
    )
    return mRng[0].bitcast(Uint64), mRng[1].bitcast(Uint64)


_LUT = 256  # entries per scale table (8-bit e4m3 code)


def _ptx_sf_code() -> str:
    # The e4m3 scale code (0..255) of amax * mult, as nvfp4 compute_decoding_scaling_factor.
    return (
        "{\n"
        ".reg .f32 p;\n"
        ".reg .b16 h;\n"
        "mul.ftz.f32 p, {$r0}, {$r1};\n"
        "cvt.rn.satfinite.e4m3x2.f32 h, 0f00000000, p;\n"
        "cvt.u32.u16 {$w0}, h;\n"
        "}"
    )


def _ptx_lut_entry() -> str:
    # v1 _ptx_blockscale, second part, for scale code {$r0}: min(1 / (fp8(code) * dec), FLT_MAX).
    return (
        "{\n"
        ".reg .f32 u, q, r;\n"
        ".reg .b16 h, ulo, uhi;\n"
        ".reg .b32 uu;\n"
        "cvt.u16.u32 h, {$r0};\n"
        "cvt.rn.f16x2.e4m3x2 uu, h;\n"
        "mov.b32 {ulo, uhi}, uu;\n"
        "cvt.f32.f16 u, ulo;\n"
        "mul.ftz.f32 q, u, {$r1};\n"
        "div.rn.f32 r, 0f3F800000, q;\n"
        "min.ftz.f32 {$w0}, r, 0f7F7FFFFF;\n"
        "}"
    )


# Column path: values arrive as fp32 RHT accumulators, which the CUTLASS kernel rounds to bf16
# before taking the block amax and quantizing. Each value is rounded to bf16 and widened in one
# cvt (cvt.rn.bf16x2 with a zero low half), and the block amax is round_bf16(max |x|) over the
# fp32 values: round-to-nearest is monotonic, so this equals the max over the rounded values (NaNs
# ignored unless all are NaN), and a denormal amax is flushed to 0 by the mul.ftz that consumes it.
_PTX_WIDEN_BF16 = "{\n.reg .f32 z;\nmov.f32 z, 0f00000000;\ncvt.rn.bf16x2.f32 {$w0}, {$r0}, z;\n}"


def _ptx_amax16_f32() -> str:
    s = "{\n.reg .f32 a<16>, m<8>, z;\n"
    for k in range(16):
        s += f"abs.f32 a{k}, {{$r{k}}};\n"
    s += (
        "max.f32 m0, a0, a1, a2;\nmax.f32 m1, a3, a4, a5;\nmax.f32 m2, a6, a7, a8;\n"
        "max.f32 m3, a9, a10, a11;\nmax.f32 m4, a12, a13, a14;\n"
        "max.f32 m5, m0, m1, m2;\nmax.f32 m6, m3, m4, a15;\nmax.f32 m7, m5, m6;\n"
        "mov.f32 z, 0f00000000;\ncvt.rn.bf16x2.f32 {$w0}, m7, z;\n}"
    )
    return s


def _ptx_mul2_f32(nin: int) -> str:
    # fp32 values {$r0..$r15} times {$r16} into f0..f15 (packed FMUL2).
    s = ".reg .b32 f<16>;\n.reg .b64 pr<8>, sc;\n"
    s += f"mov.b64 sc, {{{{$r{nin}}}, {{$r{nin}}}}};\n"
    for j in range(8):
        s += f"mov.b64 pr{j}, {{{{$r{2 * j}}}, {{$r{2 * j + 1}}}}};\n"
        s += f"mul.rn.ftz.f32x2 pr{j}, pr{j}, sc;\n"
        s += f"mov.b64 {{f{2 * j}, f{2 * j + 1}}}, pr{j};\n"
    return s


def _ptx_quant16_f32(sr: bool) -> str:
    if sr:
        return (
            "{\n.reg .b16 h0, h1, h2, h3;\n"
            + _ptx_mul2_f32(16)
            + "cvt.rs.satfinite.e2m1x4.f32 h0, {f3, f2, f1, f0}, {$r17};\n"
            "cvt.rs.satfinite.e2m1x4.f32 h1, {f7, f6, f5, f4}, {$r18};\n"
            "cvt.rs.satfinite.e2m1x4.f32 h2, {f11, f10, f9, f8}, {$r19};\n"
            "cvt.rs.satfinite.e2m1x4.f32 h3, {f15, f14, f13, f12}, {$r20};\n"
            "mov.b32 {$w0}, {h0, h1};\nmov.b32 {$w1}, {h2, h3};\n}"
        )
    s = "{\n.reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n" + _ptx_mul2_f32(16)
    for j in range(8):
        s += f"cvt.rn.satfinite.e2m1x2.f32 b{j}, f{2 * j + 1}, f{2 * j};\n"
    s += "mov.b32 {$w0}, {b0, b1, b2, b3};\nmov.b32 {$w1}, {b4, b5, b6, b7};\n}"
    return s


def _ptx_unpack16() -> str:
    # Row path: bf16x2 words {$r0..$r7} -> exact fp32 {$w0..$w15} (w[2j] = low half, w[2j+1] = high
    # half); the amax is then taken over these fp32 values (_ptx_amax16_f32).
    s = ""
    for j in range(8):
        s += f"shl.b32 {{$w{2 * j}}}, {{$r{j}}}, 16;\n"
        s += f"and.b32 {{$w{2 * j + 1}}}, {{$r{j}}}, 0xffff0000;\n"
    return s


class RhtCastNvfp4Kernel:

    TILE_H = 128
    TILE_T = 128
    NUM_STAGES = 6
    NUM_ACC = 4
    NUM_CLC_STAGES = 2
    CLC_RESPONSE_BYTES = 16
    TMEM_COLS = 512
    COL_WARPS = tuple(range(0, 8))
    ROW_WARPS = tuple(range(8, 16))
    TMA_WARP = 16
    MMA_WARP = 17
    SCHED_WARP = 18
    NUM_THREADS = 32 * 19
    END = -1
    LUT_ROW_BAR = 7
    LUT_COL_BAR = 8

    def __init__(self, stochastic_rounding: bool, swizzled_sf: bool, philox_rounds: int):
        self.sr = bool(stochastic_rounding)
        self.philox_rounds = int(philox_rounds)
        self.swizzled_sf = bool(swizzled_sf)
        self.mma_tiler = (self.TILE_H, _RHT_DIM, self.TILE_T)
        self.tma_bytes = self.TILE_H * self.TILE_T * 2
        self.ptx_gscale = _ptx_global_scales()
        self.ptx_sfcode = _ptx_sf_code()
        self.ptx_lut = _ptx_lut_entry()
        self.ptx_amax_f32 = _ptx_amax16_f32()
        self.ptx_quant_f32 = _ptx_quant16_f32(self.sr)
        self.ptx_unpack = _ptx_unpack16()
        self.shared_storage = None

    @staticmethod
    def _row_view_layout(a_layout):
        outer = a_layout.outer
        shp, strd = outer.shape, outer.stride
        assert isinstance(shp, tuple) and len(shp) == 4, f"unexpected A smem layout shape {shp}"
        assert (
            isinstance(shp[0], tuple) and len(shp[0]) == 2
        ), f"unexpected A smem atom shape {shp[0]}"
        assert shp[1] == 1, f"unexpected MMA_M {shp[1]}"
        new_shape = (shp[0][0], (shp[0][1], shp[2]), shp[3])
        new_stride = (strd[0][0], (strd[0][1], strd[2]), strd[3])
        new_outer = cute.make_layout(new_shape, stride=new_stride)
        return cute.make_composed_layout(a_layout.inner, 0, new_outer)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mRht: cute.Tensor,
        d_base: Int64,
        sfd_base: Int64,
        qa_base: Int64,
        sfa_base: Int64,
        pAmaxA: cute.Pointer,
        pAmaxC: cute.Pointer,
        rng_addr: Int64,
        n_hidden: Int32,
        m_tokens: Int32,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.MN,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.ONE,
            (self.TILE_H, _RHT_DIM),
        )
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.NUM_STAGES
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, (self.TILE_H, _RHT_DIM, _RHT_DIM), cutlass.BFloat16, 1
        )
        a_mks_layout = self._row_view_layout(a_smem_layout_staged)
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        num_stages = self.NUM_STAGES
        num_acc = self.NUM_ACC
        num_clc = self.NUM_CLC_STAGES
        clc_words = self.CLC_RESPONSE_BYTES // 4

        tiles_m = n_hidden // self.TILE_H
        tiles_t = m_tokens // self.TILE_T
        tile_sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
            (tiles_m, tiles_t, 1), (1, 1, 1)
        )

        @cute.struct
        class SharedStorage:
            full_mbar: cute.struct.MemRange[cutlass.Int64, num_stages]
            empty_mbar: cute.struct.MemRange[cutlass.Int64, num_stages]
            acc_full_mbar: cute.struct.MemRange[cutlass.Int64, num_acc]
            acc_empty_mbar: cute.struct.MemRange[cutlass.Int64, num_acc]
            tile_full_mbar: cute.struct.MemRange[cutlass.Int64, num_acc]
            clc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * num_clc]
            tmem_holding_buf: cutlass.Int32
            tile_stage: cute.struct.MemRange[cutlass.Int32, num_stages]
            tile_acc: cute.struct.MemRange[cutlass.Int32, num_acc]
            seq_stage: cute.struct.MemRange[cutlass.Int32, num_stages]
            seq_acc: cute.struct.MemRange[cutlass.Int32, num_acc]
            clc_response: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, clc_words * num_clc], 16
            ]
            sLut: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2 * _LUT], 16]
            sSF: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 2 * 2 * 128], 128]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_smem_layout_staged.outer)],
                1024,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout_staged.outer)],
                1024,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            mRht,
            a_smem_layout_staged,
            a_mks_layout,
            b_smem_layout_staged,
            d_base,
            sfd_base,
            qa_base,
            sfa_base,
            pAmaxA,
            pAmaxC,
            rng_addr,
            n_hidden,
            m_tokens,
            tile_sched_params,
        ).launch(
            grid=[tiles_m, tiles_t, 1],
            block=[self.NUM_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        mRht: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        a_mks_layout: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        d_base: Int64,
        sfd_base: Int64,
        qa_base: Int64,
        sfa_base: Int64,
        pAmaxA: cute.Pointer,
        pAmaxC: cute.Pointer,
        rng_addr: Int64,
        n_hidden: Int32,
        m_tokens: Int32,
        tile_sched_params,
    ):
        S = self.NUM_STAGES
        A = self.NUM_ACC
        D = self.NUM_CLC_STAGES
        clc_words = self.CLC_RESPONSE_BYTES // 4
        END = Int32(self.END)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full_ptr = storage.full_mbar.data_ptr()
        empty_ptr = storage.empty_mbar.data_ptr()
        accf_ptr = storage.acc_full_mbar.data_ptr()
        acce_ptr = storage.acc_empty_mbar.data_ptr()
        tilef_ptr = storage.tile_full_mbar.data_ptr()

        if warp_idx == self.TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full_ptr + s, 1)
                    cute.arch.mbarrier_init(empty_ptr + s, 1 + len(self.ROW_WARPS))
                for a in cutlass.range_constexpr(A):
                    cute.arch.mbarrier_init(accf_ptr + a, 1)
                    cute.arch.mbarrier_init(acce_ptr + a, len(self.COL_WARPS))
                    cute.arch.mbarrier_init(tilef_ptr + a, 1)
        clc_pipeline = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.clc_mbar.data_ptr(),
            num_stages=D,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 32),
            tx_count=self.CLC_RESPONSE_BYTES,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        clc_response_ptr = storage.clc_response.data_ptr()

        tmem_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * (1 + len(self.COL_WARPS))
        )
        done_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * (1 + len(self.COL_WARPS))
        )
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_barrier,
            allocator_warp_id=self.MMA_WARP,
            is_two_cta=False,
            arch="sm_107",
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sA_mks = storage.sA.get_tensor(a_mks_layout.outer, swizzle=a_mks_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSF = storage.sSF.get_tensor(cute.make_layout(2 * 2 * 128))
        sLut = storage.sLut.get_tensor(cute.make_layout(2 * _LUT))
        sTile = storage.tile_stage.get_tensor(cute.make_layout(S))
        sTileAcc = storage.tile_acc.get_tensor(cute.make_layout(A))
        sSeq = storage.seq_stage.get_tensor(cute.make_layout(S))
        sSeqAcc = storage.seq_acc.get_tensor(cute.make_layout(A))

        tiles_m = n_hidden // self.TILE_H
        kmax = (cutlass.min(m_tokens, Int32(1024)) + Int32(127)) // Int32(128)

        acc_shape = tiled_mma.partition_shape_C((self.TILE_H, self.TILE_T))
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, A))

        if warp_idx == self.TMA_WARP:
            tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), clc_response_ptr
            )
            work_tile = tile_sched.initial_work_tile_info()
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, D)
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            thr_mma = tiled_mma.get_slice(0)
            tCgA = thr_mma.partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            i = Int32(0)
            while work_tile.is_valid_tile:
                m_idx = work_tile.tile_idx[0]
                t_idx = work_tile.tile_idx[1]
                s = i % S
                par = ((i // S) & 1) ^ 1
                # Philox sequence base of this tile, computed once for all epilogue threads.
                seqb = Int32(0)
                if cutlass.const_expr(self.sr):
                    lin = m_idx + (t_idx // kmax) * tiles_m
                    seqb = (t_idx % kmax) * Int32(512) + lin * kmax * Int32(512)
                cute.arch.mbarrier_wait(empty_ptr + s, par)
                with cute.arch.elect_one():
                    sTile[s] = m_idx | (t_idx << Int32(16))
                    sSeq[s] = seqb
                    cute.arch.mbarrier_arrive_and_expect_tx(full_ptr + s, self.tma_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, m_idx, t_idx, 0)],
                    tAsA[(None, s)],
                    tma_bar_ptr=full_ptr + s,
                )
                clc_pipeline.consumer_wait(clc_consumer_state)
                work_tile = tile_sched.work_tile_info_from_clc_response(
                    (clc_response_ptr + clc_consumer_state.index * clc_words).align(16)
                )
                clc_pipeline.consumer_release(clc_consumer_state)
                clc_consumer_state.advance()
                i += Int32(1)
            s = i % S
            par = ((i // S) & 1) ^ 1
            cute.arch.mbarrier_wait(empty_ptr + s, par)
            with cute.arch.elect_one():
                sTile[s] = END
                cute.arch.mbarrier_arrive(full_ptr + s)

        elif warp_idx == self.SCHED_WARP:
            tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), clc_response_ptr
            )
            work_tile = tile_sched.initial_work_tile_info()
            clc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.ProducerConsumer, D
            )
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, D)
            while work_tile.is_valid_tile:
                clc_pipeline.producer_acquire(clc_producer_state)
                clc_mbar = clc_pipeline.producer_get_barrier(clc_producer_state)
                clc_slot = (clc_response_ptr + clc_producer_state.index * clc_words).align(16)
                with cute.arch.elect_one():
                    cute.arch.issue_clc_query(clc_mbar, clc_slot)
                clc_producer_state.advance()
                clc_pipeline.consumer_wait(clc_consumer_state)
                work_tile = tile_sched.work_tile_info_from_clc_response(
                    (clc_response_ptr + clc_consumer_state.index * clc_words).align(16)
                )
                clc_pipeline.consumer_release(clc_consumer_state)
                clc_consumer_state.advance()
            clc_pipeline.producer_tail(clc_producer_state)

        elif warp_idx == self.MMA_WARP:
            tmem.allocate(self.TMEM_COLS)
            tmem.wait_for_alloc()
            acc_ptr = tmem.retrieve_ptr(Float32)
            tmem.relinquish_alloc_permit()
            tCtAcc = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
            thr_mma = tiled_mma.get_slice(0)
            gB = cute.local_tile(mRht, (_RHT_DIM, _RHT_DIM), (None, None, None))
            tCgB = thr_mma.partition_B(gB)
            with cute.arch.elect_one():
                cute.autovec_copy(tCgB[(None, None, None, 0, 0, 0)], sB[(None, None, None, 0)])
                cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            i = Int32(0)
            go = cutlass.Boolean(True)
            while go:
                s = i % S
                par_s = (i // S) & 1
                a = i % A
                par_a = ((i // A) & 1) ^ 1
                cute.arch.mbarrier_wait(full_ptr + s, par_s)
                packed = sTile[s]
                seqb = sSeq[s]
                go = packed != END
                cute.arch.mbarrier_wait(acce_ptr + a, par_a)
                with cute.arch.elect_one():
                    sTileAcc[a] = packed
                    sSeqAcc[a] = seqb
                    cute.arch.mbarrier_arrive(tilef_ptr + a)
                if go:
                    for kb in cutlass.range_constexpr(self.TILE_T // _RHT_DIM):
                        cute.gemm(
                            tiled_mma,
                            tCtAcc[(None, 0, kb, a)],
                            tCrA[(None, 0, kb, s)],
                            tCrB[(None, 0, 0, 0)],
                            tCtAcc[(None, 0, kb, a)],
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(accf_ptr + a)
                        tcgen05.commit(empty_ptr + s)
                i += Int32(1)
            done_barrier.arrive_and_wait()
            tmem.free(acc_ptr)

        elif warp_idx < len(self.COL_WARPS):
            c_amax = cute.make_tensor(pAmaxC, cute.make_layout((1,)))[0]
            enc_c, dec_c, mult_c = cute.arch.inline_ptx(
                self.ptx_gscale,
                write_only_types=[Float32, Float32, Float32],
                read_only_args=[c_amax],
            )
            # Column-path reciprocal table: entry k = min(1 / (fp8(k) * dec), FLT_MAX).
            sLut[Int32(_LUT) + tidx] = cute.arch.inline_ptx(
                self.ptx_lut, write_only_types=[Float32], read_only_args=[tidx.to(Uint32), dec_c]
            )
            cute.arch.barrier(
                barrier_id=self.LUT_COL_BAR, number_of_threads=32 * len(self.COL_WARPS)
            )

            tmem.wait_for_alloc()
            acc_ptr = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
            tAcc_mn = transform_partitioned_tensor_layout(tCtAcc)
            tAcc_epi = cute.flat_divide(tAcc_mn, (self.TILE_H, 32))
            atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), Float32)
            tiled_t2r = tcgen05.make_tmem_copy(atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            tq = tidx % 128
            g = cute.arch.make_warp_uniform(tidx // 128)
            wq = cute.arch.make_warp_uniform(tq // 32)
            lane = tq % 32
            thr_t2r = tiled_t2r.get_slice(tq)
            tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
            tTR_cD = thr_t2r.partition_D(cute.make_identity_tensor((self.TILE_H, 32)))
            rAcc0 = cute.make_rmem_tensor(tTR_cD.shape, Float32)
            rAcc1 = cute.make_rmem_tensor(tTR_cD.shape, Float32)

            keys = None
            off_u = Uint64(0)
            if cutlass.const_expr(self.sr):
                seed_u, off_u = _rng_state(rng_addr)
                keys = _philox_keys(seed_u, self.philox_rounds)
            half_tokens = m_tokens // 2
            i = Int32(0)
            go = cutlass.Boolean(True)
            while go:
                a = i % A
                par = (i // A) & 1
                cute.arch.mbarrier_wait(tilef_ptr + a, par)
                packed = sTileAcc[a]
                seqb = sSeqAcc[a]
                go = packed != END
                if go:
                    m_idx = packed & Int32(0xFFFF)
                    t_idx = packed >> Int32(16)
                    cute.arch.mbarrier_wait(accf_ptr + a, par)
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 2 * g, a)], rAcc0)
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 2 * g + 1, a)], rAcc1)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(acce_ptr + a)
                    hrow = m_idx * self.TILE_H + tq
                    seq = Uint64(0)
                    if cutlass.const_expr(self.sr):
                        seq = (Int32(128) + tq + seqb).to(Uint64)
                    outs = []
                    sfs = []
                    for v in cutlass.range_constexpr(4):
                        src = rAcc0 if v < 2 else rAcc1
                        base = 16 * (v % 2)
                        xs = [src[base + k] for k in range(16)]
                        wide = [
                            cute.arch.inline_ptx(
                                _PTX_WIDEN_BF16, write_only_types=[Uint32], read_only_args=[x]
                            )
                            for x in xs
                        ]
                        amax = cute.arch.inline_ptx(
                            self.ptx_amax_f32, write_only_types=[Uint32], read_only_args=xs
                        )
                        sf = cute.arch.inline_ptx(
                            self.ptx_sfcode,
                            write_only_types=[Uint32],
                            read_only_args=[amax, mult_c],
                        )
                        acc_scale = sLut[Int32(_LUT) + sf.to(Int32)]
                        if cutlass.const_expr(self.sr):
                            r0, r1, r2, r3 = _philox4(
                                off_u + (Int32(4) * g + Int32(v)).to(Uint64), seq, keys
                            )
                            o0, o1 = cute.arch.inline_ptx(
                                self.ptx_quant_f32,
                                write_only_types=[Uint32, Uint32],
                                read_only_args=wide + [acc_scale, r0, r1, r2, r3],
                            )
                        else:
                            o0, o1 = cute.arch.inline_ptx(
                                self.ptx_quant_f32,
                                write_only_types=[Uint32, Uint32],
                                read_only_args=wide + [acc_scale],
                            )
                        outs.append(o0)
                        outs.append(o1)
                        sfs.append(sf)
                    d_addr = (
                        d_base
                        + Int64(hrow) * Int64(half_tokens)
                        + Int64(t_idx * Int32(64) + g * Int32(32))
                    )
                    cute.arch.inline_ptx(_PTX_ST_V8, read_only_args=[d_addr] + outs)
                    sf_word = (
                        sfs[0]
                        | (sfs[1] << Uint32(8))
                        | (sfs[2] << Uint32(16))
                        | (sfs[3] << Uint32(24))
                    )
                    if cutlass.const_expr(self.swizzled_sf):
                        buf = (g * Int32(2) + (i & Int32(1))) * Int32(128)
                        # word (lane, wq) of the 32x4 transpose at lane*4 + (wq ^ (lane >> 3)):
                        # no bank conflicts
                        sSF[buf + lane * Int32(4) + (wq ^ (lane >> Int32(3)))] = sf_word
                        if g == 0:
                            cute.arch.barrier(barrier_id=3, number_of_threads=128)
                        else:
                            cute.arch.barrier(barrier_id=4, number_of_threads=128)
                        if wq == 0:
                            if lane < 16:
                                sw = (lane >> Int32(2)) & Int32(3)
                                sfw = [
                                    sSF[buf + lane * Int32(8) + (Int32(j) ^ sw)] for j in range(8)
                                ]
                                sf_addr = (
                                    sfd_base
                                    + (
                                        Int64(m_idx) * Int64(m_tokens // 64)
                                        + Int64(t_idx * Int32(2) + g)
                                    )
                                    * Int64(512)
                                    + Int64(lane * Int32(32))
                                )
                                cute.arch.inline_ptx(_PTX_ST_V8, read_only_args=[sf_addr] + sfw)
                    else:
                        sf_addr = (
                            sfd_base
                            + Int64(hrow) * Int64(m_tokens // 16)
                            + Int64(t_idx * Int32(8) + g * Int32(4))
                        )
                        cute.arch.inline_ptx(_PTX_ST_B32, read_only_args=[sf_addr, sf_word])
                i += Int32(1)
            done_barrier.arrive_and_wait()

        else:
            tid_r = tidx - Int32(32 * len(self.COL_WARPS))
            a_amax = cute.make_tensor(pAmaxA, cute.make_layout((1,)))[0]
            enc_a, dec_a, mult_a = cute.arch.inline_ptx(
                self.ptx_gscale,
                write_only_types=[Float32, Float32, Float32],
                read_only_args=[a_amax],
            )
            # Row-path reciprocal table (the 256 row-path threads, one entry each).
            sLut[tid_r] = cute.arch.inline_ptx(
                self.ptx_lut, write_only_types=[Float32], read_only_args=[tid_r.to(Uint32), dec_a]
            )
            cute.arch.barrier(
                barrier_id=self.LUT_ROW_BAR, number_of_threads=32 * len(self.ROW_WARPS)
            )

            hf = cute.arch.make_warp_uniform(tid_r // 128)
            wr = cute.arch.make_warp_uniform((tid_r % 128) // 32)
            lane = tid_r % 32
            # Token of this thread within the tile: warp wr, lane q*8 + r -> token
            # q*32 + wr*8 + r, so the warp's swizzled scale words are one contiguous 128 B segment.
            t_loc = (lane >> Int32(3)) * Int32(32) + wr * Int32(8) + (lane & Int32(7))
            atom_s2r = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            tiled_s2r = cute.make_tiled_copy_tv(
                atom_s2r,
                cute.make_layout((2, 128), stride=(128, 1)),
                cute.make_layout((64, 1), stride=(1, 64)),
            )
            thr_s2r = tiled_s2r.get_slice(hf * Int32(128) + t_loc)
            tXsX = thr_s2r.partition_S(sA_mks)
            n_lead = cute.rank(tXsX) - 1
            rX = cute.make_rmem_tensor(tXsX[(None,) * n_lead + (0,)].shape, cutlass.BFloat16)
            rX32 = cute.recast_tensor(rX, Uint32)

            keys = None
            off_u = Uint64(0)
            if cutlass.const_expr(self.sr):
                seed_u, off_u = _rng_state(rng_addr)
                keys = _philox_keys(seed_u, self.philox_rounds)
            half_hidden = n_hidden // 2
            i = Int32(0)
            go = cutlass.Boolean(True)
            while go:
                s = i % S
                par = (i // S) & 1
                cute.arch.mbarrier_wait(full_ptr + s, par)
                packed = sTile[s]
                seqb = sSeq[s]
                go = packed != END
                if go:
                    m_idx = packed & Int32(0xFFFF)
                    t_idx = packed >> Int32(16)
                    cute.copy(tiled_s2r, tXsX[(None,) * n_lead + (s,)], rX)
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(empty_ptr + s)
                    token = t_idx * self.TILE_T + t_loc
                    seq = Uint64(0)
                    if cutlass.const_expr(self.sr):
                        seq = (Int32(256 + 512) + t_loc * Int32(2) + hf + seqb).to(Uint64)
                    outs = []
                    sfs = []
                    for v in cutlass.range_constexpr(4):
                        words = [rX32[8 * v + j] for j in range(8)]
                        vals = list(
                            cute.arch.inline_ptx(
                                self.ptx_unpack,
                                write_only_types=[Uint32] * 16,
                                read_only_args=words,
                            )
                        )
                        # max over the (exact) fp32 values; see _ptx_amax16_f32
                        amax = cute.arch.inline_ptx(
                            self.ptx_amax_f32, write_only_types=[Uint32], read_only_args=vals
                        )
                        sf = cute.arch.inline_ptx(
                            self.ptx_sfcode,
                            write_only_types=[Uint32],
                            read_only_args=[amax, mult_a],
                        )
                        acc_scale = sLut[sf.to(Int32)]
                        if cutlass.const_expr(self.sr):
                            r0, r1, r2, r3 = _philox4(off_u + Uint64(v), seq, keys)
                            o0, o1 = cute.arch.inline_ptx(
                                self.ptx_quant_f32,
                                write_only_types=[Uint32, Uint32],
                                read_only_args=vals + [acc_scale, r0, r1, r2, r3],
                            )
                        else:
                            o0, o1 = cute.arch.inline_ptx(
                                self.ptx_quant_f32,
                                write_only_types=[Uint32, Uint32],
                                read_only_args=vals + [acc_scale],
                            )
                        outs.append(o0)
                        outs.append(o1)
                        sfs.append(sf)
                    qa_addr = (
                        qa_base
                        + Int64(token) * Int64(half_hidden)
                        + Int64(m_idx * Int32(64) + hf * Int32(32))
                    )
                    cute.arch.inline_ptx(_PTX_ST_V8, read_only_args=[qa_addr] + outs)
                    sf_word = (
                        sfs[0]
                        | (sfs[1] << Uint32(8))
                        | (sfs[2] << Uint32(16))
                        | (sfs[3] << Uint32(24))
                    )
                    if cutlass.const_expr(self.swizzled_sf):
                        # 128x4 swizzled scale block (512 B): token t's 4 codes at
                        # (t % 32) * 16 + (t // 32) * 4. With this thread->token map a warp's
                        # 32 words fill one contiguous 128 B segment.
                        sf_addr = (
                            sfa_base
                            + (Int64(t_idx) * Int64(n_hidden // 64) + Int64(m_idx * Int32(2) + hf))
                            * Int64(512)
                            + Int64(
                                wr * Int32(128)
                                + (lane & Int32(7)) * Int32(16)
                                + (lane >> Int32(3)) * Int32(4)
                            )
                        )
                        cute.arch.inline_ptx(_PTX_ST_B32, read_only_args=[sf_addr, sf_word])
                    else:
                        sf_addr = (
                            sfa_base
                            + Int64(token) * Int64(n_hidden // 16)
                            + Int64(m_idx * Int32(8) + hf * Int32(4))
                        )
                        cute.arch.inline_ptx(_PTX_ST_B32, read_only_args=[sf_addr, sf_word])
                i += Int32(1)


class RhtCastNvfp4Entry:
    """TVM-FFI entry point.

    Arguments, in order:
      mX        input, BF16 [M, N] row-major
      mRht      RHT matrix, BF16 [16, 16]
      mAmaxRow  rowwise (pre-RHT) amax, FP32 [1]
      mAmaxCol  columnwise (post-RHT) amax, FP32 [1]
      col_data  address of the columnwise data, FP4 [N, M]
      col_scale address of the columnwise scales, E4M3
      row_data  address of the rowwise data, FP4 [M, N]
      row_scale address of the rowwise scales, E4M3
      rng_state address of the int64 (seed, offset) pair; read only with stochastic rounding
      stream    CUDA stream
    """

    def __init__(self, stochastic_rounding: bool, swizzled_scales: bool, philox_rounds: int):
        self.kernel = RhtCastNvfp4Kernel(stochastic_rounding, swizzled_scales, philox_rounds)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mRht: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: cute.Tensor,
        col_data: Int64,
        col_scale: Int64,
        row_data: Int64,
        row_scale: Int64,
        rng_state: Int64,
        stream: cuda.CUstream,
    ):
        m = mX.shape[0]
        n = mX.shape[1]
        # The kernel reads X as an MN-major A operand: hidden is the contiguous mode.
        mXT = cute.make_tensor(mX.iterator, cute.make_layout((n, m, 1), stride=(1, n, n * m)))
        mRhtT = cute.make_tensor(
            mRht.iterator, cute.make_layout((_RHT_DIM, _RHT_DIM, 1), stride=(1, _RHT_DIM, 0))
        )
        self.kernel(
            mXT,
            mRhtT,
            col_data,
            col_scale,
            row_data,
            row_scale,
            mAmaxRow.iterator,
            mAmaxCol.iterator,
            rng_state,
            n,
            m,
            stream,
        )


def compile_rht_cast_nvfp4(stochastic_rounding: bool, swizzled_scales: bool, philox_rounds: int):
    """Compile the kernel for runtime M and N (multiples of TILE), TVM-FFI calling convention."""
    entry = RhtCastNvfp4Entry(stochastic_rounding, swizzled_scales, philox_rounds)
    gmem = cute.AddressSpace.gmem

    def fake(dtype, shape, align, order):
        return cute.runtime.make_fake_compact_tensor(
            dtype, shape, stride_order=order, memspace=gmem, assumed_align=align
        )

    sym_m = cute.sym_int32(divisibility=TILE)
    sym_n = cute.sym_int32(divisibility=TILE)
    return cute.compile(
        entry,
        fake(cutlass.BFloat16, (sym_m, sym_n), 16, (1, 0)),
        fake(cutlass.BFloat16, (_RHT_DIM, _RHT_DIM), 16, (1, 0)),
        fake(cutlass.Float32, (1,), 4, (0,)),
        fake(cutlass.Float32, (1,), 4, (0,)),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        cute.runtime.make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def get_rht_cast_nvfp4_function(
    fn_name: str, stochastic_rounding: bool, swizzled_scales: bool, philox_rounds: int
) -> bool:
    """Compile the kernel variant and register it in the TVM-FFI registry under `fn_name`.

    `philox_rounds` is the library's NVTE_BUILD_NUM_PHILOX_ROUNDS, so stochastic rounding draws
    the same random numbers as the CUTLASS kernel.

    Returns True when a kernel is registered under `fn_name`, False when this device is not
    supported (the C++ dispatcher then caches the miss and uses the CUTLASS kernel).
    """
    # pylint: disable=import-outside-toplevel
    import logging

    import tvm_ffi

    from ...utils import device_compute_capability

    logger = logging.getLogger(__name__)
    try:
        if tvm_ffi.get_global_func(fn_name, allow_missing=True) is not None:
            return True
        major, minor = device_compute_capability()
        if (major, minor) not in ((10, 0), (10, 3), (10, 7)):
            logger.warning(
                "CuTeDSL RHT + NVFP4 cast is written for SM 10.0, 10.3 and 10.7, found %d.%d;"
                " using the CUTLASS kernel.",
                major,
                minor,
            )
            return False
        compiled = compile_rht_cast_nvfp4(
            bool(stochastic_rounding), bool(swizzled_scales), int(philox_rounds)
        )
        native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
        tvm_ffi.register_global_func(
            fn_name, native if native is not None else compiled, override=True
        )
        return True
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error(
            "CuTeDSL RHT + NVFP4 cast compilation & registration failed,"
            " using the CUTLASS kernel: %s",
            e,
        )
        return False
