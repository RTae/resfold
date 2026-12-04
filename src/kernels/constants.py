"""The numbers of the kernels layer, each named once with its meaning and its source.

The kernels, their launchers and their public modules read every number from here, so no number appears bare in their
code. A value that comes from official AlphaFold 3 cites its file at revision c0f97ed (Apache 2.0), under
``benchmarks-models/alphafold3/src/alphafold3/``. ``tests/core/kernels/test_constants.py`` pins every value, so a change
is an edit of this file and never a drift.

This module imports nothing, so a Triton launcher, a public module and a test can all read it. A Triton
kernel reads a global only when it is a ``tl.constexpr`` (``global_lookup`` in Triton 3.8,
``compiler/code_generator.py``). Each launcher therefore wraps the values that its kernels read, for example
``LOG2_E = tl.constexpr(constants.LOG2_E)``. The kernel then compiles to the same program as with the bare
number, because Triton also turns a bare number into a ``tl.constexpr`` (``visit_Constant``).
"""

# ------------------------------------------------------------------ math

# log2(e), the factor that turns exp(x) into exp2(x * LOG2_E). As a Python float it equals
# math.log2(math.e) and 1 / math.log(2). The flash kernel runs its softmax in base 2: exp2 is the GPU's
# native exponential, so the kernel multiplies each logit by LOG2_E once.
LOG2_E = 1.4426950408889634

# The most negative float32, torch.finfo(torch.float32).min. With mask_mode="where", a masked key takes it
# as its logit, as Tokamax's attention does for AF3's GridSelfAttention (model/network/modules.py:183).
FLOAT32_MIN = -3.4028234663852886e38

# ------------------------------------------------------------------ numerics of AlphaFold 3

# The epsilon that hm.LayerNorm adds to the variance (model/components/haiku_modules.py:68). Every
# LayerNorm of AF3 keeps this default.
LAYER_NORM_EPS = 1e-5

# The additive key mask: with mask_mode="additive", the logit of a masked key drops by this value. AF3
# writes it as 1e9 * (mask - 1.0) (model/network/diffusion_transformer.py:141 and 289,
# model/network/modules.py:116).
ADDITIVE_MASK_VALUE = 1e9

# ------------------------------------------------------------------ Triton and GPU limits

# The smallest tile side that tl.dot takes. A launcher pads a narrower axis up to it.
DOT_MIN_SIZE = 16

# Triton compiles a separate variant of a kernel when an integer argument is a multiple of 16. The variants
# can add the LayerNorm sums in another order. So bands keep the bits of one band only when the band size
# and N are multiples of this value (triangle_multiplication.py).
TRITON_DIVISIBILITY = 16

# The shared memory that one program can take on an RTX 4090 (shared_memory_per_block_optin, 99 KiB). It
# is the least of the GPUs that we use, so a float32 launch must fit it.
RTX_4090_SHARED_MEMORY = 101376

# A float32 tile takes twice the shared memory of a 16-bit tile. A float32 launch caps the rows and columns
# of its tile at FP32_MAX_BLOCK and keeps FP32_NUM_STAGES pipeline stage, so that every program fits
# RTX_4090_SHARED_MEMORY. Float32 is the verification path. A 16-bit launch keeps HALF_NUM_STAGES.
FP32_MAX_BLOCK = 32
FP32_NUM_STAGES = 1
HALF_NUM_STAGES = 2

# ------------------------------------------------------------------ tiles, one group per kernel
# A tile sets the rows (block_m), the columns (block_n) and the slice of the sum (block_k) of one program,
# the warps that run the program, and the pipeline stages of its loads.

# flash_attention. Inside the real triangle attention on an H100 at N = 1024 (2026-09-24), a node took
# 7.27 ms with 64 x 64 tiles and 2 stages, 7.52 ms with 64 x 32 and 3 stages, and 9.06 ms with 128 x 32
# and 3 stages, although an isolated sweep of the kernel had ranked 128 x 32 first. The comparison kept
# 4 warps. QUERY_BLOCK_ROWS is also the band unit of ops/attention.py, flash_self_attention: queries in
# bands of a multiple of it keep the bits of one call.
QUERY_BLOCK_ROWS = 64
FLASH_BLOCK_K = 64
FLASH_NUM_STAGES = 2
FLASH_NUM_WARPS = 4

# fused_linear: layer_norm_linear and gated_projection. StreamFold's first choice (2026-09-24), with no
# recorded measurement. LINEAR_MAX_CHUNK is the widest chunk of input channels that one step loads.
LINEAR_BLOCK_M = 64
LINEAR_BLOCK_N = 64
LINEAR_NUM_WARPS = 4
LINEAR_MAX_CHUNK = 128

# fused_transition. StreamFold's first choice (2026-09-23), with no recorded measurement. Rows of at most
# TRANSITION_RESIDENT_MAX_C channels keep their normalized values in registers: the pair transition (128
# channels) and the MSA transition (64). The single transition (384) runs the wide program, whose output
# blocks hold at most TRANSITION_MAX_BLOCK_OUT channels.
TRANSITION_BLOCK_M = 32
TRANSITION_BLOCK_I = 32
TRANSITION_BLOCK_C = 32
TRANSITION_NUM_WARPS = 4
TRANSITION_NUM_STAGES = 2
TRANSITION_RESIDENT_MAX_C = 256
TRANSITION_MAX_BLOCK_OUT = 128

# triangle_multiplication, stage 1 (projection) and stage 3 (epilogue). Measured on an H100 at N = 1024 in
# BF16 (benchmarks/kernels/tune_kernels.py, 2026-09-24): the projection took 0.570 ms with 64 x 32 tiles and
# 0.703 ms with 64 x 64, the epilogue 0.805 ms with 64 x 32 and 1.231 ms with 32 x 32.
TRIMUL_PROJECT_BLOCK_M = 64
TRIMUL_PROJECT_BLOCK_N = 32
TRIMUL_EPILOGUE_BLOCK_M = 64
TRIMUL_EPILOGUE_BLOCK_N = 32
TRIMUL_NUM_WARPS = 4
# triangle_multiplication, stages 1 and 3 at more channels than a tile holds: the kernels loop over chunks of
# TRIMUL_CHANNEL_CHUNK channels, the C of AF3's trunk, so each chunk has the shared memory of a 128-channel
# tile. OpenDDE's 384 channels take 3 chunks. With the update written in place, the chunked epilogue writes
# TRIMUL_CHUNKED_EPILOGUE_ROWS rows at a time into a scratch tensor, about 48 MiB at C = 384 in BF16. Both are
# StreamFold's choices for OpenDDE (2026-10-11), with no recorded measurement.
TRIMUL_CHANNEL_CHUNK = 128
TRIMUL_CHUNKED_EPILOGUE_ROWS = 65536

# triangle_multiplication, stage 2 (contraction). One tile per GPU class, the same for every length and
# every band. A tile chosen per shape could change the order of the sum and so break the bit identity of
# bands. Measured in BF16 on 2026-09-26 with benchmarks/kernels/trimul_contraction.py tiles, summed over both
# directions of each shape:
# - H100: 128 x 256 x 64, 8 warps, 3 stages took 1.22x of cuBLAS's time (N = 2048 and 4096 whole, a
#   256-row band at N = 8064), and 128 x 64 x 32, 4 warps, 3 stages took 2.00x.
# - RTX 4090: the same two tiles took 0.88x and 0.92x (N = 1024, 2048 and 2560 whole).
# On each GPU every tile gave the same bits. The large tile ran on the RTX 4090, so a GPU with less
# shared memory than RTX_4090_SHARED_MEMORY keeps the small tile. Float32 keeps TRIMUL_FP32_TILES on every
# GPU: two stages of its operand tiles take 24 KB of shared memory, well within the RTX 4090's.
TRIMUL_SMALL_TILES = dict(block_m=128, block_n=64, block_k=32, num_warps=4, num_stages=3)
TRIMUL_LARGE_TILES = dict(block_m=128, block_n=256, block_k=64, num_warps=8, num_stages=3)
TRIMUL_FP32_TILES = dict(block_m=64, block_n=32, block_k=32, num_warps=4, num_stages=2)
# The contraction launches its programs in groups of TRIMUL_GROUP_M row blocks, so that programs which
# share operand tiles run close together and find them in L2.
TRIMUL_GROUP_M = 8
# Triangle attention's flash kernel starts its programs in groups of TRIANGLE_ATTENTION_BATCH_GROUP batch entries, so
# that the programs which read one tile of the shared bias run side by side (_flash_triton.py, _program_tile). Gate 16's
# sweep of 4, 8, 16 and 32 inside the real operation kept 8 (owner, 2026-11-01). The group changes no value.
TRIANGLE_ATTENTION_BATCH_GROUP = 8
# Triangle attention's flash tile, by name: the query and key blocks, the pipeline stages and the warps. The default,
# TRIANGLE_ATTENTION_TILE, is the tile of every flash call. Gate 33's tile screen inside the real operation on the RTX
# PRO 6000 (2026-11-05) gave the bits of the default with 3 stages, and a whole-run pair compares the two (owner,
# decision 41 a, 2026-11-06). Gate 39's variants (owner, decision 59 a, 2026-11-08) add the rows R of one program,
# rR in the name: the kernel _flash_fwd_rows, whose programs serve R batch entries that share one bias tile, on 16-bit
# inputs only. They keep the key block and 2 stages, and some take 128 queries. In the package, only src/ops/triangle.py
# reads them.
TRIANGLE_ATTENTION_TILE = f"{QUERY_BLOCK_ROWS}x{FLASH_BLOCK_K}s{FLASH_NUM_STAGES}w{FLASH_NUM_WARPS}"
TRIANGLE_ATTENTION_TILES = {TRIANGLE_ATTENTION_TILE: dict(num_stages=FLASH_NUM_STAGES, num_warps=FLASH_NUM_WARPS),
                            "64x64s3w4": dict(num_stages=3, num_warps=4),
                            "64x64s2w4r2": dict(block_q=64, num_stages=2, num_warps=4, rows=2),
                            "64x64s2w8r3": dict(block_q=64, num_stages=2, num_warps=8, rows=3),
                            "128x64s2w8": dict(block_q=128, num_stages=2, num_warps=8, rows=1),
                            "128x64s2w8r2": dict(block_q=128, num_stages=2, num_warps=8, rows=2),
                            "128x64s2w8r3": dict(block_q=128, num_stages=2, num_warps=8, rows=3)}

# projection: the one tile, for every shape and every GPU. A tile chosen per shape or per GPU class could
# change the order of the sum. 16 columns are one block's heads of AF3's token transformer, so the bias of
# one block alone is one column block of its super-block's product. Two stages of the float32 operand
# tiles take 2 * (64 * 32 + 32 * 16) * 4 = 20480 bytes of shared memory, within RTX_4090_SHARED_MEMORY.
PROJECTION_TILE = dict(block_m=64, block_n=16, block_k=32, num_warps=4, num_stages=2)

# ------------------------------------------------------------------ our Hopper triangle attention (step 1)

# Gate 21's kernel, step 1. One work tile
# is (head, row group, query tile): SM90_ROW_GROUP pair rows share one bias tile, and each consumer warpgroup takes
# one row of the group with SM90_QUERY_TILE queries. Keys come in tiles of SM90_KEY_TILE and bias slots of
# SM90_KEY_CHUNK keys, the n of one wgmma.
SM90_ROW_GROUP = 3
SM90_QUERY_TILE = 128
SM90_KEY_TILE = 128
SM90_KEY_CHUNK = 32
# One persistent block for each SM of the H100 PCIe. A static round robin gives tile t to block t % SM90_BLOCKS, so
# the tiles of one wave run at the same time.
SM90_BLOCKS = 114
# The default order: super-tiles of 14 row groups x 8 query tiles, row group fastest inside, chosen by gate 21's job R1.
SM90_ORDER = (14, 8)
# The wave fence: a block arrives SM90_FENCE_STEPS key steps before the end of its tile, and the producer waits for
# the wave before at most SM90_FENCE_TIMEOUT_NS of %globaltimer before its next tile.
SM90_FENCE_STEPS = 4
SM90_FENCE_TIMEOUT_NS = 20_000

# ------------------------------------------------------------------ packed-bias diffusion attention (gate 54 / 54b)

# Key group width for u2_max (1x32) and INT4 (1x32) base pair-bias packing, and the padding multiple N_pad.
PACKED_BIAS_GROUP = 32
# Spatial tile side for sparse 16x16 4-bit residual tiles and row-band alignment of the fused u2_max packer.
PACKED_BIAS_TILE = 16
# Query and key tile sides of the fused packed-bias FlashAttention kernel (two 1x32 base groups per key step).
PACKED_BIAS_BLOCK_Q = 64
PACKED_BIAS_BLOCK_K = 64
# Sample row counts R that one CTA of the packed-bias attention kernel serves (float32 keeps R=1).
PACKED_BIAS_ROWS = (1, 2, 3)
# Warp counts for the packed-bias attention kernel (8 warps for R=3, 4 warps for R=1 or R=2; gate 54b).
PACKED_BIAS_WARPS = 4
PACKED_BIAS_ROWS3_WARPS = 8
# Row-band Triton packers keep 1 pipeline stage and 4 warps so shared memory stays under 8 KiB.
PACKED_BIAS_PACK_WARPS = 4
PACKED_BIAS_PACK_STAGES = 1
# Unsigned storage bias (+7) for symmetric signed INT4 codes in [-7, 7], stored as 0..14 in 4-bit nibbles.
PACKED_BIAS_INT4_BIAS = 7
# Positive floor for u2_max BF16 step and FP16 scale fallback on zero/underflowing groups (gate 54).
PACKED_BIAS_SCALE_FLOOR = 1e-30
# Largest finite float16 value; clamps INT4 base and residual scales so extreme inputs saturate without inf/NaN.
PACKED_BIAS_FP16_MAX = 65504.0

# ------------------------------------------------------------------ trunk residual pair quantization

# Trunk pair grid channel width (C = 128 = 4 groups of 32 channels).
RESIDUAL_PAIR_CHANNELS = 128
RESIDUAL_PAIR_GROUP = 32
RESIDUAL_PAIR_NUM_GROUPS = 4
# Finite max representable magnitude in FP8 E4M3FN, FP16, symmetric INT4 (+-7), and symmetric INT8 (+-127).
RESIDUAL_PAIR_E4M3_MAX = 448.0
RESIDUAL_PAIR_FP16_MAX = 65504.0
RESIDUAL_PAIR_INT4_QMAX = 7.0
RESIDUAL_PAIR_INT8_QMAX = 127.0
# Non-negative storage biases for nibble-packed INT4 (+7 -> 0..14) and uint8-stored INT8 (+128 -> 1..255).
RESIDUAL_PAIR_INT4_BIAS = 7
RESIDUAL_PAIR_INT8_BIAS = 128
# Clamped IEEE FP32 biased exponent bounds for UE8M0 micro-scaling (2^-126 .. 2^+127).
RESIDUAL_PAIR_UE8M0_MIN = 1
RESIDUAL_PAIR_UE8M0_MAX = 254
# Positive scale/amax floors preventing zero division and FP16 subnormal underflow on residuals.
RESIDUAL_PAIR_SCALE_FLOOR_LO = 1e-8
RESIDUAL_PAIR_AMAX_FLOOR_MXFP8 = 1e-12
# Pairs processed per Triton program along flattened [D0 * D1].
RESIDUAL_PAIR_BLOCK_P = 32


def trimul_chunked(c: int) -> bool:
    """Whether triangle multiplication of ``c`` channels uses chunked kernels."""
    if c < 1:
        raise ValueError(f"triangle multiplication C must be positive, got {c}")
    chunk = TRIMUL_CHANNEL_CHUNK
    if c > chunk:
        if c % chunk:
            raise ValueError(f"the triangle multiplication's C above {chunk} must be a multiple of {chunk}, got {c}")
        return True
    if c & (c - 1):
        raise ValueError(f"the triangle multiplication's C up to {chunk} must be a power of two, got {c}")
    return False
