"""Share triangle-attention launch and tile options between drivers and the CLI.

The default launch groups batches and uses a row-major key mask; triton-original keeps the earlier order.
Those launch orders preserve values. A different flash tile makes no bit-identity promise.
The PyTorch path records its actual mask layout without a Triton launch group.
Package imports stay lazy so command validation needs no torch and respects an explicit package checkout.
"""

import argparse

DEFAULT = "triton"
ORIGINAL = "triton-original"
NAMES = f"{DEFAULT} or {ORIGINAL}"
TRITON, TORCH = "triton", "torch"   # the kernels that build the bands of triangle attention
SCOPE = "triangle attention"   # the calls that a name reaches
ROW_MAJOR, BAND_COPY = "row-major", "band-copy"   # one uint8 copy for each call, or the launch's copy of each band


def check_name(name):
    """Raises ValueError for a name that is not one of :data:`NAMES`. It reads no package."""
    if name not in (DEFAULT, ORIGINAL):
        raise ValueError(f"--attention-kernel takes {NAMES}, not {name!r}")


def batch_group(name):
    """The switch's value for ``name``: None for today's order. Raises ValueError for another name."""
    check_name(name)
    if name == ORIGINAL:
        return None
    from src.kernels.constants import TRIANGLE_ATTENTION_BATCH_GROUP

    return TRIANGLE_ATTENTION_BATCH_GROUP


def argument(text):
    """The argparse type of ``--attention-kernel``: the name, once :func:`check_name` accepts it."""
    try:
        check_name(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return text


def named(kernel, group, mask):
    return {"attention_kernel": kernel, "attention_batch_group": group, "attention_key_mask": mask,
            "attention_kernel_scope": SCOPE}


def fields(name):
    """The fields of a record that name the launch of ``name``: the group and the key mask's layout, which one switch
    selects together, and the calls they reach."""
    group = batch_group(name)
    return named(name, group, BAND_COPY if group is None else ROW_MAJOR)


def in_effect(kernels=TRITON):
    """The fields of a record that name what the package in use runs on ``kernels``, from its switch as it stands. A
    package from before the switch runs today's launch."""
    if kernels not in (TRITON, TORCH):
        return {"attention_kernel": kernels}
    import src.ops.triangle as triangle

    group = getattr(triangle, "attention_batch_group", None)
    if kernels == TORCH:
        return named(TORCH, None, None if group is None else ROW_MAJOR)
    return named(ORIGINAL if group is None else DEFAULT, group, BAND_COPY if group is None else ROW_MAJOR)


def apply(name, kernels=TRITON):
    """Set the switch of triangle attention to ``name``, and return :func:`in_effect` on ``kernels``. Only the Triton
    kernels take a launch: on other kernels the switch stays. Raises ValueError when the name is not one of
    :data:`NAMES`, or when another wrapper took the kernel's place, as the wrapper might not pass the group on."""
    check_name(name)
    import src.kernels.flash_attention as kernel
    import src.ops.triangle as triangle

    if kernels == TRITON and hasattr(triangle, "attention_batch_group"):
        if triangle.flash_attention is not kernel.flash_attention:
            raise ValueError(f"--attention-kernel {name}: src.ops.triangle.flash_attention is "
                             f"{triangle.flash_attention!r}, not the flash kernel, so the batch group might not reach it")
        triangle.attention_batch_group = batch_group(name)
    return in_effect(kernels)


def tiles():
    """The names of ``--attention-tile``, the default first."""
    from src.kernels.constants import TRIANGLE_ATTENTION_TILE, TRIANGLE_ATTENTION_TILES

    return (TRIANGLE_ATTENTION_TILE, *(tile for tile in TRIANGLE_ATTENTION_TILES if tile != TRIANGLE_ATTENTION_TILE))


def check_tile(name):
    """Raises ValueError for a tile that is not one of :func:`tiles`."""
    if name not in tiles():
        raise ValueError(f"--attention-tile takes {' or '.join(tiles())}, not {name!r}")


def tile_argument(text):
    """The argparse type of ``--attention-tile``: the name, once :func:`check_tile` accepts it."""
    try:
        check_tile(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return text


def tile_fields(name):
    """The fields of a configuration that name the tile ``name``: none for the default tile."""
    check_tile(name)
    return {} if name == tiles()[0] else {"attention_tile": name}


def tile_in_effect(kernels=TRITON):
    """The field of a status that names the flash tile that the package in use runs on ``kernels``, from its switch as
    it stands, the default's too. The PyTorch kernels take no tile, and the reference code builds no bands."""
    if kernels == TORCH:
        return {"attention_tile": None}
    if kernels != TRITON:
        return {}
    import src.ops.triangle as triangle

    return {"attention_tile": triangle.attention_tile}


def apply_tile(name, kernels=TRITON):
    """Set the flash tile of triangle attention to ``name``, and return :func:`tile_in_effect` on ``kernels``. Raises
    ValueError when the name is not one of :func:`tiles`, and, for a tile other than the default, on kernels other than
    Triton's or when another wrapper took the kernel's place, as the wrapper might not pass the tile on."""
    check_tile(name)
    import src.kernels.flash_attention as kernel
    import src.ops.triangle as triangle

    if name != tiles()[0]:
        if kernels != TRITON:
            raise ValueError(f"--attention-tile {name} needs the Triton kernels, whose flash tile it sets")
        if triangle.flash_attention is not kernel.flash_attention:
            raise ValueError(f"--attention-tile {name}: src.ops.triangle.flash_attention is "
                             f"{triangle.flash_attention!r}, not the flash kernel, so the tile might not reach it")
    triangle.attention_tile = name
    return tile_in_effect(kernels)
