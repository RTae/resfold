"""The publication style of every figure in the vault.

The style follows the house style of figures4papers by Chen Liu (https://github.com/ChenLiu-1996/figures4papers,
``scientific-figure-making/references/design-theory.md``, CC BY-NC 4.0): a sans-serif font, heavy left and bottom
spines with no top or right spine, frameless legends, a blue, green, red and gray palette with fixed roles, and
300 dpi export. The paper-figures skill and ``.omp/AGENTS.md``, "Figures", say how to use it.

The vault adds one rule: a figure in a note names its title, hardware, settings and memory counter itself, since the
note adds no caption. A design picture names symbols only. :func:`header` draws that text, and :func:`save` writes it
into the PNG for the note. The PDF leaves it out, for a paper whose caption carries it.

Use::

    import figstyle as fs
    fs.apply()
    fig, ax = plt.subplots(figsize=(9, 6))
    ...
    fs.header(fig, "Peak memory against length", "1x H100 PCIe 80GB, 3 trunk passes, 1 sample")
    fs.save(fig, out_dir, "fig-memory-vs-n")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

# The palette of figures4papers (design-theory.md section 9), its teal and violet accents, a darker gray and a darker
# green. Blue marks the method a figure is about, green its variants, red and pink the comparators, gray the rest.
PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B", "green_4": "#2F9E6E",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "gray": "#767676", "dark": "#4D4D4D", "ink": "#272727",
    "highlight": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E",
}

# The fixed role of each program and phase in this vault. Every figure uses these, so a program keeps its color.
PROGRAM = {
    "StreamFold store": PALETTE["blue_main"],
    "StreamFold recompute": PALETTE["blue_secondary"],
    "StreamFold store, diffusion offload": PALETTE["green_3"],
    "StreamFold recompute, diffusion offload": PALETTE["green_2"],
    "StreamFold recompute, whole-run offload": PALETTE["green_4"], "StreamFold store, whole-run offload": PALETTE["green_4"], "StreamFold store, whole-run offload after the trunk": PALETTE["green_4"],
    "official AF3": PALETTE["red_strong"],
    "official AF3, unified memory": PALETTE["red_2"],
    "MegaFold": PALETTE["violet"],
    "AF3 PyTorch": PALETTE["gray"],
}
# Phases take colors that no program in the same figure uses. A design picture may name an offload configuration
# beside the phases, as it draws no program in its program color, so green there means only the confidence phase.
PHASE = {"input": PALETTE["neutral"], "trunk": PALETTE["teal"], "diffusion": PALETTE["highlight"],
         "confidence": PALETTE["green_3"]}
INK, MUTED = PALETTE["ink"], PALETTE["gray"]
# The marker of each configuration, by the ID of the ceiling probes (the Terms of profiling-index.md): A is AF3
# PyTorch, B MegaFold, C, D and E official AF3, S StreamFold's store mode and S-recompute its recompute mode. A
# "-docker" configuration shares its marker with the one it repeats. D and the "-docker" configurations run with
# DeepMind's Docker XLA flag. A figure that mixes runs with and without it marks the flag with a dot in the marker.
ARM_MARKER = {"S": "o", "S-recompute": "^", "S-offload-pair-diffusion": "o", "S-recompute-offload-pair-diffusion": "^",
              "S-offload-pair-trunk-diffusion-confidence": "o", "S-recompute-offload-pair-trunk-diffusion-confidence": "^", "S-offload-pair-diffusion-confidence": "h", "C-docker": "s", "C": "s", "D": "p", "E-docker": "D", "E": "D", "A": "v", "B": "X"}

# design-theory.md section 8: 16 pt text and 2.5 pt spines for a compact figure, 24 pt and 3 pt for a large panel.
SIZES = {"compact": (16, 2.5), "large": (24, 3.0)}

_HEADER_GID = "figstyle-header"


def apply(size: str = "compact") -> None:
    """Set the rcParams of the style. Call once, before the first figure."""
    matplotlib.use("Agg")
    font_size, spine = SIZES[size]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size * 0.875,
        "ytick.labelsize": font_size * 0.875,
        "legend.fontsize": font_size * 0.875,
        "axes.linewidth": spine,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.width": spine,
        "ytick.major.width": spine,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "lines.linewidth": 2.5,
        "lines.markersize": 9,
        "legend.frameon": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def header(fig, title: str, subtitle: str = "", top_inches: float = 0.25) -> None:
    """Draw the note's title and settings line at the top left. :func:`save` leaves them out of the PDF."""
    height = fig.get_size_inches()[1]
    size = plt.rcParams["font.size"]
    fig.text(0.01, 1 - top_inches / height, title, fontsize=size * 1.25, fontweight="bold", color="black",
             ha="left", va="top", gid=_HEADER_GID)
    if subtitle:
        fig.text(0.01, 1 - (top_inches + size * 1.25 / 72 * 1.5) / height, subtitle, fontsize=size * 0.8,
                 color=MUTED, ha="left", va="top", gid=_HEADER_GID)


def footnote(fig, *lines: str, x: float = 0.01, bottom_inches: float = 0.12) -> None:
    """Muted notes at the bottom left, the last line lowest. Like the header they carry what a caption would, so
    :func:`save` leaves them out of the PDF."""
    height = fig.get_size_inches()[1]
    size = plt.rcParams["font.size"] * 0.8
    step = size * 1.6 / 72
    for k, line in enumerate(reversed(lines)):
        fig.text(x, (bottom_inches + k * step) / height, line, fontsize=size, color=MUTED, ha="left", va="bottom",
                 gid=_HEADER_GID)


def light_grid(ax, axis: str = "y") -> None:
    """A light grid, only where a reader must read values across a wide panel (paper-figures skill, "Style")."""
    ax.grid(axis=axis, color=PALETTE["neutral"], lw=0.9, alpha=0.8)
    ax.set_axisbelow(True)


def tint(colour: str, amount: float):
    """``colour`` mixed with white: ``amount`` 1 is the colour, 0 is white."""
    r, g, b = matplotlib.colors.to_rgb(colour)
    return (1 - amount * (1 - r), 1 - amount * (1 - g), 1 - amount * (1 - b))


def save(fig, out_dir, stem: str, *, dpi: int = 300, pdf: bool = True) -> list[Path]:
    """Write ``stem.png`` with the header at ``dpi``, and ``stem.pdf`` without it. Returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stem}.png"]
    fig.savefig(paths[0], dpi=dpi)
    if pdf:
        head = [t for t in fig.texts if t.get_gid() == _HEADER_GID]
        for t in head:
            t.set_visible(False)
        paths.append(out / f"{stem}.pdf")
        fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.05, metadata={"CreationDate": None})
        for t in head:
            t.set_visible(True)
    plt.close(fig)
    for p in paths:
        print(f"wrote {p}")
    return paths


def settings(gpu: str, samples: int | None = None, passes: int | None = None, steps: int | str | None = None,
             *more: str) -> str:
    """The one settings line under a results figure's title, for :func:`header`: the GPU, then the sample count, the
    trunk passes and the diffusion steps, then any more sentences. ``settings("H100 80GB", 1, 3, 20)`` gives
    ``"H100 80GB. 1 sample, 3 trunk passes, 20 steps."``. A setting that every run of the figure shares as its default
    goes in the note, and commits, buses and pools go in the Method and the data files (.omp/AGENTS.md, "Figures")."""
    run = ", ".join(part for part in (
        samples is not None and f"{samples} sample{'' if samples == 1 else 's'}",
        passes is not None and f"{passes} trunk pass{'' if passes == 1 else 'es'}",
        steps is not None and (steps if isinstance(steps, str) else f"{steps} steps")) if part)
    return " ".join(f"{part.rstrip('.')}." for part in (gpu, run, *more) if part)


# The programs of Tier 2 of the benchmark v2 gate (note/6-archive/benchmark-v2-gate/03-tier-2.md),
# added 2026-10-07. They join the dictionaries above here, below every function, so that the line numbers that
# .omp/AGENTS.md ("Figures") cites in this file stay right. The Boltz-2 programs take warm colors: native Boltz-2, the
# control, dark brown, and LMI4Boltz orange. BioIR keeps one purple for both of its models, as the gate asks that BioIR
# keep its one color in every figure, and native OpenFold3 takes olive. BioIR Boltz-2 with its CUDA graph takes the
# lighter purple, as recompute mode takes a lighter blue than store mode. No phase color and no color of an earlier
# program repeats.
PALETTE.update({"brown": "#7F4F24", "orange": "#E69F00", "purple": "#6A3D9A", "purple_light": "#A68BC7",
                "olive": "#999933"})
PROGRAM.update({
    "native Boltz-2": PALETTE["brown"],
    "LMI4Boltz": PALETTE["orange"],
    "BioIR Boltz-2": PALETTE["purple"],
    "BioIR Boltz-2, CUDA graph": PALETTE["purple_light"],
    "BioIR OpenFold3 preview2": PALETTE["purple"],
    "native OpenFold3": PALETTE["olive"],
})
# The markers of the Tier 2 arms, by the arm IDs of benchmarks/fuse/ceiling_probe.py. BioIR Boltz-2 with its default CUDA
# graph is BioIR Boltz-2 in another configuration: the lighter purple of PROGRAM["BioIR Boltz-2, CUDA graph"], its own
# marker.
ARM_MARKER.update({"Boltz2-cueq": "P", "LMI4Boltz": "d", "BioIR-Boltz2": "*", "BioIR-Boltz2-graph": "8",
                   "OF3p2-cueq-ds": "<", "BioIR-OF3p2": "H"})
# MegaFold with random weights, an arm of Tier 2 since 2026-10-07, keeps MegaFold's colour and the marker of MegaFold's
# configuration B in the profiling notes.
ARM_MARKER.update({"MegaFold-random": "X"})
# The programs of part 4 of the benchmark, the ported models against their references, added 2026-10-13. A port is
# StreamFold's code with its model's released weights, so it keeps StreamFold's colours through the programs
# "StreamFold store" and "StreamFold recompute": store mode circles, recompute mode triangles. Native OpenDDE, the
# reference of the OpenDDE port, takes magenta, which no program and no phase holds. The BioIR references keep their
# purple and their markers above.
PALETTE.update({"magenta": "#E7298A"})
PROGRAM.update({"native OpenDDE": PALETTE["magenta"]})
ARM_MARKER.update({"Boltz2-S": "o", "Boltz2-S-recompute": "^", "OF3p2-S": "o", "OF3p2-S-recompute": "^",
                   "OpenDDE-S": "o", "OpenDDE-S-recompute": "^", "OpenDDE-cueq": ">"})
# The native programs of the port accuracy test (the archived gate 07-port-accuracy.md), added 2026-10-16. They ran
# with their own kernels and precisions, not the settings of the Tier 2 arms above, so each takes a key of its own.
# Each keeps its program's shape: native Boltz-2 the plus, native OpenFold3 the left triangle and native OpenDDE the
# right triangle. The port takes the key of its store mode above.
ARM_MARKER.update({"Boltz2-native-accuracy": "P", "OF3p2-native-accuracy": "<", "OpenDDE-native-accuracy": ">"})
# The arms of the speed test of store mode (S8 of the gap gate, the archived 07-gap-rows.md), added 2026-10-16. Each is
# store mode with one setting changed, so each keeps store mode's blue and takes a marker of its own. Every filled
# marker of matplotlib already names a configuration above, so these are filled stars, as (points, 1 for a star,
# angle) tuples: six points without the fused kernels, four points upright without the CUDA graph, and for the bands
# four points turned 45 degrees (64 rows), eight points (256 rows) and five points upside down (512 rows). No arm takes
# a three-point star, which would read as a triangle, recompute mode's marker.
ARM_MARKER.update({"S-torch-kernels": (6, 1, 0), "S-no-graph": (4, 1, 0), "S-band64": (4, 1, 45),
                   "S-band256": (8, 1, 0), "S-band512": (5, 1, 180)})
# The PyTorch kit of Anthropic's AF3 kits, added 2026-10-19 (decision 284). The multi-GPU figures draw it, and the
# figures of the kit gate (10-anthropic-kits.md) keep its colour. It is a comparator, so it takes a warm vermilion,
# which no program and no phase holds. Official AF3's red and LMI4Boltz's orange are its nearest colours.
PALETTE.update({"vermilion": "#E6550D"})
PROGRAM.update({"PyTorch kit": PALETTE["vermilion"]})
# The two memory pull requests of OpenFold3 and its release 0.5.0, the arms of gate 136 (09-openfold3-memory-pull-
# requests.md), added 2026-10-20. Native OpenFold3 0.5.0 is native OpenFold3 at a later release, so it keeps the olive of
# native OpenFold3. Each pull request changes native OpenFold3, so each takes a shade of that olive: PR #318 a dark one
# and PR #321 a light one, as BioIR Boltz-2's graph takes a lighter purple. No program and no phase holds either shade.
# Every filled marker of matplotlib already names a configuration, so each arm takes a regular polygon of its own, as
# (sides, 0, angle): PR #318 a heptagon, PR #321 a pentagon upside down, and native 0.5.0 a pentagon that points left,
# like native OpenFold3's left triangle.
PALETTE.update({"olive_dark": "#5F5F11", "olive_light": "#C9C97A"})
PROGRAM.update({"OpenFold3 PR #318": PALETTE["olive_dark"], "OpenFold3 PR #321": PALETTE["olive_light"]})
ARM_MARKER.update({"OF3p2-pr318": (7, 0, 0), "OF3ob-pr321": (5, 0, 180), "OF3ob-cueq": (5, 0, 90)})
# The JAX kit of Anthropic's AF3 kits, added 2026-10-20 for the figures of the kit gate (10-anthropic-kits.md). It is a
# comparator like the PyTorch kit, so it takes Okabe-Ito's reddish purple, which no program and no phase holds. The
# kits' modes share their kit's colour, and a bar's label names the mode.
PALETTE.update({"reddish_purple": "#CC79A7"})
PROGRAM.update({"JAX kit": PALETTE["reddish_purple"]})
# The ports' whole-run offload (gate 11, added 2026-10-19). Each port's offload arms take AF3's markers and colours
# (PROGRAM's green_4 offload): store mode with the offload in every phase a circle, recompute mode with the offload a
# triangle, and store mode with the offload after the trunk a hexagon. OpenDDE's pair:diffusion+confidence keeps its
# structural pair in host memory too (tools/tier2_reference/ports.py, AFTER_TRUNK).
for _port in ("Boltz2", "OF3p2", "OpenDDE"):
    ARM_MARKER.update({
        f"{_port}-S-offload-pair-trunk-diffusion-confidence": "o",
        f"{_port}-S-recompute-offload-pair-trunk-diffusion-confidence": "^",
        f"{_port}-S-offload-pair-diffusion-confidence": "h",
    })
# The two kits in the main figures of the comparison (decision D3 of the works plan), added 2026-10-20: the kits' "big"
# mode in the memory and length figures and their default "fast" mode in the figures at 2048 tokens and of time. Each
# kit keeps its colour, and each mode takes a filled star that no other configuration holds, as (points, 1, angle):
# the JAX kit seven points and the PyTorch kit nine, upright for "fast" and upside down for "big".
ARM_MARKER.update({"jax_fast": (7, 1, 0), "jax_big": (7, 1, 180), "torch_fast": (9, 1, 0), "torch_big": (9, 1, 180)})
# Recompute mode with the whole-run offload and prefetch off (--prefetch 0), added 2026-10-21 for the prefetch
# demo of StreamFold's time note. It is recompute mode with the offload with one setting changed, so it keeps that
# configuration's green_4 and takes a marker of its own, as the arms of the speed test of store mode do: a filled star
# of eight points turned 22.5 degrees, so its points sit between those of S-band256. The kits hold the seven points.
ARM_MARKER.update({"S-recompute-offload-pair-trunk-diffusion-confidence-prefetch0": (8, 1, 22.5)})
# Store mode with the whole-run offload of every phase and the pair logits of the diffusion phase in host memory
# (logits:diffusion), added 2026-10-28 for StreamFold's length and time notes. It is store mode with the offload with one
# setting changed, so it keeps that configuration's green_4 and takes a marker of its own, as the arms of the speed test
# of store mode do: a filled star of ten points, which no other configuration holds.
ARM_MARKER.update({"S-offload-pair-trunk-diffusion-confidence-logits-diffusion": (10, 1, 0)})
# The two long searches of gate 23, added 2026-10-29 for StreamFold's length note. Each is an offload configuration
# with settings changed, so each keeps the offload's green_4 and takes a filled star that no other configuration holds:
# store mode with the host logits and steps 1 to 4 of the offload twelve points, and recompute mode with the offload
# and the BF16 cache eleven points. The second key adds the cache to the ID of recompute mode with the offload.
ARM_MARKER.update({"S-offload-pair-trunk-diffusion-confidence-logits-diffusion-chainnone": (12, 1, 0),
                   "S-recompute-offload-pair-trunk-diffusion-confidence-bf16": (11, 1, 0)})
# The programs of StreamFold's offload configurations in the words of the host memory plan
# (note/6-archive/27-host-memory-plan.md), added 2026-10-30. Each takes the colour of its old name.
PROGRAM.update({
    "StreamFold store, pair in host memory in the diffusion phase": PROGRAM["StreamFold store, diffusion offload"],
    "StreamFold recompute, pair in host memory in the diffusion phase":
        PROGRAM["StreamFold recompute, diffusion offload"],
    "StreamFold store, pair in host memory in the diffusion and confidence phases":
        PROGRAM["StreamFold store, whole-run offload after the trunk"],
    "StreamFold store, pair in host memory in the trunk, diffusion and confidence phases":
        PROGRAM["StreamFold store, whole-run offload"],
    "StreamFold recompute, pair in host memory in the trunk, diffusion and confidence phases":
        PROGRAM["StreamFold recompute, whole-run offload"],
})
# The tile schedule's two whole-run configurations (gate 25), added 2026-11-07 for StreamFold's memory, length and time
# notes. Both are store mode with the pair in host memory in every phase and settings changed, so both keep the
# offload's green_4. The stars of 10 to 12 points are taken, from 13 points a star reads as a circle, and the two
# configurations stand side by side on the bars of fig-time-tile-schedule. So the control, which holds every lever but
# the tile schedule, takes a six-point star turned 30 degrees, and the end state, which adds the tile schedule
# (operand:trunk+confidence), a pentagon that points right. No other configuration holds either marker.
ARM_MARKER.update({
    "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk-template-sum-trunk-chainnone": (6, 1, 30),
    "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk-operand-trunk-confidence-template-sum-trunk-chainnone":
        (5, 0, 270),
})
