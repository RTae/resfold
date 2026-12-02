"""Run fold_target with pass counting and optional update, margin and attention-input records.

Every fold draws the control's full MSA noise before selecting its passes, preserving sampler state.
The driver checks that state and the trunk's finiteness without changing fold_target's output contract.
Records read the trunk grid without modifying it and use independent CPU generators for row selection.

See README.md for the record options and the supported pass counts.
"""

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    # Set the allocator before torch loads.
    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from benchmarks.run.update_margin_probe import (  # noqa: E402
    DUMP_LAYERS,
    DUMP_PASSES,
    RECORDS,
    RecordProbe,
    RecordStack,
    write_record,
)
from src.models.af3 import OfficialAF3Config  # noqa: E402
from src.models.af3.model import gumbel_noise  # noqa: E402

__all__ = ["FOUR_PASSES", "FULL_PASSES", "main", "record_model_class"]

FULL_PASSES = OfficialAF3Config().num_recycles + 1  # DeepMind's 10 recycles, so 11 passes
FOUR_PASSES = 4
PASS_COUNTS = (FULL_PASSES, FOUR_PASSES)


def _fold_target():
    """``benchmarks/run/fold_target.py``, which imports its siblings by their own names."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import fold_target

    return fold_target


def state_digest(generator):
    return hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()


def record_model_class(base, settings):
    """A subclass of the model class ``base`` whose call draws the 11 rows of noise, counts the passes, checks the
    draws and writes the record. ``settings`` holds ``records``, ``folder``, ``name``, ``target``, ``meta`` and the
    probe's keywords in ``probe``."""

    class RecordModel(base):
        record_settings = settings

        def __call__(self, batch, *, num_recycles=None, msa_permutations=None, msa_gumbel=None, generator=None,
                     **kwargs):
            if msa_permutations is not None or msa_gumbel is not None:
                raise ValueError("the record driver draws the MSA noise itself")
            if generator is None:
                raise ValueError("the record driver draws from the fold's generator, and none was given")
            full = self.config.num_recycles + 1
            passes = full if num_recycles is None else num_recycles + 1
            counts = (full, FOUR_PASSES)
            if passes not in counts:
                raise ValueError(f"{passes} trunk passes; the gate folds {counts[0]} or {counts[1]}")
            records = tuple(settings.get("records", ()))
            if records and passes != full:
                raise ValueError(f"the records run on the control's {full} passes, not on {passes}")
            msa_mask = batch["msa_mask"]
            # The control's draw, as msa_pass_permutations makes it (src/models/af3/model.py:107)
            noise = gumbel_noise((full, msa_mask.shape[0]), generator=generator, device=msa_mask.device)
            drawn = generator.get_state().clone()
            twin = torch.Generator(device=generator.device).manual_seed(generator.initial_seed())
            gumbel_noise((full, msa_mask.shape[0]), generator=twin, device=msa_mask.device)
            probe = None
            if records:
                if self.trunk_ops.offload_whole_trunk:
                    raise ValueError("the records read the grid on the GPU; run them without the trunk's offload")
                seq_mask = batch["seq_mask"]
                probe = RecordProbe(name=settings["target"], tokens=int(seq_mask.sum()), bucket=seq_mask.shape[0],
                                    policy=self.fast_policy, records=records, passes=full,
                                    **settings.get("probe", {}))
            production = self.trunk_ops
            stack = RecordStack(self.fast_policy, production.pairformer_stack, probe)
            draws = dict(noise_rows=full, rows_used=passes, msa_rows=int(msa_mask.shape[0]),
                         seed=int(generator.initial_seed()), state_after_draw=state_digest(generator),
                         fresh_after_draw=state_digest(twin))
            checks = dict(fresh_generator_matches=torch.equal(twin.get_state(), drawn))

            def run_trunk(*args, **kw):
                out = type(self).run_trunk(self, *args, **kw)
                draws["state_after_trunk"] = state_digest(generator)
                checks["passes"] = stack.passes == passes
                checks["state_after_trunk_matches"] = torch.equal(generator.get_state(), drawn)
                checks["trunk_finite"] = bool(torch.isfinite(out["pair"]).all()) and bool(
                    torch.isfinite(out["single"]).all())
                if not checks["passes"]:
                    raise RuntimeError(f"the trunk ran {stack.passes} passes, not {passes} (stop rule 3)")
                if not (checks["fresh_generator_matches"] and checks["state_after_trunk_matches"]):
                    raise RuntimeError("the generator's state after the trunk differs from the control's (stop rule 3)")
                if not checks["trunk_finite"]:
                    raise RuntimeError("a non-finite value in the trunk's pair or single (stop rule 3)")
                return out

            self.trunk_ops = dataclasses.replace(production, pairformer_stack=stack)
            self.run_trunk = run_trunk
            try:
                output = super().__call__(batch, num_recycles=passes - 1, msa_gumbel=noise[:passes],
                                          generator=generator, **kwargs)
            finally:
                self.trunk_ops = production
                del self.run_trunk
            meta = dict(settings.get("meta", {}), name=settings["name"], complex=settings["target"], passes=passes,
                        full_passes=full, records=list(records), draws=draws, checks=checks,
                        tokens=int(batch["seq_mask"].sum()), bucket=int(batch["seq_mask"].shape[0]))
            arrays = {}
            if probe is not None:
                meta.update(probe.settings())
                arrays = probe.arrays()
            if settings.get("folder"):
                write_record(settings["folder"], settings["name"], meta, arrays)
            return output

    return RecordModel


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False,
                                     epilog="Every other option goes to benchmarks/run/fold_target.py.")
    parser.add_argument("--record-dir", required=True, help="the folder of the record files, outside raw/")
    parser.add_argument("--record-name", required=True, help="the stem of the record files, such as L1_seed-1_control")
    parser.add_argument("--record-target", required=True, help="the target, which seeds the sampled rows")
    parser.add_argument("--records", default="none",
                        help="none (the default) or a comma list of update, margins and dump")
    parser.add_argument("--dump-passes", default=",".join(map(str, DUMP_PASSES)),
                        help="the dump's trunk passes, from 1, as a comma list")
    parser.add_argument("--dump-layers", default=",".join(map(str, DUMP_LAYERS)),
                        help="the dump's pairformer layers, from 0, as a comma list")
    return parser


def parse_records(text):
    if text == "none":
        return ()
    names = tuple(text.split(","))
    if not names or any(name not in RECORDS for name in names) or len(set(names)) != len(names):
        raise ValueError(f"--records {text!r}: give none or a comma list of {', '.join(RECORDS)}")
    return names


def parse_indices(text, option, low, high):
    """A comma list of distinct whole numbers in ``[low, high]``, in increasing order."""
    try:
        values = tuple(int(x) for x in text.split(","))
    except ValueError:
        values = ()
    if not values or any(not low <= v <= high for v in values) or list(values) != sorted(set(values)):
        raise ValueError(f"{option} {text!r}: give distinct whole numbers from {low} to {high}, in increasing order")
    return values


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args, rest = parser.parse_known_args(argv)
    try:
        records = parse_records(args.records)
        probe = {}
        if "dump" in records:
            probe = dict(dump_passes=parse_indices(args.dump_passes, "--dump-passes", 1, FULL_PASSES),
                         dump_layers=parse_indices(args.dump_layers, "--dump-layers", 0,
                                                   OfficialAF3Config().pairformer_layers - 1))
    except ValueError as exc:
        parser.error(str(exc))
    fold_target = _fold_target()
    fold_args = fold_target.build_parser().parse_args(rest)  # a bad option of fold_target.py exits 2 here
    passes = fold_args.recycles + 1
    if passes not in PASS_COUNTS:
        parser.error(f"--recycles {fold_args.recycles} gives {passes} passes; the gate folds {FULL_PASSES} or "
                     f"{FOUR_PASSES} (--recycles {FULL_PASSES - 1} or {FOUR_PASSES - 1})")
    if records and passes != FULL_PASSES:
        parser.error(f"--records runs on the control's {FULL_PASSES} passes only")
    meta = dict(commit=fold_target.commit(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                restart=int(os.environ.get("SLURM_RESTART_COUNT") or 0), card_bus=os.environ.get("SF_CARD_BUS"),
                node=os.environ.get("SLURMD_NODENAME"), torch=torch.__version__, batch=fold_args.batch,
                out=fold_args.out, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    settings = dict(records=records, folder=args.record_dir, name=args.record_name, target=args.record_target,
                    meta=meta, probe=probe)
    fold_target.Model = record_model_class(fold_target.Model, settings)
    sys.argv = [fold_target.__file__, *rest]
    return fold_target.main()


if __name__ == "__main__":
    sys.exit(main())
