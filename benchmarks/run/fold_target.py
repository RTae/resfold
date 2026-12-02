"""Fold one featurized AF3 target at DeepMind's inference settings.

The fold uses official precision, fused kernels and a CUDA graph for the denoiser.
A seeded device generator draws the MSA shuffles, then the sampler noise.
Buckets above 5120 pad to a multiple of 128; noise and saved outputs retain the input bucket.
Recompute bands promise store-mode bits only with the Triton contraction and aligned buckets.
The output record, status and arrays retain the official post-processing contract.

See README.md for preparation, mode selection, allocator settings and failure classes.
"""

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

# Set the allocator before torch loads.
if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse
import datetime as dt
import json
import time
import traceback
from pathlib import Path

import attention_kernel
import torch
from gate_status import (
    EXIT_MEMORY,
    EXIT_NONFINITE,
    GIB,
    ceiling_rules,
    classify,
    commit,
    gib_or_none,
    refuse,
    write_status,
)
from official_model import load_batch, output_arrays, padded_batch, refuse_old_variables, save_outputs

from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params, templates
from src.models.af3.features import ATOM_LAYOUTS, batch_from_arrays
from src.models.af3.model import Model
from src.models.af3.modes import ModeError, add_mode_arguments, auto_table, mode_request, resolve_on_device
from src.models.af3.residency import (
    residency_from_offload,
    run_keywords,
    template_output_in_bands,
    with_decision,
)
from src.runtime.allocator import allocator_in_effect
from src.runtime.modes import device_memory_gib
from src.runtime.policy import FastPolicy


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a whole number of 1 or more")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description="Fold one featurised target with StreamFold at DeepMind's "
                                     "inference settings: 11 trunk passes, 5 samples, 200 steps.")
    parser.add_argument("--batch", required=True, help="a *_batch.pkl.zst of prep_target.py featurise")
    parser.add_argument("--weights", default=os.environ.get("STREAMFOLD_AF3_WEIGHTS"),
                        help="af3.bin.zst (default: $STREAMFOLD_AF3_WEIGHTS)")
    parser.add_argument("--out", required=True, help="the output .npz")
    parser.add_argument("--seed", type=int, help="the generator seed (default: the batch's featuriser seed)")
    parser.add_argument("--samples", type=positive_int, default=5,
                        help="diffusion samples (default: DeepMind's 5). --mode auto needs a memory table for the count")
    parser.add_argument("--recycles", type=positive_int, default=10,
                        help="recycles, one less than the trunk passes (default: DeepMind's 10, 11 trunk passes)")
    parser.add_argument("--steps", type=positive_int, default=200, help="diffusion steps (default: DeepMind's 200)")
    add_mode_arguments(parser, default="auto")
    parser.add_argument("--trimul-contraction", choices=("cublas", "triton"), default="triton",
                        help="triton sums in one order for every band, so its bands give the bits of one band")
    parser.add_argument("--exact-bucket", action="store_true",
                        help="run a bucket above 5120 at its own size, without the padding to a multiple of 128")
    parser.add_argument("--atom-layout", choices=ATOM_LAYOUTS, default=ATOM_LAYOUTS[0],
                        help="the flat atom list of the atom modules: padded, 24 slots per token as official AF3, "
                        "or packed, the real atoms")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    request = mode_request(args, parser)
    try:
        refuse_old_variables(os.environ)   # before CUDA starts: an old variable exits 2
        residency = residency_from_offload(request.offload)   # the list and its settings (src/models/af3/residency.py)
    except ValueError as exc:
        parser.error(str(exc))
    template_bands = template_output_in_bands(residency)   # without the template phase the whole product runs: None
    if template_bands is not None:   # --template-output: the template functions read the switch when they run
        templates.TEMPLATE_OUTPUT_IN_BANDS = template_bands
    # Every record names the list and its settings, as official_model.py's status does: the depth, 1 without
    # --prefetch, the template output product in effect, and the launch of triangle attention on FastPolicy()'s Triton.
    offload_fields = {"offload": request.offload.text, "chain": request.offload.chain,
                      "sampler_bands": request.offload.sampler_bands, "prefetch_depth": residency.copy.prefetch_depth,
                      "template_output_in_bands": template_bands, **attention_kernel.in_effect(),
                      "atom_layout": args.atom_layout}
    allocator = allocator_in_effect()
    if not args.weights:
        raise SystemExit("give --weights or set STREAMFOLD_AF3_WEIGHTS; the gate needs the released weights")
    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"no weights file {weights}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: fold_target.py runs on a GPU only")
    rules = ceiling_rules()
    out = Path(args.out)
    status_path = out.with_suffix(".status.json")
    for path in (out, out.with_suffix(".json"), status_path):
        if path.exists():
            raise SystemExit(f"{path} exists; remove this seed's files to fold it again")

    config = OfficialAF3Config()
    # The flags default to DeepMind's inference settings (run_alphafold.py --num_recycles 10,
    # --num_diffusion_samples 5; diffusion_head.py:124-127, 200 steps). The config holds the same values
    # (models/af3/config.py:49-51).
    recycles, samples, steps = args.recycles, args.samples, args.steps
    defaults = tuple(parser.get_default(name) for name in ("recycles", "samples", "steps"))
    if (config.num_recycles, config.num_samples, config.diffusion_steps) != defaults:
        raise SystemExit("OfficialAF3Config no longer holds DeepMind's defaults of 10 recycles, 5 samples, "
                         "200 steps")
    # The settings that the memory tables must cover (memory_model.json "protocol"). This script always runs
    # them: FastPolicy's bands of 128 rows, the official precision, the CUDA graph, and the cache release of
    # sample_diffusion's default (diffusion.py:1006).
    run_protocol = dict(kernels="triton", precision="official", band_rows=FastPolicy().band_rows, cuda_graph=True,
                        release_cache=True)
    if request.requested == "auto":
        try:
            # before the weights load
            auto_table(samples, allocator=allocator, gpu=torch.cuda.get_device_name(), protocol=run_protocol)
        except ModeError as exc:
            refuse(status_path, str(exc), mode_requested="auto", allocator=allocator, **offload_fields)
    torch.set_float32_matmul_precision("high")

    payload = load_batch(args.batch)
    seed = payload.get("seed") if args.seed is None else args.seed
    if seed is None:
        raise SystemExit(f"{args.batch} records no seed; pass --seed")
    if payload.get("seed") is not None and seed != payload["seed"]:
        print(f"WARNING: generator seed {seed} differs from the featuriser seed {payload['seed']}")

    stage = "setup"
    mode_fields = {"mode_requested": request.requested}
    bucket_run = None
    try:
        arrays, bucket, bucket_run, draws = padded_batch(payload["batch"], args.exact_bucket)
        batch = batch_from_arrays(arrays, device="cuda")
        del arrays
        params = load_official_params(str(weights)).to(device="cuda")
        num_tokens = int(payload.get("num_tokens", int(batch["seq_length"])))
        # The mode is decided now: the weights and the batch are on the GPU, and nothing else is.
        try:
            decision = resolve_on_device(request, bucket_run, samples, allocator=allocator, protocol=run_protocol,
                                         trimul_contraction=args.trimul_contraction)
        except ModeError as exc:
            refuse(status_path, str(exc), mode_requested=request.requested, allocator=allocator, **offload_fields)
        mode_fields = decision.record()
        residency = with_decision(residency, decision)   # a rung of auto may take the diffusion offload
        trimul_band_rows, mode_sampling, diffusion_cache = run_keywords(decision, request, residency)
        policy = PrecisionPolicy("official")
        fast_policy = FastPolicy(trimul_band_rows=trimul_band_rows, trimul_contraction=args.trimul_contraction)
        model = Model(params, config, policy, fast_policy=fast_policy, residency=residency,
                      atom_layout=args.atom_layout)
        try:   # the forward cuts its own set: this check refuses a batch before the clock starts
            model.atom_gathers(batch)
        except ValueError as exc:
            refuse(status_path, str(exc), mode_requested=request.requested, allocator=allocator, **offload_fields)
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        sampling = {"num_steps": steps, "num_samples": samples, "batch_samples": True, "cuda_graph": True,
                    **mode_sampling, **draws}
        print(f"gpu {torch.cuda.get_device_name()}  commit {commit()}  target {payload.get('name')}  "
              f"seed {seed}  tokens {num_tokens}  bucket {bucket}  run bucket {bucket_run}  msa rows {batch['msa'].shape[0]}  "
              f"recycles {recycles}  samples {samples}  steps {steps}  offload {request.offload.text}  "
              f"chain {request.offload.chain}  sampler_bands {request.offload.sampler_bands}  "
              f"diffusion_cache {diffusion_cache}  prefetch_depth {offload_fields['prefetch_depth']}  "
              f"template_output_in_bands {template_bands}  allocator {allocator}")
        print(decision.summary())

        stage = "forward"
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad(), OffloadEvents(residency.pinned("pair", "trunk")) as events:   # SF_OFFLOAD_EVENTS
            output = model(batch, num_recycles=recycles, generator=generator, sampling=sampling)
        torch.cuda.synchronize()
        after = device_memory_gib()  # right after the forward: how much non-PyTorch memory grew since the decision
    except Exception as exc:
        # The frames of the failed call still hold their tensors, so the counters show the failure.
        failure_class, line = classify(exc, rules)
        memory = failure_class in rules.MEMORY_CLASSES
        write_status(status_path, status="oom" if memory else "error", failure_class=failure_class,
                     stage=stage, first_error_line=line,
                     allocated_peak_gib=gib_or_none(torch.cuda.max_memory_allocated),
                     reserved_peak_gib=gib_or_none(torch.cuda.max_memory_reserved), allocator=allocator,
                     **offload_fields, run_bucket=bucket_run,
                     diffusion_cache=diffusion_cache if stage == "forward" else request.diffusion_cache, **mode_fields)
        if not memory:
            raise  # an unclassified crash exits 1 with its traceback
        traceback.print_exc()
        print(f"FAILED: {failure_class} in the {stage} stage: {line}\nstatus {status_path}")
        raise SystemExit(EXIT_MEMORY) from None
    seconds = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / GIB
    peak_reserved = torch.cuda.max_memory_reserved() / GIB

    positions = output["diffusion_samples"]["atom_positions"]
    finite = bool(torch.isfinite(positions).all())
    save_outputs(out, output_arrays(output, bucket_run, bucket, params.identifier))   # official_model.py
    stat = weights.stat()
    record = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "commit": commit(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "batch": str(Path(args.batch).resolve()),
        "weights": str(weights.resolve()), "weights_bytes": stat.st_size,
        "weights_mtime_utc": dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc).isoformat(),
        "model_identifier": (params.identifier or b"").decode(errors="replace"),
        "fold_input_sha256": payload.get("fold_input_sha256"), "af3_revision": payload.get("af3_revision"),
        "features_sha256": payload.get("features_sha256"),
        "name": payload.get("name"), "seed": int(seed), "featuriser_seed": payload.get("seed"),
        "tokens": num_tokens, "bucket": bucket, "run_bucket": bucket_run, "recycles": recycles, "trunk_passes": recycles + 1,
        "samples": samples, "steps": steps, "precision": "official", "fast_policy": repr(fast_policy),
        **mode_fields, "lean": not mode_sampling["cache_pair_logits"], "diffusion_cache": diffusion_cache,
        "cache_pair_logits": mode_sampling["cache_pair_logits"], "offload_pair": mode_sampling["offload_pair"],
        **offload_fields,
        "float32_matmul_precision": "high", "batch_samples": True, "cuda_graph": True, "allocator": allocator,
        "seconds": seconds, "peak_allocated_gib": peak_alloc, "peak_reserved_gib": peak_reserved,
        "positions_finite": finite, "device_total_gib": after["total_gib"],
        "device_free_after_gib": after["free_gib"], "nontorch_gib": after["nontorch_gib"],
        "ranking_confidence": [float(x) for x in output["ranking_confidence"]],
        "ptm": [float(x) for x in output["ptm"]], "iptm": [float(x) for x in output["iptm"]],
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"forward {seconds:.1f} s  peak allocated {peak_alloc:.4f} GiB  peak reserved {peak_reserved:.4f} GiB  "
          f"positions finite {finite}")
    print("ranking confidence per sample:", " ".join(f"{x:.4f}" for x in record["ranking_confidence"]))
    print(f"wrote {out}")
    # The status file comes last, so a seed counts as done only when every file above exists.
    write_status(status_path, status="fit" if finite else "error", failure_class=None if finite else "other",
                 stage="forward", first_error_line=None if finite else "non-finite atom positions",
                 allocated_peak_gib=peak_alloc, reserved_peak_gib=peak_reserved, coords_finite=finite,
                 seconds=seconds, device_total_gib=after["total_gib"], device_free_after_gib=after["free_gib"],
                 nontorch_gib=after["nontorch_gib"], allocator=allocator, **offload_fields,
                 run_bucket=bucket_run, diffusion_cache=diffusion_cache, **mode_fields, **events)
    if not finite:
        raise SystemExit(EXIT_NONFINITE)


class OffloadEvents:
    """Record copy and wait events for the bit check in benchmarks/accuracy/bits.sh.

    With SF_OFFLOAD_EVENTS=1 and the pair offloaded in the trunk, install the existing event recorder.
    The returned fields hold its summary after the fold. No phase is named, so records use phase ``none``.
    """

    def __init__(self, trunk, environ=os.environ):
        from official_model import switch_on

        self.on = switch_on(environ, "SF_OFFLOAD_EVENTS")
        self.fields = dict(offload_events_on=False) if self.on else {}
        self.trunk, self.recorder, self.previous = trunk, None, None

    def __enter__(self):
        if self.on and self.trunk:
            from src.runtime.offload_events import Recorder, set_recorder

            self.recorder = Recorder()
            self.previous = set_recorder(self.recorder)
        return self.fields

    def __exit__(self, kind, value, trace):
        if self.recorder is None:
            return False
        from src.runtime.offload_events import set_recorder

        try:
            if kind is None:
                torch.cuda.synchronize()     # every event has completed before the summary reads it
                self.fields.update(offload_events_on=True, offload_events=self.recorder.summary())
        finally:
            set_recorder(self.previous)
        return False


if __name__ == "__main__":
    main()
