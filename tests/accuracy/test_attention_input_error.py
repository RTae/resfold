"""CPU tests of ``benchmarks/accuracy/attention_input_error.py``: its E4M3 and E5M2 codes against torch's casts, the
max-anchored codes' exact group maximum and code count, the INT4 code of q and k against a loop over its blocks, the
masked keys outside every group's range, the hook on P's rounding against the reader's M2, the rules' counts on
planted rows, the rows of a tiny synthetic record, a run of chosen arms, and the refusal of a run whose code git does
not hold."""

import os
import subprocess

import numpy as np
import pytest
import torch

from benchmarks.accuracy import attention_input_error as aie
from benchmarks.accuracy import attention_inputs_verdict as aiv
from benchmarks.accuracy.operation_error import per_vector_errors
from benchmarks.run.update_margin_probe import NODES, bf16_bits, write_record


@pytest.mark.parametrize("fmt, dtype", [("e4m3", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)])
def test_the_fp8_codes_round_as_torchs_casts(fmt, dtype):
    """Every finite value of the format, each tie between neighbours and the points a quarter from each, both signs:
    ties to even, the subnormals, the values just below a power of 2 and the largest value."""
    grid = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(dtype).double()
    grid = grid[torch.isfinite(grid) & (grid >= 0)].unique()
    lo, hi = grid[:-1], grid[1:]
    x = torch.cat([grid, (lo + hi) / 2, lo + (hi - lo) / 4, lo + 3 * (hi - lo) / 4]).float()
    x = torch.cat([x, -x])
    assert torch.equal(aie.FP8[fmt][0](x), x.to(dtype).float())


def bf16_values(*shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return (3 * torch.randn(*shape, generator=gen)).to(torch.bfloat16).float()


@pytest.mark.parametrize("encode, codes, keys", [(aie.int8_max_anchored, 256, 32), (aie.int4_max_anchored, 16, 8),
                                                 (aie.int4_max_anchored, 16, 32)], ids=["int8 1x32", "int4 1x8",
                                                                                         "int4 1x32"])
def test_the_max_anchored_code_keeps_each_group_maximum_exactly(encode, codes, keys):
    """70 keys make full groups and a short one. Code 0 is the group's valid maximum, the step covers the group, so
    no valid value lies more than half a step from its code, and a group's valid keys take at most ``codes`` values."""
    x = bf16_values(2, 5, 70)
    valid = torch.ones(70, dtype=torch.bool)
    valid[[3, 40, 69]] = False
    got = encode(x, 1, keys, valid_k=valid)
    for k0 in range(0, 70, keys):
        group = [k for k in range(k0, min(k0 + keys, 70)) if valid[k]]
        part, coded = x[..., group], got[..., group]
        hi, at = part.max(-1)
        assert torch.equal(coded.gather(-1, at[..., None])[..., 0], hi)
        span = (hi - part.min(-1).values)[..., None]
        assert bool(((coded - part).abs() <= 0.51 * span / (codes - 1) * (1 + 2.0 ** -6)).all())
        assert max(len(row.unique()) for row in coded.reshape(-1, len(group))) <= codes


ENCODERS = {
    "min-anchored, directed": lambda x, valid: aie.int8_min_anchored(x, 1, 32, "directed", valid_k=valid),
    "min-anchored, fp32 pair": lambda x, valid: aie.int8_min_anchored(x, 1, 32, "fp32", valid_k=valid),
    "max-anchored": lambda x, valid: aie.int8_max_anchored(x, 1, 32, valid_k=valid),
    "int4 max-anchored 1x8": lambda x, valid: aie.int4_max_anchored(x, 1, 8, valid_k=valid),
    "k8 tokens": lambda x, valid: aie.token_blocks(x.permute(0, 2, 1)[None], 64, "int8", valid_t=valid)[0].permute(
        0, 2, 1),
}


@pytest.mark.parametrize("encode", ENCODERS.values(), ids=ENCODERS.keys())
def test_a_masked_key_stays_out_of_every_group_range(encode):
    """A masked key at plus or minus 9984 in each group, the short one too, leaves every valid key's code as it was.
    The tokens' code reads the last axis as tokens, in blocks of 64."""
    x = bf16_values(2, 5, 70, seed=1)
    masked = [5, 6, 40, 41, 66, 69]
    valid = torch.ones(70, dtype=torch.bool)
    valid[masked] = False
    planted = x.clone()
    planted[..., masked] = torch.tensor([9984.0, -9984.0] * 3)
    assert torch.equal(encode(planted, valid)[..., valid], encode(x, valid)[..., valid])


@pytest.mark.parametrize("channels", [8, 32])
def test_the_int4_token_code_matches_a_scale_for_each_block_of_tokens_and_channels(channels):
    """150 tokens make two blocks of 64 and a short one, by 32 channels. Each block of 64 tokens by ``channels``
    channels takes codes -7 to 7 of one scale, its largest magnitude over 7, and its largest magnitude takes 7."""
    x = bf16_values(2, 2, 150, 32, seed=4)
    got = aie.token_blocks(x, 64, "int4", channels=channels)
    for t0 in range(0, 150, 64):
        for c0 in range(0, 32, channels):
            part = x[:, :, t0:t0 + 64, c0:c0 + channels]
            top = part.abs().amax(dim=(2, 3), keepdim=True)
            s = top / 7.0
            coded = got[:, :, t0:t0 + 64, c0:c0 + channels]
            assert torch.equal(coded, torch.clamp(torch.round(part / s), -7, 7) * s)
            assert all(len(block.unique()) <= 16 for block in coded.flatten(2).flatten(0, 1))
            assert torch.equal(coded.abs().amax(dim=(2, 3), keepdim=True), 7.0 * s)


def small_cell(seed=2, rows=2, heads=2, n=150, dims=8):
    """BF16 q, k, v and bias as float32, the last 10 keys masked, a bucket that leaves a part key tile."""
    q, k, v = (bf16_values(rows, heads, n, dims, seed=seed + i) for i in range(3))
    bias = bf16_values(heads, n, n, seed=seed + 3)
    keep = torch.ones(rows, n, dtype=torch.bool)
    keep[:, -10:] = False
    return q, k, v, bias, keep


def test_the_hook_on_p_keeps_the_readers_m2_bits_with_p_in_bf16():
    """600 keys and 4 heads: enough P values near a BF16 tie that a float32 FMA would change some bits of O."""
    q, k, v, bias, keep = small_cell(n=600, heads=4)
    scale = q.shape[-1] ** -0.5
    c = aiv._f32(scale * aiv.LOG2E)
    s = aiv.scores(torch.einsum("bhqd,bhkd->bhqk", q, k), aiv.staged_bias(bias, scale), keep, 128)
    kept = aiv.m2(s, v, c, 32)
    assert torch.equal(aie.m2_p(s, v, c, 32), kept)
    assert not torch.equal(aie.m2_p(s, v, c, 32, aie.p_e4m3), kept)  # the hook rounds P


def planted_rows():
    """Two cells. In cell A, the bias null's seeds read 1.0 and 1.6 at the worst vector, but 1.0 and 1.1 at the
    99.9th and 99th percentiles. In cell B every arm equals both nulls."""
    rows = []

    def add(cell, arm, worst, p999, median, inputs="", seed=""):
        rows.append(dict(target="T", node="starting", layer=23, arm=arm, inputs=inputs, seed=seed, worst=worst,
                         p999=p999, p99=p999, median=median, bytes_per_value="1.125", **{"pass": cell}))

    for cell in (10, 11):
        a = cell == 10
        add(cell, "null", 1.0, 1.0, 1.0, "bias", 0)
        add(cell, "null", 1.6 if a else 1.0, 1.1 if a else 1.0, 1.0, "bias", 1)
        for null in ("q+k", "bias+k", aie.EVERY_INPUT):
            add(cell, "null", 1.0, 1.0, 1.0, null, 0)
            add(cell, "null", 1.0, 1.0, 1.0, null, 1)
        # rule B, against a null of 1.05 at p99.9 in cell A: the worst vector does not decide, the median does, and
        # 1.36 lies over 1.25 times the seeds' mean but under 1.25 times their largest
        add(cell, "int8_max_anchored", 3.0 if a else 1.0, 1.3 if a else 1.0, 1.2 if a else 1.0)
        add(cell, "int8_r1", 1.0, 1.0, 1.26 if a else 1.0)
        add(cell, "int8_directed", 1.0, 1.36 if a else 1.0, 1.0)
        # rule 7: the bar of 10 holds, and both the worst vector and the median decide
        add(cell, "C-int8", 9.9 if a else 1.0, 1.0, 9.9 if a else 1.0)
        add(cell, "C-e4m3-row", 10.0 if a else 1.0, 1.0, 10.0 if a else 1.0)
        add(cell, "C-e4m3", 9.9 if a else 1.0, 1.0, 10.1 if a else 1.0)
        add(cell, "M-int8", 10.1 if a else 1.0, 1.0, 1.0)
        # a combined arm that meets rule 7 passes only when its bias code (int8_directed fails) meets rule B
        add(cell, "S6a", 1.0, 1.0, 1.0)
        add(cell, "S6a-max", 1.0, 1.0, 1.0)
    return rows


def test_the_rules_count_cells_against_the_mean_of_the_null_seeds():
    v = {d["id"]: d for d in aie.verdicts(planted_rows())}
    assert v["held out, null on bias"]["selected"] == "p999"
    assert v["held out, null on bias"]["counts"]["worst"][:2] == (1, 4)
    assert v["held out, null on q+k"]["selected"] == "worst"
    states = {key: (v[key]["passes"], v[key]["state"]) for key in v if key.startswith("rule")}
    assert states == {"rule B int8_max_anchored": (2, "pass"), "rule B int8_r1": (1, "fail"),
                      "rule B int8_directed": (1, "fail"), "rule 7 C-int8": (2, "pass"),
                      "rule 7 C-e4m3-row": (2, "pass"), "rule 7 C-e4m3": (1, "fail"), "rule 7 M-int8": (1, "fail"),
                      "rule 7 S6a": (2, "fail"), "rule 7 S6a-max": (2, "pass")}
    # the null on every input is a context frame: it counts cells and gives no verdict, as S6a's bias code fails
    context = {key: d for key, d in v.items() if key.startswith("context")}
    assert context["context S6a on q+k+v+bias"]["passes"] == 2 and len(context) == 6
    assert all("state" not in d for d in context.values())


def git(folder, *args):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   env=env, capture_output=True)


def test_git_names_each_source_that_it_does_not_hold(tmp_path):
    """A committed file, a committed file changed since, a new file and a file outside a checkout."""
    git(tmp_path, "init", "-q")
    for name in ("clean.py", "changed.py"):
        (tmp_path / name).write_text("x = 1\n")
    git(tmp_path, "add", "clean.py", "changed.py")
    git(tmp_path, "commit", "-q", "-m", "files")
    (tmp_path / "changed.py").write_text("x = 2\n")
    (tmp_path / "new.py").write_text("x = 3\n")
    assert sorted(aie.unclean_sources([tmp_path / n for n in ("clean.py", "changed.py", "new.py")])) == [
        "changed.py", "new.py"]
    assert aie.unclean_sources([tmp_path / "clean.py"]) == []
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / ".git").write_text("gitdir: /nowhere\n")  # no checkout here
    assert aie.unclean_sources([tmp_path / "outside" / "a.py"]) == [str(tmp_path / "outside" / "a.py")]


ROWS, HEADS, TOKENS, DIMS, PADDED = 2, 2, 160, 8, 10
SETTINGS = dict(chunk_queries=8, chunk_keys=32, margin_tile=128, running_max_keys=128, dump_mask_mode="where",
                slurm_job="99", commit="abc1234")


def fine(t, seed):
    """A float32 capture of the BF16 values ``t``: each value moved by less than 0.2 of its BF16 step, so that it
    rounds to ``t``'s bits and differs from nearly every value."""
    x = t.float()
    return x + 0.4 * (aie.bf16_noise(x, seed) - x)


def synthetic_record(folder, capture=None):
    """Passes 10 and 11 of layer 23 at the starting node hold a cell each, the other places none. ``capture(t,
    seed)`` gives the float32 capture of each input, the seed its own: 0 to 3 for q, k, v and the bias."""
    cells = (2, 2, len(NODES))
    arrays = {}
    for name, seed in (("q", 0), ("k", 1), ("v", 2), ("bias", 3)):
        shape = (HEADS, TOKENS, TOKENS) if name == "bias" else (ROWS, HEADS, TOKENS, DIMS)
        t = bf16_values(*shape, seed=seed).to(torch.bfloat16)
        arrays[name] = np.broadcast_to(bf16_bits(t), (*cells, *t.shape)).copy()
        if capture is not None:
            arrays[f"{name}_float32"] = np.broadcast_to(capture(t, seed).numpy(), (*cells, *t.shape)).copy()
    seq = np.ones(TOKENS, dtype=bool)
    seq[-PADDED:] = False
    present = np.zeros(cells, dtype=bool)
    present[:, 0, 0] = True
    arrays.update(passes=np.array([10, 11]), layers=np.array([23, 24]), present=present,
                  key_mask=np.broadcast_to(seq, (*cells, ROWS, TOKENS)).copy(), seq_mask=seq,
                  rows=np.arange(2 * ROWS).reshape(2, ROWS), rerun_max_abs_diff=np.zeros(cells))
    write_record(folder, "T_seed-1_control", dict(SETTINGS, complex="T", tokens=TOKENS - PADDED), {"dump": arrays})


def test_the_rows_hold_every_arm_and_null_seed_and_give_the_same_verdicts(tmp_path, capsys, monkeypatch):
    """A checkout that holds the code writes the rows. While git does not hold it, a run refuses and writes nothing,
    and ``--from-rows`` still reads."""
    synthetic_record(tmp_path / "records")
    out = tmp_path / "rows.csv"
    monkeypatch.setattr(aie, "unclean_sources", lambda: [])
    assert aie.main([str(tmp_path / "records"), "--rows", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    rows = aie.load_rows(out)
    for p in (10, 11):
        cell = [r for r in rows if r["pass"] == str(p)]
        assert sorted(r["arm"] for r in cell if r["arm"] != "null") == sorted(aie.ARMS)
        nulls = {}
        for r in cell:
            if r["arm"] == "null":
                nulls.setdefault(r["inputs"], set()).add(r["seed"])
        assert nulls == {null: set(range(count)) for null, count in aie.NULLS.items()}
        assert all(r["job"] == "99" and r["record_commit"] == "abc1234" and r["vectors"] == str(ROWS * (TOKENS - PADDED))
                   for r in cell)
    monkeypatch.setattr(aie, "unclean_sources", lambda: ["benchmarks/accuracy/attention_input_error.py"])
    assert aie.main(["--from-rows", str(out)]) == 0
    assert capsys.readouterr().out.splitlines() == printed[:-1]  # all but the run's own check line
    assert aie.main([str(tmp_path / "records"), "--rows", str(tmp_path / "again.csv")]) == 1
    assert not (tmp_path / "again.csv").exists()


def test_a_run_of_chosen_arms_reads_their_nulls_with_the_values_of_a_whole_run(tmp_path, capsys, monkeypatch):
    """The INT4 arms read ``kept`` and the nulls on the bias and on q and k, each row as a run of every arm reads it.
    While git does not hold the code, ``--unclean`` runs and says so."""
    synthetic_record(tmp_path / "records")
    monkeypatch.setattr(aie, "unclean_sources", lambda: [])
    assert aie.main([str(tmp_path / "records"), "--rows", str(tmp_path / "whole.csv")]) == 0
    monkeypatch.setattr(aie, "unclean_sources", lambda: ["benchmarks/accuracy/attention_input_error.py"])
    capsys.readouterr()
    assert aie.main([str(tmp_path / "records"), "--rows", str(tmp_path / "int4.csv"), "--unclean",
                     "--arms", "int4_*", "*-int4-*"]) == 0
    assert "UNCLEAN RUN" in capsys.readouterr().err
    chosen = aie.load_rows(tmp_path / "int4.csv")
    assert {r["arm"] for r in chosen} == {"kept", "null"} | {a for a in aie.ARMS if "int4" in a}
    assert {r["inputs"] for r in chosen if r["arm"] == "null"} == {"bias", "q+k"}
    whole = {(r["pass"], r["arm"], r["inputs"], r["seed"]): r for r in aie.load_rows(tmp_path / "whole.csv")}
    for r in chosen:
        w = whole[(r["pass"], r["arm"], r["inputs"], r["seed"])]
        assert all(r[stat] == w[stat] for stat in (*aie.STATS, "mean", "bytes_per_value"))
    assert {float(r["bytes_per_value"]) for r in chosen if r["arm"] == "int4_max_anchored_1x16"} == {0.5 + 4 / 16}


def test_the_float32_capture_reads_and_leaves_the_rows_of_the_stored_inputs_as_they_were(tmp_path):
    """A record without the capture gives no float32 tensor and rows on the stored inputs only. With it, the cells
    hold the capture, the rows on the stored inputs stay the same, and every arm, null seed and null's real error has
    a row on the true reference. The capture check finds no missed bits there, and one in a planted value."""
    synthetic_record(tmp_path / "old")
    synthetic_record(tmp_path / "new", capture=fine)
    old_cells = aiv.dump_cells(tmp_path / "old" / "T_seed-1_control_record.json")[1]
    new_cells = aiv.dump_cells(tmp_path / "new" / "T_seed-1_control_record.json")[1]
    assert not any(key.endswith("_float32") for cell in old_cells.values() for key in cell)
    for cell in new_cells.values():
        for seed, name in enumerate(aie.CAPTURED):
            assert torch.equal(cell[f"{name}_float32"], fine(cell[name], seed))
    arms = ["int8_max_anchored", "C-int8"]
    old, old_checks = aie.read_records(tmp_path / "old", arms=arms, emit=lambda line: None)
    new, new_checks = aie.read_records(tmp_path / "new", arms=arms, emit=lambda line: None)
    assert {r["reference"] for r in old} == {aie.FROZEN} and old_checks["capture"] == {}
    assert [r for r in new if r["reference"] == aie.FROZEN] == old
    true = [r for r in new if r["reference"] == aie.TRUE]
    assert sorted((r["arm"], r["inputs"], r["seed"]) for r in true if r["arm"] != aie.REAL) == sorted(
        (r["arm"], r["inputs"], r["seed"]) for r in old)
    assert sorted((r["pass"], r["inputs"]) for r in true if r["arm"] == aie.REAL) == [
        (p, null) for p in (10, 11) for null in ("bias", "q+k")]
    values = 3 * ROWS * HEADS * TOKENS * DIMS + HEADS * TOKENS * TOKENS
    assert all(v == values and m == 0 and f > 0.99 * values for v, m, f in new_checks["capture"].values())
    t = bf16_values(3, 5, seed=5).to(torch.bfloat16)
    planted = t.float()
    planted[1, 2] = planted[1, 2] + aie.bf16_ulp(planted[1, 2])
    assert aie.capture_counts(t.float(), t) == (15, 0, 0) and aie.capture_counts(planted, t) == (15, 1, 1)


@pytest.mark.parametrize("captured", ["upcast", "fine"])
def test_bf16s_real_error_is_kept_against_float32_attention_with_the_nulls_inputs_from_the_capture(captured):
    """The real error on each null's inputs, and kept on the true reference, equal kept's error against the reader's
    float32 attention on the inputs taken from the capture. A capture equal to the stored values leaves every row on
    the true reference as on the stored inputs."""
    q, k, v, bias, keep = small_cell()
    stored = dict(q=q, k=k, v=v, bias=bias)
    wide = {name: t if captured == "upcast" else fine(t, seed) for seed, (name, t) in enumerate(stored.items())}
    got, _ = aie.read_cell(*(t.to(torch.bfloat16) for t in stored.values()), keep, keep[0], chunk_keys=32,
                           key_tile=128, arms=["S6a-max", "C-int8"], wide=wide)
    scale = q.shape[-1] ** -0.5
    s = aiv.scores(torch.einsum("bhqd,bhkd->bhqk", q, k), aiv.staged_bias(bias, scale), keep, 128)
    kept = aiv.m2(s, v, aiv._f32(scale * aiv.LOG2E), 32)

    def against(names):
        x = {name: wide[name] if name in names else t for name, t in stored.items()}
        want = aiv.reference(x["q"], x["k"], x["v"], x["bias"], keep, scale)
        return aie.summary(per_vector_errors(kept.transpose(1, 2).flatten(-2), want.transpose(1, 2).flatten(-2),
                                             keep[0][None].expand(len(q), -1)))

    reals = {key[1] for key in got if key[0] == aie.REAL}
    assert reals == {"bias", "q+k", "bias+k"}
    assert all(got[(aie.REAL, null)] == against(null.split("+")) for null in reals)
    assert got[(aie.TRUE, "kept")] == against(aie.CAPTURED)
    if captured == "upcast":
        assert all(got[(aie.TRUE, key)] == got[key] for key in got if key[0] not in (aie.TRUE, aie.REAL))
    else:
        assert got[(aie.REAL, "bias")] != got["kept"]


def test_the_real_error_over_the_null_counts_the_cells_inside_the_band_apart_from_the_rules_rows():
    """In the planted cells the null on the bias reads 1.0 at the median and 1.05 and 1.0 at the 99.9th percentile,
    the null on q and k 1.0. Its real error gives 1.2 and 0.7 at the median and 0.7 and 1.0 at the 99.9th, the q and
    k null's 1.0 and 1.3 at the median and 100 at the 99.9th, which does not count. The rows on the true reference,
    their arms at 3 times the values and their nulls at 2 times, leave the rules' lines and the real error's ratios
    as they were and add context lines with no state."""
    rows = planted_rows()
    true = [dict(r, reference=aie.TRUE, **{s: (2 if r["arm"] == "null" else 3) * r[s]
                                           for s in ("worst", "p999", "p99", "median")}) for r in rows]
    for cell, (bias_median, bias_p999, qk_median) in {10: (1.2, 0.7 * 1.05, 1.0), 11: (0.7, 1.0, 1.3)}.items():
        for null, median, p999 in (("bias", bias_median, bias_p999), ("q+k", qk_median, 100.0)):
            true.append(dict(rows[0], arm=aie.REAL, inputs=null, seed="", worst=p999, p999=p999, p99=p999,
                             median=median, reference=aie.TRUE, **{"pass": cell}))
    frozen = aie.verdicts(rows)
    got = aie.verdicts(rows + true)
    assert got[:len(frozen)] == frozen
    v = {d["id"]: d for d in got}
    assert v["real over null on bias"]["inside"] == {"median": 1, "p999": 1}
    assert v["real over null on q+k"]["inside"] == {"median": 1}
    assert "outside: T 11 23 starting at 1.3" in v["real over null on q+k"]["line"]
    context = {key: d for key, d in v.items() if key.startswith("context float32 reference, ")}
    assert "context float32 reference, rule B int8_max_anchored" in context
    assert all("state" not in d for d in context.values())


def test_a_capture_that_misses_a_stored_bit_stops_the_run_and_from_rows_says_the_check_did_not_run(tmp_path, capsys):
    """One value of the bias's capture lies a whole BF16 step from its stored value. A good capture's rows, read
    again by ``--from-rows``, end with the line that the capture check did not run."""
    synthetic_record(tmp_path / "good", capture=fine)
    rows, _ = aie.read_records(tmp_path / "good", arms=["int8_max_anchored"], emit=lambda line: None)
    aie.write_csv(tmp_path / "rows.csv", rows)
    assert aie.main(["--from-rows", str(tmp_path / "rows.csv")]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "check capture: not run, as --from-rows reads no record"

    def missed(t, seed):
        x = fine(t, seed)
        if seed == 3:
            x[0, 1, 2] = t[0, 1, 2].float() + aie.bf16_ulp(t[0, 1, 2].float())
        return x

    synthetic_record(tmp_path / "bad", capture=missed)
    with pytest.raises(ValueError, match="capture of T pass 10 layer 23 starting misses the stored BF16 bits in 1 of"):
        aie.read_records(tmp_path / "bad", arms=["int8_max_anchored"], emit=lambda line: None)
