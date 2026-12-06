"""Offline tests for ``benchmarks/cluster/node_cards.py`` and ``card_guard.sh``."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from benchmarks.cluster import node_cards

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "benchmarks" / "cluster" / "README.md"
GUARD = REPO / "benchmarks" / "cluster" / "card_guard.sh"


def _make_fake_bin(
    tmp_path: Path,
    gpus: list[tuple[int, str]],
) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    scontrol_log = tmp_path / "scontrol.log"

    nvsmi_lines = [
        "#!/bin/sh",
        'case "$*" in',
        "  *--query-gpu=pci.bus_id,name,uuid*)",
    ]
    for idx, bus in gpus:
        nvsmi_lines.append(f"    printf '00000000:{bus}, NVIDIA RTX PRO 6000, GPU-{idx}\\n'")
    nvsmi_lines.extend(
        [
            "    ;;",
            "  *--query-gpu=index,pci.bus_id*)",
        ]
    )
    for idx, bus in gpus:
        nvsmi_lines.append(f"    printf '{idx}, 00000000:{bus}\\n'")
    nvsmi_lines.extend(
        [
            "    ;;",
            '  *) echo "unexpected nvidia-smi args: $*" >&2; exit 2 ;;',
            "esac",
        ]
    )
    nvsmi = bin_dir / "nvidia-smi"
    nvsmi.write_text("\n".join(nvsmi_lines) + "\n", encoding="utf-8")
    nvsmi.chmod(0o755)

    scontrol = bin_dir / "scontrol"
    scontrol.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{scontrol_log}"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    scontrol.chmod(0o755)
    return bin_dir, scontrol_log


def _run_card_guard(
    tmp_path: Path,
    *,
    card: str,
    gpus: list[tuple[int, str]],
    slurm_job_id: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    bin_dir, scontrol_log = _make_fake_bin(tmp_path, gpus)
    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "SF_NODE": "fuse3",
        "SF_CARD": card,
        "SF_NODE_CARDS": str(TABLE),
    }
    if slurm_job_id is not None:
        env["SLURM_JOB_ID"] = slurm_job_id
    proc = subprocess.run(
        [
            "/bin/sh",
            "-c",
            f'. "{GUARD}" && printf "ENV:%s|%s|%s\\n" '
            '"${CUDA_DEVICE_ORDER:-}" "${CUDA_VISIBLE_DEVICES:-}" "${SF_CARD_BUS:-}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, scontrol_log


def test_node_cards_fuse3_pro6000_variants_and_validation(tmp_path: Path) -> None:
    row_any = node_cards.read_row("fuse3", "pro6000-any", TABLE)
    assert node_cards.candidate_buses(row_any) == ["38:00.0", "16:00.0"]
    assert row_any["gres"] == "gpu:PRO6000:1"

    row_16 = node_cards.read_row("fuse3", "pro6000-16", TABLE)
    assert node_cards.candidate_buses(row_16) == ["16:00.0"]
    assert row_16["gres"] == "gpu:PRO6000:1"

    row_one = node_cards.read_row("fuse3", "pro6000-one", TABLE)
    assert row_one["gres"] == "gpu:PRO6000:1"

    row_both = node_cards.read_row("fuse3", "pro6000", TABLE)
    assert row_both["gres"] == "gpu:PRO6000:2"

    head_any = node_cards.head("fuse3", "pro6000-any", "240G", TABLE)
    assert "--gres=gpu:PRO6000:1" in head_any
    assert "SF_NODE=fuse3,SF_CARD=pro6000-any" in head_any

    head_16 = node_cards.head("fuse3", "pro6000-16", "240G", TABLE)
    assert "--gres=gpu:PRO6000:1" in head_16
    assert "SF_NODE=fuse3,SF_CARD=pro6000-16" in head_16

    cards_16 = {r["card"] for r in node_cards.rows_of_bus("fuse3", "00000000:16:00.0", TABLE)}
    cards_38 = {r["card"] for r in node_cards.rows_of_bus("fuse3", "00000000:38:00.0", TABLE)}
    assert cards_16 == {"pro6000-16", "pro6000-any"}
    assert cards_38 == {"pro6000", "pro6000-one", "pro6000-any"}

    bad_bus_tbl = tmp_path / "bad_bus.md"
    bad_bus_tbl.write_text(
        "```tsv\n"
        "node\tcard\tbus\tgres\tguard_buses\tguard_tries\tnuma\troles\tmax_mem\n"
        "fuse3\tbad\t38:00.0 nope\tgpu:PRO6000:1\t38:00.0 16:00.0\t1\t0\ttime\t480G\n"
        "```\n",
        encoding="utf-8",
    )
    with pytest.raises(node_cards.TableError, match="not a PCI bus"):
        node_cards.read_row("fuse3", "bad", bad_bus_tbl)

    missing_guard_tbl = tmp_path / "missing_guard.md"
    missing_guard_tbl.write_text(
        "```tsv\n"
        "node\tcard\tbus\tgres\tguard_buses\tguard_tries\tnuma\troles\tmax_mem\n"
        "fuse3\tbad\t38:00.0 16:00.0\tgpu:PRO6000:1\t38:00.0 49:00.0\t1\t0\ttime\t480G\n"
        "```\n",
        encoding="utf-8",
    )
    with pytest.raises(node_cards.TableError, match="not among its guard_buses"):
        node_cards.read_row("fuse3", "bad", missing_guard_tbl)


def test_card_guard_pro6000_any_selection_and_unmanaged_refusal(tmp_path: Path) -> None:
    # 1. Allocated 16:00.0 alongside unmanaged 49:00.0/5A:00.0.
    proc, scontrol_log = _run_card_guard(
        tmp_path / "only16",
        card="pro6000-any",
        gpus=[(0, "16:00.0"), (1, "49:00.0"), (2, "5A:00.0")],
    )
    assert proc.returncode == 0
    assert "ENV:PCI_BUS_ID|0|00000000:16:00.0" in proc.stdout
    assert not scontrol_log.exists()

    # 2. Allocated 38:00.0 at index 1 alongside unmanaged GPUs.
    proc, scontrol_log = _run_card_guard(
        tmp_path / "only38",
        card="pro6000-any",
        gpus=[(0, "49:00.0"), (1, "38:00.0"), (2, "5A:00.0")],
    )
    assert proc.returncode == 0
    assert "ENV:PCI_BUS_ID|1|00000000:38:00.0" in proc.stdout
    assert not scontrol_log.exists()

    # 3. Both 16:00.0 and 38:00.0 visible: selects priority-first 38:00.0.
    proc, _ = _run_card_guard(
        tmp_path / "both",
        card="pro6000-any",
        gpus=[(0, "16:00.0"), (1, "38:00.0"), (2, "49:00.0"), (3, "5A:00.0")],
    )
    assert proc.returncode == 0
    assert "ENV:PCI_BUS_ID|1|00000000:38:00.0" in proc.stdout

    # 4. Only unmanaged cards visible: refuses with exit 69 and never exports ENV.
    proc, _ = _run_card_guard(
        tmp_path / "unmanaged",
        card="pro6000-any",
        gpus=[(0, "49:00.0"), (1, "5A:00.0")],
    )
    assert proc.returncode == 69
    assert "ENV:" not in proc.stdout


def test_card_guard_pro6000_16_requeues_38_and_accepts_16(tmp_path: Path) -> None:
    proc, scontrol_log = _run_card_guard(
        tmp_path / "wrong38",
        card="pro6000-16",
        gpus=[(0, "38:00.0"), (1, "49:00.0"), (2, "5A:00.0")],
        slurm_job_id="12345",
    )
    assert proc.returncode == 75
    assert scontrol_log.is_file()
    assert "requeue 12345" in scontrol_log.read_text(encoding="utf-8")

    proc, scontrol_log = _run_card_guard(
        tmp_path / "right16",
        card="pro6000-16",
        gpus=[(0, "16:00.0"), (1, "49:00.0"), (2, "5A:00.0")],
        slurm_job_id="12345",
    )
    assert proc.returncode == 0
    assert "ENV:PCI_BUS_ID|0|00000000:16:00.0" in proc.stdout
    assert not scontrol_log.exists()
