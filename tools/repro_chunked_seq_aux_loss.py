# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Two-rank EP2 BF16 MoE training validation. See --help and --list-cases."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

CHUNKS = (1, 2, 4)
MODES = ("unfused", "fused")
SEQ_METRIC = "seq_load_balancing_loss"
BATCH_METRIC = "load_balancing_loss"
SEED = 7309
SCHEMA = 1
TE_CALLS = (
    "fused_topk_with_score_function",
    "fused_permute_with_probs",
    "fused_unpermute",
    "fused_compute_score_for_moe_aux_loss",
    "fused_moe_aux_loss",
    "fused_sort_chunks_by_index_with_probs",
)


@dataclass(frozen=True)
class Case:
    name: str
    pattern: str
    batch: int = 1
    score: str = "sigmoid"
    seq_coeff: float = 1e-4
    token_loss: bool = True
    batch_coeff: float = 0.0
    checkpoint: str = "off"


CASES = (
    Case("recipe_clustered", "clustered"),
    Case("aligned_control", "aligned"),
    Case("softmax_skew_b2", "skewed", 2, "softmax", 0.125, False),
    Case("full_layer_recompute", "skewed", 2, checkpoint="full"),
    Case("selective_moe_recompute", "skewed", 2, checkpoint="moe"),
    Case("seq_disabled", "clustered", seq_coeff=0.0),
    Case("mixed_aux_only", "skewed", 2, seq_coeff=0.0, batch_coeff=5e-5),
    Case("mixed_seq_and_aux", "skewed", 2, batch_coeff=5e-5),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--list-cases", action="store_true", help="print the matrix without importing torch"
    )
    group.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASE_JSON", "PATCH_JSON"),
        help="compare completed, like-for-like benchmarks without GPUs",
    )
    group.add_argument(
        "--revision",
        choices=("baseline", "patched"),
        help="baseline must reproduce the specific original numerical signature",
    )
    parser.add_argument("--stage", choices=("correctness", "benchmark", "all"), default="all")
    parser.add_argument("--output", type=Path, help="rank-zero JSON output")
    parser.add_argument("--benchmark-seq-length", type=int, default=2048)
    parser.add_argument("--benchmark-hidden-size", type=int, default=512)
    parser.add_argument("--benchmark-batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if not args.list_cases and not args.output:
        parser.error("--output is required")
    if (
        args.benchmark_seq_length < 4
        or args.benchmark_hidden_size < 64
        or args.benchmark_hidden_size % 64
    ):
        parser.error(
            "benchmark sequence length must be >=4 and hidden size a positive multiple of 64"
        )
    if min(args.benchmark_batch_size, args.warmup, args.iterations) < 1:
        parser.error("benchmark batch size, warmup, and iterations must be positive")
    return args


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def provenance(core_module):
    root = Path(core_module.__file__).resolve().parents[2]
    if root != Path.cwd().resolve():
        raise RuntimeError(f"Imported Megatron from {root}, but working directory is {Path.cwd()}")
    tracked = ("transformer_layer.py", "moe/router.py", "moe/moe_layer.py", "moe/moe_utils.py")
    hashes = {
        name: hashlib.sha256((root / "megatron/core/transformer" / name).read_bytes()).hexdigest()
        for name in tracked
    }
    head, staged_tree = None, None
    if (root / ".git").exists():
        resolved = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            text=True,
            capture_output=True,
            check=False,
        )
        if resolved.returncode == 0:
            head = resolved.stdout.strip()
        staged_tree = subprocess.check_output(
            ["git", "-C", str(root), "write-tree"], text=True
        ).strip()
    return dict(
        root=str(root),
        git_head=head,
        staged_tree=staged_tree,
        declared_base_sha=os.getenv("MEGATRON_BASE_SHA"),
        core_sha256=hashes,
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def all_ranks(value):
    import torch.distributed as dist

    received = [None] * dist.get_world_size()
    dist.all_gather_object(received, value)
    return received


def initialize():
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available() or not dist.is_nccl_available():
        raise RuntimeError("CUDA and the NCCL distributed backend are required")
    if (os.getenv("WORLD_SIZE"), os.getenv("LOCAL_WORLD_SIZE")) != ("2", "2"):
        raise RuntimeError("Launch with torchrun --standalone --nnodes=1 --nproc-per-node=2")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support is required")
    props = torch.cuda.get_device_properties(local)
    if "4090" not in props.name or (props.major, props.minor) != (8, 9):
        raise RuntimeError(
            f"Expected an RTX 4090 (sm89), found {props.name} sm{props.major}{props.minor}"
        )

    import transformer_engine
    import transformer_engine.pytorch

    import megatron.core
    from megatron.core import parallel_state as ps
    from megatron.core.transformer.moe import moe_utils

    required = TE_CALLS + ("te_general_gemm",)
    missing = [name for name in required if not callable(getattr(moe_utils, name, None))]
    if missing:
        raise RuntimeError(f"Missing required Transformer Engine CUDA functions: {missing}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        create_gloo_process_groups=False,
    )
    ep = ps.get_expert_model_parallel_group()
    if dist.get_backend(ep) != "nccl" or ep.size() != 2:
        raise RuntimeError("Expected a two-rank NCCL expert process group")
    local_info = dict(
        rank=dist.get_rank(),
        local_rank=local,
        hostname=socket.gethostname(),
        device=props.name,
        device_uuid=str(getattr(props, "uuid", "")),
        gpu_bytes=props.total_memory,
        sm=[props.major, props.minor],
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        ep_rank=ep.rank(),
    )
    ranks = all_ranks(local_info)
    if len({r["hostname"] for r in ranks}) != 1 or {r["local_rank"] for r in ranks} != {0, 1}:
        raise RuntimeError(f"Expected two different local ranks on the same host: {ranks}")
    uuids = [r["device_uuid"] for r in ranks]
    if all(uuids) and len(set(uuids)) != 2:
        raise RuntimeError(f"Expected two separate physical GPUs, observed UUIDs {uuids}")
    sources = [provenance(megatron.core) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(sources, src=0)
    return dict(
        ranks=ranks,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        nccl=list(torch.cuda.nccl.version()),
        te=str(transformer_engine.__version__),
        python=platform.python_version(),
        source=sources[0],
        env={
            key: os.getenv(key)
            for key in (
                "CUDA_DEVICE_MAX_CONNECTIONS",
                "NCCL_P2P_DISABLE",
                "NCCL_SHM_DISABLE",
                "NVTE_FUSED_ATTN",
                "NVTE_FLASH_ATTN",
                "CUBLAS_WORKSPACE_CONFIG",
            )
        },
    )


def make_block(case, fused, hidden, experts, *, correctness):
    import torch

    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_config import TransformerConfig

    torch.manual_seed(SEED)
    model_parallel_cuda_manual_seed(SEED)
    kind = ["aux_loss", "seq_aux_loss"] if case.batch_coeff else "seq_aux_loss"
    coeff = [case.batch_coeff, case.seq_coeff] if case.batch_coeff else case.seq_coeff
    extra = {}
    if case.checkpoint == "full":
        extra.update(
            recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1
        )
    elif case.checkpoint == "moe":
        extra.update(recompute_granularity="selective", recompute_modules=["moe"])
    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=hidden // 64,
        ffn_hidden_size=4 * hidden,
        moe_ffn_hidden_size=4 * hidden,
        num_moe_experts=experts,
        moe_router_topk=2,
        expert_model_parallel_size=2,
        bf16=True,
        params_dtype=torch.bfloat16,
        normalization="RMSNorm",
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bias_dropout_fusion=False,
        bias_activation_fusion=False,
        gradient_accumulation_fusion=False,
        moe_grouped_gemm=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type=kind,
        moe_aux_loss_coeff=coeff,
        calculate_per_token_loss=case.token_loss,
        moe_router_score_function=case.score,
        moe_router_enable_expert_bias=(case.score == "sigmoid"),
        moe_token_dispatcher_type="alltoall",
        moe_permute_fusion=fused,
        moe_router_fusion=fused,
        moe_router_aux_loss_fusion=fused,
        **extra,
    )
    spec = get_gpt_layer_with_transformer_engine_spec(num_experts=experts, moe_grouped_gemm=True)
    block = TransformerBlock(cfg, spec, post_layer_norm=False).cuda().train()
    layer = block.layers[0]
    if not isinstance(layer.mlp.experts, TEGroupedMLP):
        raise RuntimeError(f"TE grouped experts required, got {type(layer.mlp.experts)}")
    if not isinstance(layer.mlp.token_dispatcher, MoEAlltoAllTokenDispatcher):
        raise RuntimeError(
            f"NCCL all-to-all dispatcher required, got {type(layer.mlp.token_dispatcher)}"
        )
    if not all(p.is_cuda and p.dtype == torch.bfloat16 for p in layer.mlp.experts.parameters()):
        raise RuntimeError("Expected BF16 CUDA expert parameters")
    if correctness:
        with torch.no_grad():
            # The attention module still executes. Zeroing its output projection preserves
            # the prescribed routing distribution after the real pre-MLP RMSNorm.
            layer.self_attention.linear_proj.weight.zero_()
            weight = layer.mlp.router.weight
            weight.zero_()
            weight[:, :experts].copy_(torch.eye(experts, device=weight.device, dtype=weight.dtype))
    return block


def fixture(case, rank, device="cuda", hidden=128, seq=64):
    import torch

    pos = torch.arange(seq, device=device)
    if case.pattern == "clustered":
        first = pos < seq // 2
    elif case.pattern == "aligned":
        first = (pos % 4) != 3
    else:
        first = pos < 3 * seq // 4
    signs = [first]
    if case.batch == 2:
        signs.append(pos >= seq // 2)
    direction = (2 * torch.stack(signs, dim=1).float() - 1) * (1 if rank == 0 else -1)
    base = torch.tensor([2.0, 1.0, -1.0, -2.0], device=device).repeat(hidden // 4)
    return (direction.unsqueeze(-1) * base).to(torch.bfloat16)


def oracle(x, gate, case, chunks, legacy):
    """FP64 per-sequence Switch equation. Only the batch aux term retains chunk scope."""
    import torch

    x = x.detach().cpu().double()
    w = gate.detach().cpu().double().requires_grad_(True)
    tokens = x.shape[0] * x.shape[1]
    scores = (x @ w.T).sigmoid() if case.score == "sigmoid" else (x @ w.T).softmax(-1)
    if case.score == "sigmoid":
        scores = scores / scores.sum(-1, keepdim=True)
    selected = torch.zeros_like(scores).scatter_(-1, scores.detach().topk(2, dim=-1).indices, 1.0)
    loss = w.sum() * 0
    metrics = {}
    for name, coeff in ((SEQ_METRIC, case.seq_coeff), (BATCH_METRIC, case.batch_coeff)):
        if not coeff:
            continue
        parts = chunks if legacy or name == BATCH_METRIC else 1
        logged = 0.0
        for prob, hits in zip(scores.tensor_split(parts), selected.tensor_split(parts)):
            n = prob.shape[0] * prob.shape[1]
            dims = (0,) if name == SEQ_METRIC else (0, 1)
            val = (prob.mean(dims) * hits.mean(dims)).sum(-1).mean() * (w.shape[0] / 2)
            logged += val.detach().item()
            # Final per-token divisor is common to all configurations, applied after backward.
            loss = loss + coeff * val * (n / tokens if case.token_loss else 1)
        metrics[name] = logged
    (grad,) = torch.autograd.grad(loss, w)
    return grad.float(), metrics, selected.bool().flatten(0, 1)


def discrepancy(actual, expected, *, rtol, atol, l2_rtol=None):
    import torch

    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: {actual.shape} and {expected.shape}")
    a, b = actual.detach().float().cpu(), expected.detach().float().cpu()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return {"passed": False, "reason": "nonfinite"}
    diff = a - b
    max_err, ref_max = diff.abs().max().item(), b.abs().max().item()
    err_norm, ref_norm = diff.norm().item(), b.norm().item()
    l2_rtol = rtol if l2_rtol is None else l2_rtol
    return dict(
        passed=(
            max_err <= atol + rtol * ref_max
            and err_norm <= math.sqrt(b.numel()) * atol + l2_rtol * ref_norm
        ),
        max_abs_error=max_err,
        reference_abs_max=ref_max,
        l2_error=err_norm,
        reference_l2=ref_norm,
        rtol=rtol,
        atol=atol,
        l2_rtol=l2_rtol,
    )


def verify(row, label, condition):
    if not condition:
        row["errors"].append(label)


def check_tensor(row, name, actual, expected, **tolerance):
    delta = discrepancy(actual, expected, **tolerance)
    row["deltas"][name] = delta
    verify(row, name, delta["passed"])


def public_metrics(block):
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    reported = {}
    tracker = get_moe_metrics_tracker()
    local = {k: entry.values[0].item() for k, entry in tracker.metrics.items()}
    tracker.report(
        loss_scale=1.0,
        iteration=1,
        num_layers=1,
        num_moe_layers=1,
        total_loss_dict=reported,
        pg_collection=block.pg_collection,
    )
    return local, {k: v.item() for k, v in reported.items()}


@contextmanager
def trace_functions(named_functions):
    """Observe Python entry into real TE CUDA wrappers, leaving their call path intact."""
    codes = {inspect.unwrap(fn).__code__: name for name, fn in named_functions.items()}
    counts = dict.fromkeys(named_functions, 0)

    def observe(frame, event, arg):
        if event == "call" and frame.f_code in codes:
            counts[codes[frame.f_code]] += 1

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        yield counts
    finally:
        sys.setprofile(previous)


def backward_sample(block, initial, seed, chunks, *, auxiliary, audit=False):
    import torch

    from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler

    moe = block.layers[0].mlp
    block.config.mlp_chunks_for_training = chunks
    block.zero_grad(set_to_none=True)
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(float(auxiliary), device=initial.device))
    x = initial.detach().requires_grad_(True)
    data = dict(
        expert_forward=[],
        expert_recompute=[],
        routes=[],
        router_inputs=[],
        prob_dtypes=[],
        moe_outputs=[],
    )
    phase = "forward"

    def on_experts(_module, inputs):
        data["expert_" + phase].append(int(inputs[0].shape[0]))

    def on_router(_module, inputs, outputs):
        if phase == "forward":
            if chunks == 1:
                data["router_inputs"].append(inputs[0].detach())
            probs, assignments = outputs
            data["routes"].append(assignments.detach())
            data["prob_dtypes"].append(str(probs.dtype))

    def on_moe(_module, inputs, outputs):
        if phase == "forward" and not auxiliary:
            data["moe_outputs"].append(outputs[0].detach())

    audit_context = nullcontext(None)
    if audit:
        from megatron.core.transformer.moe import moe_utils

        audit_context = trace_functions({key: getattr(moe_utils, key) for key in TE_CALLS})
    h3 = moe.register_forward_hook(on_moe)
    h1 = moe.experts.register_forward_pre_hook(on_experts)
    h2 = moe.router.register_forward_hook(on_router)
    try:
        with audit_context as te_calls:
            y = block(hidden_states=x, attention_mask=None)
        phase = "recompute"
        y.backward(torch.zeros_like(y) if auxiliary else seed)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()
    if moe.router.weight.grad is None or x.grad is None:
        raise RuntimeError("Missing gate gradient or hidden-state gradient")
    gate_grad = moe.router.weight.grad.detach().cpu().float()
    if auxiliary and block.config.calculate_per_token_loss:
        gate_grad /= x.shape[0] * x.shape[1]
    local, metrics = public_metrics(block)
    result = dict(
        gate=gate_grad,
        te_calls=te_calls,
        local_metrics=local,
        reported_metrics=metrics,
        expert_forward=data["expert_forward"],
        expert_recompute=data["expert_recompute"],
        routes=torch.cat(data["routes"]).cpu(),
        prob_dtypes=sorted(set(data["prob_dtypes"])),
        router_input=(torch.cat(data["router_inputs"]).cpu() if chunks == 1 else None),
    )
    if not auxiliary:
        task = {
            "block_output": y.detach().cpu(),
            "moe_output": torch.cat(data["moe_outputs"]).cpu(),
            "input_grad": x.grad.detach().cpu(),
            "gate_grad": gate_grad,
        }
        for name, param in moe.experts.named_parameters():
            if param.grad is None:
                raise RuntimeError(f"Missing expert gradient {name}")
            task["expert_grad/" + name] = param.grad.detach().cpu()
        result["task"] = task
    return result


def dp_means(metrics):
    import torch
    import torch.distributed as dist

    names = sorted(metrics)
    if not names:
        return {}
    values = torch.tensor([metrics[k] for k in names], device="cuda", dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return dict(zip(names, (values / dist.get_world_size()).tolist()))


def compare_metrics(row, label, actual, expected):
    verify(row, label + "/names", set(expected) == set(actual))
    for key in expected.keys() & actual.keys():
        verify(
            row,
            label + "/" + key,
            math.isclose(actual[key], expected[key], rel_tol=5e-5, abs_tol=2e-6),
        )


def run_case(case, mode, revision, mixed_control):
    import torch
    import torch.distributed as dist

    rank = dist.get_rank()
    block = make_block(case, mode == "fused", 128, 4, correctness=True)
    moe = block.layers[0].mlp
    x = fixture(case, rank)
    gen = torch.Generator(device=x.device).manual_seed(SEED + 100 + rank)
    seed = (
        torch.randn(x.shape, device=x.device, generator=gen) / (x.shape[0] * x.shape[1])
    ).bfloat16()
    results = []
    aux_coefficient = max(case.seq_coeff, case.batch_coeff, 1e-8)
    cov = {"rtol": 0.035, "l2_rtol": 0.018, "atol": 2e-4 * aux_coefficient}
    for chunks in CHUNKS:
        aux = backward_sample(
            block, x, seed, chunks, auxiliary=True, audit=case.name == "recipe_clustered"
        )
        task = backward_sample(block, x, seed, chunks, auxiliary=False)
        if chunks == 1:
            ref_input = aux["router_input"]
            ref_task = task["task"]
            ref_aux = aux["gate"]
        wanted, local, assignments = oracle(
            ref_input, moe.router.weight, case, chunks, legacy=(revision == "baseline")
        )
        full, _, _ = oracle(ref_input, moe.router.weight, case, 1, legacy=False)
        row = dict(
            case=case.name,
            mode=mode,
            rank=rank,
            chunks=chunks,
            errors=[],
            deltas={},
            expert_rows_forward=aux["expert_forward"],
            expert_rows_recompute=aux["expert_recompute"],
            probs_dtype=aux["prob_dtypes"],
            gate_parameter_dtype=str(moe.router.weight.dtype),
            routes=int(aux["routes"].sum()),
            expert_route_counts=aux["routes"].sum(0).tolist(),
            aux_gate_l2=aux["gate"].norm().item(),
            aux_gate_full_oracle_l2=full.norm().item(),
            aux_gate_max_delta_vs_one=(aux["gate"] - ref_aux).abs().max().item(),
            local_metrics=aux["local_metrics"],
            expected_local_metrics=local,
            reported_metrics=aux["reported_metrics"],
        )
        if aux["te_calls"] is not None:
            calls = aux["te_calls"]
            row["te_wrapper_calls_in_forward"] = calls
            if mode == "unfused":
                verify(row, "unfused_dispatch", all(v == 0 for v in calls.values()))
            else:
                for key in (
                    "fused_topk_with_score_function",
                    "fused_permute_with_probs",
                    "fused_unpermute",
                ):
                    verify(row, "te_dispatch/" + key, calls[key] > 0)
                if chunks == 1:
                    for key in ("fused_compute_score_for_moe_aux_loss", "fused_moe_aux_loss"):
                        verify(row, "te_dispatch/" + key, calls[key] > 0)
        expected_reports = dp_means(local)
        row["expected_reported_metrics"] = expected_reports
        for label, sample in (("aux", aux), ("task", task)):
            verify(row, label + "/expert_chunk_calls", len(sample["expert_forward"]) == chunks)
            verify(
                row,
                label + "/expert_checkpoint_replay",
                len(sample["expert_recompute"]) == (chunks if case.checkpoint != "off" else 0),
            )
            verify(row, label + "/fp32_routing", sample["prob_dtypes"] == ["torch.float32"])
            verify(
                row,
                label + "/topk_routes",
                sample["routes"].dtype == torch.bool and torch.equal(sample["routes"], assignments),
            )
            compare_metrics(row, label + "/local_metric", sample["local_metrics"], local)
            compare_metrics(
                row, label + "/reported_metric", sample["reported_metrics"], expected_reports
            )
        remote_start = 2 * (1 - rank)
        row["routes_to_peer"] = int(assignments[:, remote_start : remote_start + 2].sum())
        verify(row, "active_remote_routes", row["routes_to_peer"] > 0)
        # Complementary rank-local inputs give each EP rank half the global top-2 routes.
        verify(row, "routed_expert_rows", sum(aux["expert_forward"]) == 2 * x.shape[0] * x.shape[1])
        check_tensor(row, "aux_gate_vs_fp64", aux["gate"], wanted, **cov)
        row["task_gradient_l2"] = {
            k: value.float().norm().item()
            for k, value in task["task"].items()
            if k not in ("block_output", "moe_output")
        }
        verify(row, "nonzero_task_signal", all(v > 0 for v in row["task_gradient_l2"].values()))
        for name, actual in task["task"].items():
            check_tensor(
                row,
                "chunk_vs_one/" + name,
                actual,
                ref_task[name],
                rtol=0.04,
                l2_rtol=0.015,
                atol=2e-7 if name != "block_output" else 2e-4,
            )
        if case.name == "mixed_aux_only":
            mixed_control[(mode, chunks)] = (aux["gate"], wanted)
        elif case.name == "mixed_seq_and_aux":
            old_gate, old_wanted = mixed_control[(mode, chunks)]
            check_tensor(
                row,
                "seq_component_at_same_chunk_count",
                aux["gate"] - old_gate,
                wanted - old_wanted,
                **cov,
            )
        elif case.name == "recipe_clustered" and chunks > 1:
            separated = row["aux_gate_max_delta_vs_one"] > case.seq_coeff * 0.025
            verify(
                row,
                "original_gradient_signature" if revision == "baseline" else "fixed_gradient",
                separated == (revision == "baseline"),
            )
            verify(row, "balanced_full_sequence", full.abs().max().item() < case.seq_coeff * 1e-5)
        elif case.name == "aligned_control":
            check_tensor(row, "aligned_gradient_vs_one", aux["gate"], ref_aux, **cov)
        if case.pattern in ("skewed", "aligned") and case.seq_coeff:
            verify(row, "nonzero_full_objective", full.abs().max().item() > case.seq_coeff * 0.01)
        results.append(row)
    return results


def benchmark_config(args):
    return dict(
        seq_length=args.benchmark_seq_length,
        batch_size=args.benchmark_batch_size,
        hidden_size=args.benchmark_hidden_size,
        num_layers=1,
        ffn_hidden_size=4 * args.benchmark_hidden_size,
        experts=8,
        topk=2,
        ep=2,
        tp=1,
        cp=1,
        seed=SEED,
        seq_aux_coeff=1e-4,
        warmup=args.warmup,
        iterations=args.iterations,
        modes=list(MODES),
        chunks=list(CHUNKS),
        measured="one TransformerBlock forward and backward on fixed weights, excluding optimizer and DP gradient synchronization",
    )


def tensor_fingerprint(named_tensors):
    """Hash exact BF16 storage outside the timed region."""
    import torch

    digest = hashlib.sha256()
    for name, tensor in named_tensors:
        digest.update((name + str(tuple(tensor.shape)) + str(tensor.dtype)).encode())
        raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw).cast("B"))
    return digest.hexdigest()


def bench_mode(config, mode):
    import torch
    import torch.distributed as dist

    from megatron.core.transformer.moe.moe_logging import (
        destroy_moe_metrics_tracker,
        get_moe_metrics_tracker,
    )
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler

    model = make_block(
        CASES[0], mode == "fused", config["hidden_size"], config["experts"], correctness=False
    )
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.set_loss_scale(torch.ones((), device="cuda"))
    gen = torch.Generator(device="cuda").manual_seed(SEED + dist.get_rank())
    shape = (config["seq_length"], config["batch_size"], config["hidden_size"])
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen, requires_grad=True)
    seed = torch.randn(shape, dtype=x.dtype, device=x.device, generator=gen) / (shape[0] * shape[1])

    weights = tensor_fingerprint(model.named_parameters())
    inputs = tensor_fingerprint((("input", x), ("upstream", seed)))

    def clear():
        model.zero_grad(set_to_none=True)
        x.grad = None
        get_moe_metrics_tracker().clear()

    def step(check_finite=False):
        y = model(hidden_states=x, attention_mask=None)
        y.backward(seed)
        if check_finite:
            norms = {}
            for name, tensor in (
                ("output", y),
                ("input_grad", x.grad),
                ("gate_grad", model.layers[0].mlp.router.weight.grad),
            ):
                if tensor is None:
                    raise ValueError(f"Missing benchmark tensor {name}")
                norms[name] = tensor.detach().float().norm().item()
                if not math.isfinite(norms[name]) or norms[name] <= 0:
                    raise ValueError(f"Invalid benchmark {name} norm: {norms[name]}")
            return norms

    rows = []
    for chunks in CHUNKS:
        model.config.mlp_chunks_for_training = chunks
        clear()
        gc.collect()
        torch.cuda.empty_cache()
        for warm in range(config["warmup"]):
            clear()
            warmup_norms = step(check_finite=warm + 1 == config["warmup"])
        # Include the same weight/input/upstream footprint in every peak. Clear the
        # previous warm-up's parameter gradients before sampling the idle allocation.
        clear()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(config["iterations"])]
        ends = [torch.cuda.Event(enable_timing=True) for _ in starts]
        wall, peaks, idle = [], [], []
        for start, end in zip(starts, ends):
            clear()
            dist.barrier()
            torch.cuda.synchronize()
            idle.append(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            start.record()
            step()
            end.record()
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - t0) * 1e3)
            peaks.append(torch.cuda.max_memory_allocated())
        row = dict(
            rank=dist.get_rank(),
            mode=mode,
            chunks=chunks,
            weights_sha256=weights,
            inputs_sha256=inputs,
            warmup_l2=warmup_norms,
            idle_allocated_bytes=idle,
            peak_allocated_bytes=peaks,
            peak_above_idle_bytes=[p - i for p, i in zip(peaks, idle)],
            cuda_event_ms=[s.elapsed_time(e) for s, e in zip(starts, ends)],
            step_wall_ms=wall,
        )
        if not all(
            math.isfinite(v) and v > 0
            for key in ("cuda_event_ms", "step_wall_ms", "peak_above_idle_bytes")
            for v in row[key]
        ):
            raise ValueError(f"Invalid timing or memory sample: {row}")
        rows.append(row)
    return rows


def frac_delta(new, base):
    return (new / base - 1) * 100.0


def summarize_bench(rows_by_rank, count):
    result = []
    for mode in MODES:
        for chunks in CHUNKS:
            pair = [
                row
                for rows in rows_by_rank
                for row in rows
                if row["mode"] == mode and row["chunks"] == chunks
            ]
            if sorted(row["rank"] for row in pair) != [0, 1]:
                raise ValueError(f"Expected one record per EP rank for {mode}, chunks={chunks}")
            summary = {"mode": mode, "chunks": chunks}
            for key in (
                "cuda_event_ms",
                "step_wall_ms",
                "peak_allocated_bytes",
                "peak_above_idle_bytes",
            ):
                if any(len(row[key]) != count for row in pair):
                    raise ValueError(f"Missing samples for {key}")
                slowest = [max(a, b) for a, b in zip(pair[0][key], pair[1][key])]
                if not all(math.isfinite(v) and v > 0 for v in slowest):
                    raise ValueError(f"Invalid measurements for {key}")
                if key.endswith("_ms"):
                    summary["median_rank_max_" + key] = statistics.median(slowest)
                    summary["min_rank_max_" + key] = min(slowest)
                    summary["max_rank_max_" + key] = max(slowest)
                else:
                    summary["max_" + key] = max(slowest)
            if chunks == 1:
                one = summary.copy()
            for key in ("max_peak_allocated_bytes", "max_peak_above_idle_bytes"):
                summary[key + "_saved_vs_one_bytes"] = one[key] - summary[key]
                summary[key + "_saved_vs_one_pct"] = -frac_delta(summary[key], one[key])
            summary["cuda_event_time_change_vs_one_pct"] = frac_delta(
                summary["median_rank_max_cuda_event_ms"], one["median_rank_max_cuda_event_ms"]
            )
            summary["wall_time_change_vs_one_pct"] = frac_delta(
                summary["median_rank_max_step_wall_ms"], one["median_rank_max_step_wall_ms"]
            )
            result.append(summary)
    return result


def comparable_env(run):
    env = run["environment"]
    return dict(
        torch=env["torch"],
        cuda=env["cuda"],
        te=env["te"],
        nccl=env["nccl"],
        env=env["env"],
        ranks=[
            {
                k: r[k]
                for k in ("rank", "local_rank", "hostname", "device", "device_uuid", "gpu_bytes")
            }
            for r in env["ranks"]
        ],
    )


def compare_files(baseline_path, patched_path):
    base, patched = [
        json.loads(Path(p).read_text(encoding="utf-8")) for p in (baseline_path, patched_path)
    ]
    for doc, revision in ((base, "baseline"), (patched, "patched")):
        if (
            doc.get("schema") != SCHEMA
            or doc.get("status") != "passed"
            or doc.get("revision") != revision
            or len(doc.get("benchmark", {}).get("summary", ())) != len(MODES) * len(CHUNKS)
        ):
            raise ValueError(f"Expected complete, successful {revision} benchmark")
    if base["benchmark"]["config"] != patched["benchmark"]["config"] or comparable_env(
        base
    ) != comparable_env(patched):
        raise ValueError(
            "Benchmark configurations, physical ranks, or runtimes differ across revisions"
        )
    a, b = base["environment"]["source"], patched["environment"]["source"]
    if a["core_sha256"] == b["core_sha256"]:
        raise ValueError("Baseline and patched Megatron implementation hashes are identical")
    if a["harness_sha256"] != b["harness_sha256"]:
        raise ValueError("Benchmark harness hashes differ across revisions")
    rows = []
    raw_docs = (base, patched)

    def fingerprints(doc):
        return {
            (row["rank"], row["mode"], row["chunks"]): (row["weights_sha256"], row["inputs_sha256"])
            for rank_rows in doc["benchmark"]["per_rank"]
            for row in rank_rows
        }

    if fingerprints(base) != fingerprints(patched):
        raise ValueError("Baseline and patched benchmark weights or inputs differ")
    snapshots = [
        summarize_bench(d["benchmark"]["per_rank"], d["benchmark"]["config"]["iterations"])
        for d in raw_docs
    ]
    for before, after in zip(*snapshots):
        if (before["mode"], before["chunks"]) != (after["mode"], after["chunks"]):
            raise ValueError("Benchmark modes/chunks do not match")
        row = {"mode": after["mode"], "chunks": after["chunks"]}
        for key in (
            "max_peak_allocated_bytes",
            "max_peak_above_idle_bytes",
            "median_rank_max_cuda_event_ms",
            "median_rank_max_step_wall_ms",
        ):
            row["base_" + key] = before[key]
            row["patched_" + key] = after[key]
            row[key + "_change_vs_base_pct"] = frac_delta(after[key], before[key])
            if key.endswith("_bytes"):
                row[key + "_saved_vs_base_bytes"] = before[key] - after[key]
                row[key + "_saved_vs_base_pct"] = -row[key + "_change_vs_base_pct"]
                row["patched_" + key + "_saved_vs_one_bytes"] = after[key + "_saved_vs_one_bytes"]
                row["patched_" + key + "_saved_vs_one_pct"] = after[key + "_saved_vs_one_pct"]
        rows.append(row)
    return dict(
        schema=SCHEMA,
        status="compared",
        baseline=str(Path(baseline_path).resolve()),
        patched=str(Path(patched_path).resolve()),
        config=base["benchmark"]["config"],
        environment=comparable_env(base),
        source={"baseline": a, "patched": b},
        rows=rows,
    )


def run(args):
    import torch.distributed as dist

    env = initialize()
    from megatron.core import parallel_state as ps

    rank = dist.get_rank()
    doc = dict(
        schema=SCHEMA,
        revision=args.revision,
        stage=args.stage,
        status="running",
        started_utc=datetime.now(timezone.utc).isoformat(),
        environment=env,
        correctness=[],
        correctness_cases=[asdict(c) for c in CASES],
        correctness_config=dict(
            seq_length=64,
            hidden_size=128,
            ffn_hidden_size=512,
            num_attention_heads=2,
            experts=4,
            topk=2,
            chunks=list(CHUNKS),
            ep=2,
            tp=1,
            cp=1,
            expert_weights="bfloat16",
            router_compute="fp32",
            dispatcher="alltoall",
            grouped_gemm=True,
            dropout=0.0,
            modes={
                m: dict(
                    moe_router_fusion=m == "fused",
                    moe_router_aux_loss_fusion=m == "fused",
                    moe_permute_fusion=m == "fused",
                )
                for m in MODES
            },
        ),
        errors=[],
    )
    try:
        if rank == 0:
            save(args.output, doc)
        if args.stage in ("correctness", "all"):
            mixed_control = {}
            for mode in MODES:
                for case in CASES:
                    rows = all_ranks(run_case(case, mode, args.revision, mixed_control))
                    errors = [
                        {
                            "rank": r["rank"],
                            "chunks": r["chunks"],
                            "mode": mode,
                            "case": case.name,
                            "checks": r["errors"],
                        }
                        for group in rows
                        for r in group
                        if r["errors"]
                    ]
                    doc["errors"].extend(errors)
                    if rank == 0:
                        doc["correctness"].extend(r for group in rows for r in group)
                        save(args.output, doc)
                        print(
                            f"correctness {mode} {case.name} rank 0+1: {len(errors)} failing rows",
                            flush=True,
                        )
            if doc["errors"]:
                doc["status"] = "failed_numerical_checks"
                if rank == 0:
                    save(args.output, doc)
                raise ValueError(
                    f"{len(doc['errors'])} rows failed quantitative checks; see {args.output}"
                )
        if args.stage in ("benchmark", "all"):
            config = benchmark_config(args)
            per_rank = [[], []]
            for mode in MODES:
                for rank_rows in all_ranks(bench_mode(config, mode)):
                    per_rank[rank_rows[0]["rank"]].extend(rank_rows)
                if rank == 0:
                    doc["benchmark"] = {"config": config, "per_rank": per_rank}
                    save(args.output, doc)
            doc["benchmark"] = dict(
                config=config,
                per_rank=per_rank,
                summary=summarize_bench(per_rank, config["iterations"]),
            )
        doc["status"] = "passed"
        doc["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if rank == 0:
            save(args.output, doc)
            print(f"{args.revision} {args.stage} passed on both ranks: {args.output}", flush=True)
    finally:
        ps.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    if args.list_cases:
        print(
            json.dumps(
                dict(
                    cases=[asdict(c) for c in CASES],
                    modes=list(MODES),
                    chunks=list(CHUNKS),
                    benchmark=benchmark_config(args),
                ),
                indent=2,
            )
        )
    elif args.compare:
        save(args.output, compare_files(*args.compare))
    else:
        run(args)
