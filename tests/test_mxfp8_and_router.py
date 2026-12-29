#!/usr/bin/env python3
"""Single-GB10 verification of online MXFP8 non-expert linears, SM121 W8A16 MXFP8
decode, BF16->FP32 router, and NVFP4 draft lm_head (release/8bit).
"""
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
    reduced_quantized_lm_head_copy,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig


def main() -> None:
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    device = torch.device("cuda")

    os.environ["VLLM_MISTRAL5_ONLINE_MXFP8"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_MXFP8_DECODE"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_ROUTER_BF16"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29599"

    # Verify FP8 draft head option is removed and only nvfp4 is accepted
    os.environ["VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT"] = "fp8"
    spec_fp8 = SimpleNamespace(
        draft_lm_head_quantization=None, use_local_argmax_reduction=False
    )
    EagleSpeculatorConfig.apply_options(spec_fp8)
    assert spec_fp8.draft_lm_head_quantization is None, "fp8 draft head must be rejected"
    os.environ["VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT"] = "nvfp4"
    spec_nvfp4 = SimpleNamespace(
        draft_lm_head_quantization=None, use_local_argmax_reduction=False
    )
    EagleSpeculatorConfig.apply_options(spec_nvfp4)
    assert spec_nvfp4.draft_lm_head_quantization == "nvfp4"
    print("PASS 0: VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT accepts nvfp4 only (fp8 removed)")

    vllm_config = VllmConfig.__new__(VllmConfig)
    vllm_config.model_config = type(
        "MC",
        (),
        {
            "dtype": torch.bfloat16,
            "head_dtype": torch.float32,
            "is_moe": True,
            "is_multimodal_model": False,
            "multimodal_config": None,
            "quantization_config": None,
        },
    )()
    vllm_config.parallel_config = ParallelConfig(tensor_parallel_size=1)
    vllm_config.device_config = DeviceConfig("cuda")
    vllm_config.load_config = LoadConfig()
    vllm_config.quant_config = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig()
    vllm_config.cache_config = type("CC", (), {"block_size": 16})()
    vllm_config.scheduler_config = type(
        "SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8}
    )()
    vllm_config.compilation_config = CompilationConfig(custom_ops=["all"])
    vllm_config.kernel_config = type(
        "KC", (), {"linear_backend": "auto", "linear_backend_per_quant": None}
    )()

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, distributed_init_method="env://", local_rank=0
        )
        initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        # 1. PR #19 kernel selection: B12x ahead of CUTLASS on SM12x
        k = init_mxfp8_linear_kernel(weight_shape=(7680, 5632))
        assert isinstance(
            k, B12xMxfp8LinearKernel
        ), f"Expected B12xMxfp8LinearKernel, got {type(k)}"
        print("PASS 1: init_mxfp8_linear_kernel -> B12xMxfp8LinearKernel")

        # 2. Online MXFP8 routing (vision excluded, target lm_head stays unquantized)
        qcfg = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig()
        vis_lin = ReplicatedLinear(
            5632,
            1024,
            bias=False,
            quant_config=qcfg,
            prefix="vision_tower.layers.0.fc1",
        )
        assert isinstance(vis_lin.quant_method, UnquantizedLinearMethod)
        print("PASS 2a: vision_tower stays UnquantizedLinearMethod")

        with torch.device(device):
            wqkv = MergedColumnParallelLinear(
                5632,
                [1280, 3840, 1920, 640],
                bias=False,
                quant_config=qcfg,
                prefix="language_model.model.layers.0.self_attn.wqkv_gate",
            )
        assert isinstance(wqkv.quant_method, Mxfp8OnlineLinearMethod)
        shards = [
            torch.randn(1280, 5632, device="cpu", dtype=torch.bfloat16) * (5632**-0.5),
            torch.randn(3840, 5632, device="cpu", dtype=torch.bfloat16) * (5632**-0.5),
            torch.randn(1920, 5632, device="cpu", dtype=torch.bfloat16) * (5632**-0.5),
            torch.randn(640, 5632, device="cpu", dtype=torch.bfloat16) * (5632**-0.5),
        ]
        full_ref_w = torch.cat(shards, dim=0).to(device)
        for sid, sw in enumerate(shards):
            wqkv.weight.weight_loader(wqkv.weight, sw, sid)
        wqkv.quant_method.process_weights_after_loading(wqkv)
        assert getattr(wqkv, "_sm121_fast_mxfp8_decode", False)
        assert wqkv.weight.numel() == 0 and hasattr(wqkv, "b12x_mxfp8_packed_weight")
        print("PASS 2b: wqkv_gate 4-shard load -> MXFP8 + b12x + SM121 decode")

        for m in [1, 4, 8, 16, 512]:
            x = torch.randn(m, 5632, device=device, dtype=torch.bfloat16)
            ref = F.linear(x.float(), full_ref_w.float())
            if m <= 8:
                _ = wqkv(x)[0]
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out, _ = wqkv(x)
                g.replay()
                torch.cuda.synchronize()
            else:
                out, _ = wqkv(x)
            rel = ((ref - out.float()).norm() / ref.norm()).item()
            cos = F.cosine_similarity(
                ref.reshape(-1), out.float().reshape(-1), dim=0
            ).item()
            assert rel < 0.045 and cos > 0.999, f"M={m}: rel={rel}, cos={cos}"
            print(f"  PASS 2c: wqkv_gate M={m:3d} (graph={m <= 8}): rel={rel:.4f} cos={cos:.6f}")

        # K=640 zero-SMEM path
        with torch.device(device):
            gdp_o = ReplicatedLinear(
                640,
                5632,
                bias=False,
                quant_config=qcfg,
                prefix="language_model.model.layers.0.self_attn.o_proj",
            )
        w_o = torch.randn(5632, 640, device=device, dtype=torch.bfloat16) * (640**-0.5)
        gdp_o.weight.weight_loader(gdp_o.weight, w_o.cpu())
        x_o = torch.randn(4, 640, device=device, dtype=torch.bfloat16)
        out_o, _ = gdp_o(x_o)
        ref_o = F.linear(x_o.float(), w_o.float())
        rel_o = ((ref_o - out_o.float()).norm() / ref_o.norm()).item()
        assert rel_o < 0.035, f"gdp_o rel={rel_o}"
        print(f"  PASS 2d: gdp_o_proj (5632x640) M=4: rel={rel_o:.4f}")

        # 3. GateLinear SM121 BF16->FP32
        gate = GateLinear(
            5632,
            512,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix="model.layers.12.mlp.gate",
        ).to(device)
        assert gate.weight.dtype == torch.bfloat16
        assert gate.allow_ll_bf16_gemm and gate.allow_cublas_router_gemm and gate.ll_bf16_max_tokens == 4
        gate.weight.data.normal_(0, 5632**-0.5)
        for m in [1, 4, 8, 512]:
            x = torch.randn(m, 5632, device=device, dtype=torch.bfloat16)
            ref = F.linear(x.float(), gate.weight.float())
            out, _ = gate(x)
            assert out.dtype == torch.float32
            maxd = (ref - out).abs().max().item()
            assert maxd < 5e-4, f"GateLinear M={m} maxd={maxd}"
            print(f"  PASS 3: GateLinear M={m:3d}: dtype={out.dtype} max_abs_diff={maxd:.2e}")

        # 4. Target lm_head stays BF16 unquantized; NVFP4 draft lm_head (full + FR-Spec 96K)
        target_head = ParallelLMHead(
            131072,
            5632,
            params_dtype=torch.bfloat16,
            quant_config=qcfg,
            prefix="language_model.lm_head",
        ).to(device)
        assert isinstance(target_head.quant_method, UnquantizedLinearMethod)
        target_head.weight.data.normal_(0, 5632**-0.5)
        lp = LogitsProcessor(131072)
        assert lp.head_dtype == torch.float32

        x1 = torch.randn(1, 5632, device=device, dtype=torch.bfloat16)
        x4 = torch.randn(4, 5632, device=device, dtype=torch.bfloat16)
        ref4 = lp(target_head, x4)
        assert ref4.dtype == torch.float32

        dhead = quantized_lm_head_copy(target_head, "nvfp4")
        out1 = lp(dhead, x1)
        out4 = lp(dhead, x4)
        assert out1.dtype == torch.float32 and out4.dtype == torch.float32
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = lp(dhead, x1)
        g.replay()
        torch.cuda.synchronize()
        cos = F.cosine_similarity(ref4.reshape(-1), out4.reshape(-1), dim=0).item()
        assert cos > 0.99, f"NVFP4 draft lm_head cos={cos}"
        print(f"  PASS 4a: draft lm_head (nvfp4 full): cos={cos:.6f}, dtype={out4.dtype}")

        sub_ids = torch.arange(0, 98304, dtype=torch.int64)
        fr_head = reduced_quantized_lm_head_copy(
            target_head, "nvfp4", token_ids=sub_ids
        )
        top_toks, top_probs = lp.get_top_tokens_and_confidence(fr_head, x1)
        assert top_toks.shape == (1,) and top_probs.shape == (1,)
        assert 0 <= int(top_toks.item()) < 98304
        print("  PASS 4b: FR-Spec reduced NVFP4 draft lm_head + top_tokens_and_confidence")

        # 5. torch.compile(dynamic=True, fullgraph=True) single graph across M=4..512
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        @torch.compile(dynamic=True, fullgraph=True)
        def compiled_wqkv(x):
            return wqkv(x)[0]

        for m in [4, 8, 16, 64, 512]:
            xm = torch.randn(m, 5632, device=device, dtype=torch.bfloat16)
            torch._dynamo.mark_dynamic(xm, 0)
            ym = compiled_wqkv(xm)
            assert ym.shape == (m, 7680)
        unique_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        assert unique_graphs == 1, f"Expected 1 graph, got {unique_graphs}"
        print(f"  PASS 5: torch.compile(dynamic=True, fullgraph=True) unique_graphs={unique_graphs}")

        # 6. Default-OFF check
        for k in (
            "VLLM_MISTRAL5_ONLINE_MXFP8",
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE",
            "VLLM_MISTRAL5_SM121_ROUTER_BF16",
            "VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT",
        ):
            os.environ.pop(k, None)
        stock_lin = ReplicatedLinear(
            5632, 1536, bias=False, quant_config=qcfg, prefix="model.layers.0.mlp.down"
        )
        assert isinstance(stock_lin.quant_method, UnquantizedLinearMethod)
        stock_gate = GateLinear(
            5632,
            512,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix="model.layers.12.mlp.gate",
        )
        assert stock_gate.weight.dtype == torch.float32 and not stock_gate.allow_ll_bf16_gemm
        print("  PASS 6: All flags unset -> stock BF16 linear + FP32 GateLinear")

    print("\nALL 8-BIT MXFP8 + ROUTER + NVFP4 DRAFT HEAD TESTS PASSED!")


if __name__ == "__main__":
    main()
