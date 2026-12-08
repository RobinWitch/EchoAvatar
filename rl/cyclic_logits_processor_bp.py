"""Body-part cyclic motion token logits processor for vLLM v1.

Enforces an 18-codebook generation cycle (`use_motion_rvq_num * 3`) at every timestep:
lower (6 codebooks) -> upper (6 codebooks) -> hands (6 codebooks).
"""

import os
from functools import partial

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class CyclicMotionTokenProcessorV1_BP(AdapterLogitsProcessor):
    """vLLM v1 periodic motion-token constraint processor across 3 body parts x 6 RVQ layers."""

    _nb_code: int = int(os.environ.get("MOTION_NB_CODE", 512))
    _use_motion_rvq_num: int = int(os.environ.get("MOTION_RVQ_NUM", 6))
    _total_rvq_num: int = _use_motion_rvq_num * 3
    _motion_vocab_start_index: int = int(os.environ.get("MOTION_VOCAB_START_INDEX", 156690))

    def __init__(self, vllm_config, device: torch.device, is_pin_memory: bool):
        super().__init__(vllm_config, device, is_pin_memory)
        self.device = device
        self.vllm_config = vllm_config
        self.is_pin_memory = is_pin_memory
        self._codebook_ranges: list[tuple[int, int]] = []
        for q in range(self._total_rvq_num):
            start = self._motion_vocab_start_index + q * self._nb_code
            end = start + self._nb_code
            self._codebook_ranges.append((start, end))

    def new_req_logits_processor(self, params: SamplingParams):
        def _mask_logits(output_ids: list[int], logits_row: torch.Tensor) -> torch.Tensor:
            step = len(output_ids)
            current_quantizer_idx = step % self._total_rvq_num
            start_token_id, end_token_id = self._codebook_ranges[current_quantizer_idx]
            neg_inf = float("-inf")
            if start_token_id > 0:
                logits_row[:start_token_id] = neg_inf
            if end_token_id < logits_row.shape[-1]:
                logits_row[end_token_id:] = neg_inf
            return logits_row

        return _mask_logits

    def is_argmax_invariant(self) -> bool:
        return False

    @classmethod
    def configure(cls, nb_code: int, use_motion_rvq_num: int, motion_vocab_start_index: int):
        cls._nb_code = nb_code
        cls._use_motion_rvq_num = use_motion_rvq_num
        cls._total_rvq_num = use_motion_rvq_num * 3
        cls._motion_vocab_start_index = motion_vocab_start_index

        cls._codebook_ranges = []
        for q in range(cls._total_rvq_num):
            start = motion_vocab_start_index + q * nb_code
            end = start + nb_code
            cls._codebook_ranges.append((start, end))

        print(
            f"CyclicMotionTokenProcessorV1_BP configured: nb_code={nb_code}, "
            f"rvq_num={use_motion_rvq_num}, total_rvq_num={cls._total_rvq_num}, "
            f"start_index={motion_vocab_start_index}"
        )

    @classmethod
    def get_config(cls) -> dict:
        return {
            "nb_code": cls._nb_code,
            "use_motion_rvq_num": cls._use_motion_rvq_num,
            "total_rvq_num": cls._total_rvq_num,
            "motion_vocab_start_index": cls._motion_vocab_start_index,
        }


def create_vllm_with_cyclic_processor_bp(
    model_path: str,
    nb_code: int = 512,
    use_motion_rvq_num: int = 6,
    motion_vocab_start_index: int = 156690,
    gpu_memory_utilization: float = 0.6,
    **llm_kwargs,
):
    """Create a standalone vLLM instance configured with `CyclicMotionTokenProcessorV1_BP`."""
    from vllm import LLM

    CyclicMotionTokenProcessorV1_BP.configure(
        nb_code=nb_code,
        use_motion_rvq_num=use_motion_rvq_num,
        motion_vocab_start_index=motion_vocab_start_index,
    )
    return LLM(
        model=model_path,
        gpu_memory_utilization=gpu_memory_utilization,
        logits_processors=[CyclicMotionTokenProcessorV1_BP],
        **llm_kwargs,
    )


if __name__ == "__main__":
    CyclicMotionTokenProcessorV1_BP.configure(
        nb_code=512,
        use_motion_rvq_num=6,
        motion_vocab_start_index=156690,
    )
    print(f"Config: {CyclicMotionTokenProcessorV1_BP.get_config()}")

    class MockConfig:
        pass

    processor = CyclicMotionTokenProcessorV1_BP(MockConfig(), torch.device("cpu"), False)
    output_ids: list[int] = []
    req_lp = processor.new_req_logits_processor(SamplingParams())
    processor.req_info[0] = partial(req_lp, output_ids)

    vocab_size = 200000
    for step in range(24):
        logits = torch.zeros(1, vocab_size)
        modified_logits = processor.apply(logits)
        valid_indices = torch.where(modified_logits[0] > float("-inf"))[0]
        expected_start = 156690 + (step % 18) * 512
        assert valid_indices.min().item() == expected_start
        assert valid_indices.max().item() == expected_start + 511
        output_ids.append(expected_start)
    print("CyclicMotionTokenProcessorV1_BP self-test passed!")
