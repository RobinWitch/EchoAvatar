import os
import random
from typing import Any, Callable, Optional, Union

import numpy as np
from datasets import load_dataset, load_from_disk
from torch.utils.data import Dataset
from torchtune.data._messages import OpenAIToMessages, ShareGPTToMessages
from torchtune.datasets._packed import PackedDataset
from torchtune.datasets._sft import SFTDataset, SFTTransform
from torchtune.modules.transforms import Transform
from torchtune.modules.transforms.tokenizers import ModelTokenizer


def _load_split_dataset(source: str, split: str, **load_dataset_kwargs: Any):
    """Load a dataset split from either a Hugging Face Hub/Parquet repo or a local save_to_disk directory."""
    if os.path.isdir(source):
        if os.path.exists(os.path.join(source, "dataset_dict.json")):
            ds_dict = load_from_disk(source)
            return ds_dict[split]
        split_dir = os.path.join(source, split)
        if os.path.isdir(split_dir) and os.path.exists(os.path.join(split_dir, "state.json")):
            return load_from_disk(split_dir)
    return load_dataset(source, split=split, **load_dataset_kwargs)


def select_rvq_motion_tokens(motion_list: list[str], use_rvq_num: int) -> list[str]:
    """Keep the first `use_rvq_num` RVQ layers from each 6-layer body-part RVQ group."""
    return [tok for i, tok in enumerate(motion_list) if (i % 6) < use_rvq_num]


def select_rvq_audio_tokens(audio_list: list[str], use_rvq_num: int) -> list[str]:
    """Keep the first `use_rvq_num` RVQ layers from each 2-layer EnCodec RVQ group."""
    return [tok for i, tok in enumerate(audio_list) if (i % 2) < use_rvq_num]


def replace_audio_tokens_cascade(
    audio_list: list[str], n: int, nb_code: int = 1024, rvq_num: int = 1
) -> list[str]:
    """Hierarchical token corruption for audio RVQ groups."""
    new_list = audio_list.copy()
    num_groups = len(audio_list) // rvq_num
    if num_groups == 0:
        return new_list

    if n > 0:
        num_groups_to_replace = num_groups // n
    elif n < 0:
        num_groups_to_replace = random.randint(0, num_groups // (-n))
    else:
        raise ValueError(f"Unsupported corruption rate parameter: {n}")

    if num_groups_to_replace == 0:
        return new_list

    groups_to_replace = random.sample(range(num_groups), num_groups_to_replace)
    start_positions = [random.randint(0, rvq_num - 1) for _ in groups_to_replace]

    for group_idx, start_rvq in zip(groups_to_replace, start_positions):
        for rvq_idx in range(start_rvq, rvq_num):
            idx = group_idx * rvq_num + rvq_idx
            if idx < len(new_list):
                base = int(new_list[idx][8:12]) // nb_code * nb_code
                new_number = random.randint(0, nb_code - 1) + base
                new_list[idx] = f"<|audio_{new_number:04d}|>"

    return new_list


def replace_audio_tokens(
    audio_list: list[str],
    n: int,
    nb_code: int = 1024,
    rvq_num: int = 1,
    use_cascade_corrupt: bool = False,
) -> list[str]:
    if use_cascade_corrupt:
        return replace_audio_tokens_cascade(audio_list, n, nb_code, rvq_num)

    new_list = audio_list.copy()
    if n > 0:
        num_to_replace = len(audio_list) // n
    elif n < 0:
        num_to_replace = random.randint(0, len(audio_list) // (-n))
    else:
        raise ValueError(f"Unsupported corruption rate parameter: {n}")

    indices_to_replace = random.sample(range(len(audio_list)), num_to_replace)
    for idx in indices_to_replace:
        base = int(new_list[idx][8:12]) // nb_code * nb_code
        new_number = random.randint(0, nb_code - 1) + base
        new_list[idx] = f"<|audio_{new_number:04d}|>"
    return new_list


def replace_motion_tokens_cascade(
    motion_list: list[str], n: int, nb_code: int = 512, rvq_num: int = 6
) -> list[str]:
    """Hierarchical token corruption for motion RVQ groups."""
    new_list = motion_list.copy()
    num_groups = len(motion_list) // rvq_num
    if num_groups == 0:
        return new_list

    if n > 0:
        num_groups_to_replace = num_groups // n
    elif n < 0:
        num_groups_to_replace = random.randint(0, num_groups // (-n))
    else:
        raise ValueError(f"Unsupported corruption rate parameter: {n}")

    if num_groups_to_replace == 0:
        return new_list

    groups_to_replace = random.sample(range(num_groups), num_groups_to_replace)
    start_positions = [random.randint(0, rvq_num - 1) for _ in groups_to_replace]

    for group_idx, start_rvq in zip(groups_to_replace, start_positions):
        for rvq_idx in range(start_rvq, rvq_num):
            idx = group_idx * rvq_num + rvq_idx
            if idx < len(new_list):
                base = int(new_list[idx][9:13]) // nb_code * nb_code
                new_number = random.randint(0, nb_code - 1) + base
                new_list[idx] = f"<|motion_{new_number:04d}|>"

    return new_list


def replace_motion_tokens(
    motion_list: list[str],
    n: int,
    nb_code: int = 512,
    rvq_num: int = 6,
    use_cascade_corrupt: bool = False,
) -> list[str]:
    if use_cascade_corrupt:
        return replace_motion_tokens_cascade(motion_list, n, nb_code, rvq_num)

    new_list = motion_list.copy()
    if n > 0:
        num_to_replace = len(motion_list) // n
    elif n < 0:
        num_to_replace = random.randint(0, len(motion_list) // (-n))
    else:
        raise ValueError(f"Unsupported corruption rate parameter: {n}")

    indices_to_replace = random.sample(range(len(motion_list)), num_to_replace)
    for idx in indices_to_replace:
        base = int(new_list[idx][9:13]) // nb_code * nb_code
        new_number = random.randint(0, nb_code - 1) + base
        new_list[idx] = f"<|motion_{new_number:04d}|>"

    return new_list


class NTPEncodecRVQDataset(Dataset):
    """Stage 1 next-token prediction dataset for initializing audio and body-part motion token embeddings."""

    def __init__(
        self,
        *,
        tokenizer: ModelTokenizer,
        source: str,
        message_transform: Transform,
        split: str = "train",
        filter_fn: Optional[Callable] = None,
        filter_kwargs: Optional[dict[str, Any]] = None,
        audio_text_column: str = "text",
        motion_text_column: str = "text",
        repeat_factor: int = 200,
        cutoff_audio_length: int = 600,
        cutoff_motion_length: int = 180,
        audio_stride: int = 20,
        motion_stride: int = 6,
        use_motion_rvq_num: int = 6,
        use_audio_rvq_num: int = 2,
        **load_dataset_kwargs: dict[str, Any],
    ) -> None:
        self._message_transform = message_transform
        self._model_transform = tokenizer

        self._data = _load_split_dataset(source, split=split, **load_dataset_kwargs)
        if filter_fn is not None:
            if filter_kwargs is None:
                filter_kwargs = {}
            self._data = self._data.filter(filter_fn, **filter_kwargs)

        self.audio_text_column = audio_text_column
        self.motion_text_column = motion_text_column
        self.repeat_factor = repeat_factor
        self.cutoff_audio_length = cutoff_audio_length
        self.cutoff_motion_length = cutoff_motion_length
        self.audio_stride = audio_stride
        self.motion_stride = motion_stride

        self.pair_num = len(self._data) // 2
        self.single_data_num = len(self._data) // 4
        if self.single_data_num == 0:
            raise ValueError("Dataset is too small to form 4-way (audio, lower, upper, hands) entries.")

        self._prepare_sample = SFTTransform(
            message_transform=self._message_transform,
            model_transform=self._model_transform,
        )
        self.use_motion_rvq_num = use_motion_rvq_num
        self.use_audio_rvq_num = use_audio_rvq_num

    def __len__(self) -> int:
        return len(self._data) * self.repeat_factor

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._data[index % self.pair_num]
        if sample["type"] == "lower_motion_token":
            token_len = self.cutoff_motion_length
            sample_column = self.motion_text_column
            base_idx = index % self.single_data_num
            sample_motion_lower = self._data[base_idx + self.single_data_num][sample_column]
            sample_motion_upper = self._data[base_idx + self.single_data_num * 2][sample_column]
            sample_motion_hands = self._data[base_idx + self.single_data_num * 3][sample_column]

            rand_range = max(1, len(sample_motion_lower) - token_len + 1)
            start_idx = (np.random.randint(0, rand_range) // self.motion_stride) * self.motion_stride
            end_idx = min(start_idx + token_len, len(sample_motion_lower))
            sample_cut_lower = sample_motion_lower[start_idx:end_idx]
            sample_cut_upper = sample_motion_upper[start_idx:end_idx]
            sample_cut_hands = sample_motion_hands[start_idx:end_idx]

            sample_cut = []
            num_frames = 30
            for i in range(num_frames):
                for j in range(6):
                    if i * 6 + j < len(sample_cut_lower):
                        sample_cut.append(sample_cut_lower[i * 6 + j])
                for j in range(6):
                    if i * 6 + j < len(sample_cut_upper):
                        sample_cut.append(sample_cut_upper[i * 6 + j])
                for j in range(6):
                    if i * 6 + j < len(sample_cut_hands):
                        sample_cut.append(sample_cut_hands[i * 6 + j])
            sample_cut = select_rvq_motion_tokens(sample_cut, self.use_motion_rvq_num)
        elif sample["type"] == "audio_token":
            token_len = self.cutoff_audio_length
            sample_tokens = sample[self.audio_text_column]
            rand_range = max(1, len(sample_tokens) - token_len + 1)
            start_idx = (np.random.randint(0, rand_range) // self.audio_stride) * self.audio_stride
            end_idx = min(start_idx + token_len, len(sample_tokens))
            sample_cut = sample_tokens[start_idx:end_idx]
            sample_cut = select_rvq_audio_tokens(sample_cut, self.use_audio_rvq_num)
        else:
            raise ValueError(f"Unsupported sample type: {sample['type']}")

        tokens = self._model_transform.encode("".join(sample_cut))
        mask = [False] * len(tokens)
        labels = list(np.where(mask[1:], -100, tokens[1:]))
        labels.append(-100)
        return {"tokens": tokens, "mask": mask, "labels": labels}


def ntp_dataset_encodec_rvq(
    tokenizer: ModelTokenizer,
    *,
    source: str,
    conversation_style: str = "openai",
    train_on_input: bool = False,
    new_system_prompt: Optional[str] = None,
    packed: bool = False,
    filter_fn: Optional[Callable] = None,
    split: str = "train",
    audio_text_column: str = "text",
    motion_text_column: str = "text",
    repeat_factor: int = 10,
    cutoff_audio_length: int = 600,
    cutoff_motion_length: int = 180,
    audio_stride: int = 20,
    motion_stride: int = 6,
    use_motion_rvq_num: int = 6,
    use_audio_rvq_num: int = 2,
    **load_dataset_kwargs: dict[str, Any],
) -> Union[SFTDataset, PackedDataset]:
    if conversation_style == "sharegpt":
        message_transform = ShareGPTToMessages(
            train_on_input=train_on_input,
            column_map={"conversations": "conversations"},
            new_system_prompt=new_system_prompt,
        )
    elif conversation_style == "openai":
        message_transform = OpenAIToMessages(
            train_on_input=train_on_input,
            column_map={"messages": "messages"},
            new_system_prompt=new_system_prompt,
        )
    else:
        raise ValueError(f"Unsupported conversation style: {conversation_style}")

    ds = NTPEncodecRVQDataset(
        tokenizer=tokenizer,
        source=source,
        message_transform=message_transform,
        split=split,
        filter_fn=filter_fn,
        audio_text_column=audio_text_column,
        motion_text_column=motion_text_column,
        repeat_factor=repeat_factor,
        cutoff_audio_length=cutoff_audio_length,
        cutoff_motion_length=cutoff_motion_length,
        audio_stride=audio_stride,
        motion_stride=motion_stride,
        use_motion_rvq_num=use_motion_rvq_num,
        use_audio_rvq_num=use_audio_rvq_num,
        **load_dataset_kwargs,
    )

    if packed:
        if tokenizer.max_seq_len is None:
            raise ValueError("PackedDataset requires a max_seq_len to be set on the tokenizer.")
        return PackedDataset(ds, max_seq_len=tokenizer.max_seq_len)
    return ds


class SFTEncodecRVQDataset(Dataset):
    """Stage 2 audio-to-motion SFT dataset with body-part RVQ interleaving and context corruption."""

    def __init__(
        self,
        *,
        tokenizer: ModelTokenizer,
        source: str,
        message_transform: Transform,
        split: str = "train",
        filter_fn: Optional[Callable] = None,
        filter_kwargs: Optional[dict[str, Any]] = None,
        audio_text_column: str = "text",
        motion_text_column: str = "text",
        repeat_factor: int = 10,
        cutoff_audio_length: int = 600,
        cutoff_motion_length: int = 180,
        audio_stride: int = 20,
        motion_stride: int = 6,
        audio_corrupt: int = 0,
        motion_corrupt: int = 0,
        use_motion_rvq_num: int = 6,
        use_audio_rvq_num: int = 2,
        nb_code: int = 512,
        **load_dataset_kwargs: dict[str, Any],
    ) -> None:
        self._message_transform = message_transform
        self._model_transform = tokenizer
        self.use_cascade_corrupt = load_dataset_kwargs.pop("use_cascade_corrupt", False)

        self._data = _load_split_dataset(source, split=split, **load_dataset_kwargs)
        if filter_fn is not None:
            if filter_kwargs is None:
                filter_kwargs = {}
            self._data = self._data.filter(filter_fn, **filter_kwargs)

        self.audio_text_column = audio_text_column
        self.motion_text_column = motion_text_column
        self.repeat_factor = repeat_factor
        self.cutoff_audio_length = cutoff_audio_length
        self.cutoff_motion_length = cutoff_motion_length
        self.audio_stride = audio_stride
        self.motion_stride = motion_stride
        self.audio_corrupt = audio_corrupt
        self.motion_corrupt = motion_corrupt
        self.use_motion_rvq_num = use_motion_rvq_num
        self.use_audio_rvq_num = use_audio_rvq_num
        self.nb_code = nb_code

        self.pair_num = len(self._data) // 4
        if self.pair_num == 0:
            raise ValueError("Dataset is too small to form 4-way (audio, lower, upper, hands) pairs.")

        self._prepare_sample = SFTTransform(
            message_transform=self._message_transform,
            model_transform=self._model_transform,
        )

    def __len__(self) -> int:
        return len(self._data) * self.repeat_factor

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = index % self.pair_num
        sample_audio = self._data[idx]
        sample_motion_lower = self._data[idx + self.pair_num]
        sample_motion_upper = self._data[idx + self.pair_num * 2]
        sample_motion_hands = self._data[idx + self.pair_num * 3]

        audio_tokens = sample_audio[self.audio_text_column]
        lower_tokens = sample_motion_lower[self.motion_text_column]
        upper_tokens = sample_motion_upper[self.motion_text_column]
        hands_tokens = sample_motion_hands[self.motion_text_column]

        rand_range = max(1, len(audio_tokens) - self.cutoff_audio_length + 1)
        audio_start_idx = (np.random.randint(0, rand_range) // self.audio_stride) * self.audio_stride
        audio_end_idx = min(audio_start_idx + self.cutoff_audio_length, len(audio_tokens))
        audio_cut = audio_tokens[audio_start_idx:audio_end_idx]

        motion_start_idx = (audio_start_idx // self.audio_stride) * self.motion_stride
        motion_end_idx = motion_start_idx + self.cutoff_motion_length

        lower_cut = lower_tokens[motion_start_idx:motion_end_idx]
        upper_cut = upper_tokens[motion_start_idx:motion_end_idx]
        hands_cut = hands_tokens[motion_start_idx:motion_end_idx]

        # Interleave lower (6) -> upper (6) -> hands (6) for each 7.5 Hz motion token timestep (30 frames = 4s)
        motion_cut = []
        num_frames = 30
        for i in range(num_frames):
            for j in range(6):
                if i * 6 + j < len(lower_cut):
                    motion_cut.append(lower_cut[i * 6 + j])
            for j in range(6):
                if i * 6 + j < len(upper_cut):
                    motion_cut.append(upper_cut[i * 6 + j])
            for j in range(6):
                if i * 6 + j < len(hands_cut):
                    motion_cut.append(hands_cut[i * 6 + j])

        motion_cut = select_rvq_motion_tokens(motion_cut, self.use_motion_rvq_num)
        audio_cut = select_rvq_audio_tokens(audio_cut, self.use_audio_rvq_num)

        use_motion_corrupt = False
        if self.audio_corrupt != 0:
            audio_cut = replace_audio_tokens(
                audio_cut,
                self.audio_corrupt,
                1024,
                self.use_audio_rvq_num,
                use_cascade_corrupt=self.use_cascade_corrupt,
            )
        if self.motion_corrupt != 0:
            true_motion_cut = motion_cut.copy()
            motion_cut = replace_motion_tokens(
                motion_cut,
                self.motion_corrupt,
                self.nb_code,
                self.use_motion_rvq_num,
                use_cascade_corrupt=self.use_cascade_corrupt,
            )
            use_motion_corrupt = True

        sample = {
            "messages": [
                {"role": "user", "content": "".join(audio_cut)},
                {"role": "assistant", "content": "".join(motion_cut)},
            ]
        }
        return_dict = self._prepare_sample(sample)
        if use_motion_corrupt:
            sample_true = {
                "messages": [
                    {"role": "user", "content": "".join(audio_cut)},
                    {"role": "assistant", "content": "".join(true_motion_cut)},
                ]
            }
            true_dict = self._prepare_sample(sample_true)
            return_dict["labels"] = true_dict["labels"]
        return return_dict


def sft_dataset_encodec_rvq(
    tokenizer: ModelTokenizer,
    *,
    source: str,
    conversation_style: str = "openai",
    train_on_input: bool = False,
    new_system_prompt: Optional[str] = None,
    packed: bool = False,
    filter_fn: Optional[Callable] = None,
    split: str = "train",
    audio_text_column: str = "text",
    motion_text_column: str = "text",
    repeat_factor: int = 10,
    cutoff_audio_length: int = 600,
    cutoff_motion_length: int = 180,
    audio_stride: int = 20,
    motion_stride: int = 6,
    audio_corrupt: int = 0,
    motion_corrupt: int = 0,
    use_motion_rvq_num: int = 6,
    use_audio_rvq_num: int = 2,
    nb_code: int = 512,
    **load_dataset_kwargs: dict[str, Any],
) -> Union[SFTDataset, PackedDataset]:
    if conversation_style == "sharegpt":
        message_transform = ShareGPTToMessages(
            train_on_input=train_on_input,
            column_map={"conversations": "conversations"},
            new_system_prompt=new_system_prompt,
        )
    elif conversation_style == "openai":
        message_transform = OpenAIToMessages(
            train_on_input=train_on_input,
            column_map={"messages": "messages"},
            new_system_prompt=new_system_prompt,
        )
    else:
        raise ValueError(f"Unsupported conversation style: {conversation_style}")

    ds = SFTEncodecRVQDataset(
        tokenizer=tokenizer,
        source=source,
        message_transform=message_transform,
        split=split,
        filter_fn=filter_fn,
        audio_text_column=audio_text_column,
        motion_text_column=motion_text_column,
        repeat_factor=repeat_factor,
        cutoff_audio_length=cutoff_audio_length,
        cutoff_motion_length=cutoff_motion_length,
        audio_stride=audio_stride,
        motion_stride=motion_stride,
        audio_corrupt=audio_corrupt,
        motion_corrupt=motion_corrupt,
        use_motion_rvq_num=use_motion_rvq_num,
        use_audio_rvq_num=use_audio_rvq_num,
        nb_code=nb_code,
        **load_dataset_kwargs,
    )

    if packed:
        if tokenizer.max_seq_len is None:
            raise ValueError("PackedDataset requires a max_seq_len to be set on the tokenizer.")
        return PackedDataset(ds, max_seq_len=tokenizer.max_seq_len)
    return ds
