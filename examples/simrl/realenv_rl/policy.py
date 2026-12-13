# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Synchronous Transformers rollout and FSDP2 full-parameter updates."""

import math
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .gspo import loss_and_slope
from .rollout import Turn


class Distributed:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("AppWorld policy needs CUDA")
        self.rank = int(os.environ.get("RANK", "0"))
        self.size = int(os.environ.get("WORLD_SIZE", "1"))
        self.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(self.device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("AppWorld policy needs a BF16-capable CUDA device")
        if self.size > 1:
            dist.init_process_group("nccl", device_id=self.device)

    def gather(self, item):
        if self.size == 1:
            return [item]
        result = [None] * self.size
        dist.all_gather_object(result, item)
        return result

    def max(self, value):
        if self.size == 1:
            return value
        tensor = torch.tensor(value, dtype=torch.int64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return int(tensor.item())

    def barrier(self):
        if self.size > 1:
            dist.barrier()

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()


class Policy:
    def __init__(self, args, runtime, *, training=None):
        from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

        self.args, self.runtime = args, runtime
        self.tokenizer = AutoTokenizer.from_pretrained(args.policy, local_files_only=True)
        if training is None:
            training = not args.evaluate
        # Keep FP32 master parameters for small full-parameter RL updates.
        self.model = AutoModelForImageTextToText.from_pretrained(
            args.policy,
            dtype=torch.float32 if training else torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        if self.model.config.model_type != "qwen3_5":
            raise ValueError("Expected the local Qwen3.5-9B checkpoint")
        if training:
            self.model.requires_grad_(True)
            # The text-only policy never invokes the vision branch.
            self.model.model.visual.requires_grad_(False)
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        if runtime.size > 1:
            self._shard()
        else:
            self.model.to(runtime.device)
        self.model.eval()
        self.stop = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self.tokenizer.convert_ids_to_tokens(self.stop) != "<|im_end|>":
            raise RuntimeError("The tokenizer has no Qwen <|im_end|> token")
        self.dummy = self.prompt([{"role": "user", "content": "Reply with one JSON object."}])
        self.generation = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            eos_token_id=self.stop,
            pad_token_id=self.stop,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
        )

    def _shard(self):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh("cuda", (self.runtime.size,))
        mixed = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        language = self.model.model.language_model
        for module in [language.embed_tokens, *language.layers, self.model.lm_head]:
            fully_shard(module, mesh=mesh, mp_policy=mixed, reshard_after_forward=True)
        fully_shard(self.model, mesh=mesh, mp_policy=mixed, reshard_after_forward=True)

    def _precision(self):
        if self.runtime.size > 1:
            return nullcontext()
        return torch.autocast("cuda", dtype=torch.bfloat16)

    def prompt(self, messages):
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=self.args.thinking,
            return_dict=True,
        )["input_ids"]

    def any_active(self, active):
        return bool(self.runtime.max(int(active)))

    def sample(self, prompt):
        self.model.eval()
        ids = torch.tensor([prompt if prompt is not None else self.dummy], device=self.runtime.device)
        config = self.generation
        if prompt is None:
            # A completed rank participates in collectives but samples only one token.
            config = self.generation.to_dict()
            config["max_new_tokens"] = 1
            from transformers import GenerationConfig

            config = GenerationConfig(**config)
        with torch.no_grad(), self._precision():
            result = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=config,
                synced_gpus=self.runtime.size > 1,
            )
        if prompt is None:
            return None, "", False
        output = result[0, ids.shape[1] :].tolist()
        stopped = bool(output and output[-1] == self.stop)
        text = self.tokenizer.decode(output[:-1] if stopped else output, skip_special_tokens=False)
        return Turn(prompt, output), text, stopped

    def _logprob_sum(self, turn):
        outputs = torch.tensor(turn.tokens, device=self.runtime.device)
        tokens = torch.tensor(
            [turn.prompt + turn.tokens[:-1]],
            device=self.runtime.device,
        )
        with self._precision():
            logits = self.model(
                input_ids=tokens,
                use_cache=False,
                logits_to_keep=len(turn.tokens),
            ).logits[0]
        return -F.cross_entropy(logits.float(), outputs, reduction="sum")

    def slot_turns(self, episode):
        count = self.runtime.max(len(episode.turns))
        for index in range(count):
            if index < len(episode.turns):
                yield episode.turns[index], True
            else:
                yield Turn(self.dummy, [self.stop]), False

    @torch.no_grad()
    def means(self, episodes):
        self.model.eval()
        means = []
        for episode in episodes:
            total, tokens = 0.0, 0
            for turn, real in self.slot_turns(episode):
                value = self._logprob_sum(turn)
                if real:
                    total += value.item()
                    tokens += len(turn.tokens)
            means.append(total / tokens if tokens else 0.0)
        return means

    def update(self, episodes, old, advantage, optimizer):
        # With more than one epoch, each epoch re-scores the same fixed old-policy samples.
        current = self.means(episodes)
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        records = []
        for episode, now, before, adv in zip(episodes, current, old, advantage, strict=True):
            loss, slope, ratio = loss_and_slope(now, before, adv, self.args.clip_low, self.args.clip_high)
            if not all(math.isfinite(v) for v in (loss, slope, ratio)):
                raise RuntimeError("Non-finite GSPO loss or likelihood ratio")
            token_count = sum(len(turn.tokens) for turn in episode.turns)
            # FSDP averages gradients across ranks. Divide only by the local group size.
            coefficient = slope / (len(episodes) * max(token_count, 1))
            for turn, real in self.slot_turns(episode):
                value = self._logprob_sum(turn)
                (value * (coefficient if real else 0.0)).backward()
            records.append((loss, ratio))
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        torch.nn.utils.clip_grad_norm_(parameters, self.args.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        return records
