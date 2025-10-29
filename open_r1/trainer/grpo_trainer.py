# Copyright 2025 The HuggingFace Team. All rights reserved.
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

from collections import defaultdict
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data
import transformers
from PIL import Image
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (
    AutoModelForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig

from janus.models import VLChatProcessor
from janus.utils.io import load_pil_images
from rewards.reward_understand import UnderstandReward
from rewards.reward_generate import GenerateReward

if is_peft_available():
    from peft import PeftConfig, get_peft_model


RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class JanusUnifiedRewardTrainer(Trainer):
    def __init__(
            self,
            model: Union[str, PreTrainedModel],
            args: GRPOConfig = None,
            train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
            eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
            processing_class: Optional[PreTrainedTokenizerBase] = None,
            reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
            callbacks: Optional[list[TrainerCallback]] = None,
            optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (
            None, None),
            peft_config: Optional["PeftConfig"] = None,
            attn_implementation: str = "flash_attention_2",
            script_args=None,
    ):
        print(f"### loading model: {model}")

        model_id = model
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
        )

        model.language_model.config._attn_implementation = attn_implementation

        # fix gen_vision_model and vision_model
        for param in model.gen_vision_model.parameters():
            param.requires_grad = False
        for param in model.vision_model.parameters():
            param.requires_grad = False

        # fix gen_aligner and aligner
        for param in model.gen_aligner.parameters():
            param.requires_grad = False
        for param in model.aligner.parameters():
            param.requires_grad = False

        # fix gen_head and gen_embed ???
        for param in model.gen_head.parameters():
            param.requires_grad = False
        for param in model.gen_embed.parameters():
            param.requires_grad = False

        # trainable: llm, (gen_embed, gen_head)

        model.language_model.config.use_cache = False
        model.language_model.gradient_checkpointing_enable()

        if peft_config is not None:
            print(f"### use peft:\n{peft_config}")
            model = get_peft_model(model, peft_config)

        # Reference model
        if is_deepspeed_zero3_enabled() and args.beta != 0:
            print(f"### build refer model: deepspeed and bete {args.beta}")
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True
            )
        elif peft_config is None and args.beta != 0:
            self.ref_model = create_reference_model(model)
        else:
            print(f"### without ref_model")
            self.ref_model = None

        # Processing class
        if processing_class is None:
            processing_class: VLChatProcessor = VLChatProcessor.from_pretrained(model_id)


        def data_collator(features):
            return features


        # jiani: setting the rollout text num and rollout image num
        self.num_generations_text = args.num_generations_text
        self.num_generations_image = args.num_generations_image
        self.beta = args.beta

        model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
        self._metrics = defaultdict(list)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        self.understand_reward_funcs = [UnderstandReward()]
        self.generate_reward_funcs = [GenerateReward(self.accelerator.device)]
        self.model_accepts_loss_kwargs = False

        if self.beta != 0:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
        else:
            self.ref_model = None

        # record image start token id
        self.user_end_token_id = self.processing_class.tokenizer.encode('\n')[1]
        # image start token for generation
        self.image_start_token_id = self.processing_class.tokenizer.encode(self.processing_class.image_start_tag)[1]
        # 576
        self.image_token_num_per_image = args.image_token_num_per_image
        self.cfg_weight = args.cfg_weight
        self.image_gen_temperature = 1.0
        self.img_size = args.img_size
        self.patch_size = args.patch_size


    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]


    def _get_per_token_logps(self, model, input_embeds, text_ids, img_ids, attention_mask):
        def _get_per_token_logps_part(logits, input_ids):
            logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
            input_ids = input_ids[:, 1:]  # (B, L-1), exclude the first input ID since we don't have logits for it

            # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
            per_token_logps = []
            for logits_row, input_ids_row in zip(logits, input_ids):
                log_probs = logits_row.log_softmax(dim=-1)
                token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                per_token_logps.append(token_log_prob)
            return torch.stack(per_token_logps)

        # here, we only compute either text or image loss, so ids of other one could be omitted
        if img_ids is not None:
            # compute logits for image tokens
            hidden_states = model.language_model(inputs_embeds=input_embeds, attention_mask=attention_mask,
                                                 output_hidden_states=True).hidden_states  # (B, L, V)
            last_hidden_states = hidden_states[-1]
            # (text input id, image start token, image input id)
            # text_ids: text input id + image start token
            # img_ids: img_id (image token)
            image_logits = model.gen_head(last_hidden_states[:, -(img_ids.size(1) + 1):, :])  # image prediction

            img_input_ids = torch.cat([img_ids.new_zeros(img_ids.size(0), 1), img_ids],
                                      dim=1)  # cat a random one here, since it is not used in the loss calculation
            per_token_logps_img = _get_per_token_logps_part(image_logits, img_input_ids)  # only calculate image loss
            return torch.cat([
                per_token_logps_img.new_zeros(
                    (per_token_logps_img.size(0), input_embeds.size(1) - per_token_logps_img.size(1) - 1)
                ),  # the return length should be the input length minus 1 (the last token does not need predict)
                per_token_logps_img
            ],
                dim=1)
        else:
            hidden_states = model.language_model(inputs_embeds=input_embeds, attention_mask=attention_mask,
                                                 output_hidden_states=True).hidden_states  # (B, L, V)
            last_hidden_states = hidden_states[-1]
            text_logits = model.language_model.lm_head(last_hidden_states)
            per_token_logps_text = _get_per_token_logps_part(text_logits, text_ids)
            return per_token_logps_text


    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        return inputs


    def get_understand_inputs(self, batches, device, model):
        prepare_inputs = []
        for batch in batches:
            conversation = [
                {"role": "User", "content": f"<image_placeholder>\n{batch['understand_question']}",
                 "images": [batch["understand_image_path"]]},
                {"role": "Assistant", "content": ""},
            ]

            pil_images = load_pil_images(conversation)
            prepare_inputs.append(self.processing_class.process_one(
                conversations=conversation, images=pil_images
            ))
        
        prepare_inputs = self.processing_class.batchify(prepare_inputs).to(device)
        input_embeds = model.prepare_inputs_embeds(**prepare_inputs)

        understand_input_embeds = input_embeds.repeat_interleave(self.num_generations_text, dim=0)
        understand_attention_masks = prepare_inputs.attention_mask.repeat_interleave(self.num_generations_text, dim=0)
        understand_input_ids = prepare_inputs.input_ids.repeat_interleave(self.num_generations_text, dim=0)

        return understand_input_ids, understand_attention_masks, understand_input_embeds


    def get_generate_inputs(self, batches, device):
        generate_inputs = []
        for batch in batches:
            conversation = [
                {"role": "User", "content": batch["generate_prompt"]},
                {"role": "Assistant", "content": ""},
            ]

            generate_inputs.append(self.processing_class.apply_sft_template_for_multi_turn_prompts(
                conversations=conversation,
                sft_format=self.processing_class.sft_format,
                system_prompt="",
            ))

        # add image start token at the end
        prompt_inputs = self.processing_class.tokenizer(
            text=generate_inputs,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=True,
        )

        prompt_ids, attention_mask = prompt_inputs["input_ids"].to(device), prompt_inputs["attention_mask"].to(device)

        # add image start token at the end
        prompt_ids = torch.cat([prompt_ids, prompt_ids.new_full((prompt_ids.size(0), 1), self.image_start_token_id)], dim=1)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))], dim=1)

        # new_generations_image
        prompt_ids = prompt_ids.repeat_interleave(self.num_generations_image, dim=0)
        attention_mask = attention_mask.repeat_interleave(self.num_generations_image, dim=0)

        return prompt_ids, attention_mask


    def infer_text(self, model, device, understand_attention_masks, understand_input_embeds):
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            unwrapped_model.language_model.config.use_cache = False
            unwrapped_model.language_model.gradient_checkpointing_disable()

            understand_completion_ids = unwrapped_model.language_model.generate(
                inputs_embeds=understand_input_embeds,
                attention_mask=understand_attention_masks,
                pad_token_id=self.processing_class.tokenizer.eos_token_id,
                bos_token_id=self.processing_class.tokenizer.bos_token_id,
                eos_token_id=self.processing_class.tokenizer.eos_token_id,
                max_new_tokens=512,
                do_sample=True,
                use_cache=True,
                temperature=1.0
            )

        is_eos = understand_completion_ids == self.processing_class.tokenizer.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        understand_completion_masks = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        return understand_completion_ids, understand_completion_masks


    def infer_image(self, model, generate_input_ids, generate_attention_masks):
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            unwrapped_model.language_model.config.use_cache = False
            unwrapped_model.language_model.gradient_checkpointing_disable()

            generate_inputs_embeds = unwrapped_model.language_model.get_input_embeddings()(generate_input_ids)
            generate_pad_input_embeds = unwrapped_model.language_model.get_input_embeddings()(generate_input_ids.new_full((1, 1), self.processing_class.pad_id))

            # Make cond and uncond inputs embeds and attention mask
            cond_inputs_embeds = generate_inputs_embeds
            cond_attention_mask = generate_attention_masks
            uncond_inputs_embeds = cond_inputs_embeds.clone()
            uncond_inputs_embeds[:, 1:-1] = generate_pad_input_embeds

            inputs_embeds_img = torch.repeat_interleave(cond_inputs_embeds, 2, dim=0)
            inputs_embeds_img[1::2] = uncond_inputs_embeds
            attention_mask_img = torch.repeat_interleave(cond_attention_mask, 2, dim=0)
            attention_mask_img[1::2] = torch.ones_like(attention_mask_img[1::2])

            cur_inputs_embeds_img = inputs_embeds_img
            cur_attention_mask_img = attention_mask_img

            generate_completion_ids = torch.zeros(
                (inputs_embeds_img.shape[0] // 2, self.image_token_num_per_image),
                dtype=torch.int64
            ).cuda()

            for k in range(self.image_token_num_per_image):
                outputs = unwrapped_model.language_model.model(
                    inputs_embeds=cur_inputs_embeds_img,
                    use_cache=True,
                    past_key_values=outputs.past_key_values if k != 0 else None,
                    attention_mask=cur_attention_mask_img
                )

                hidden_states = outputs.last_hidden_state
                logits = unwrapped_model.gen_head(hidden_states[:, -1, :])
                logit_cond = logits[0::2, :]
                logit_uncond = logits[1::2, :]

                logits = logit_uncond + self.cfg_weight * (logit_cond - logit_uncond)
                probs = torch.softmax(logits / self.image_gen_temperature, dim=-1)

                next_token = torch.multinomial(probs, num_samples=1)
                generate_completion_ids[:, k] = next_token.squeeze(dim=-1)

                next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
                img_embeds = unwrapped_model.prepare_gen_img_embeds(next_token)
                cur_inputs_embeds_img = img_embeds.unsqueeze(dim=1)

                cur_attention_mask_img = torch.cat([
                    cur_attention_mask_img,
                    cur_attention_mask_img.new_ones(
                        (cur_attention_mask_img.shape[0], 1),
                        dtype=torch.int
                    )
                ], dim=1)

                del logits, probs, logit_cond, logit_uncond, hidden_states, next_token, img_embeds

        generate_completion_ids = generate_completion_ids.detach()

        return generate_completion_ids, torch.ones_like(generate_completion_ids)


    def get_generated_texts(self, understand_completion_ids, device):
        generate_texts = self.processing_class.tokenizer.batch_decode(understand_completion_ids, skip_special_tokens=True)

        return generate_texts


    def get_generated_images(self, model, generate_completion_ids, device):
        with unwrap_model_for_generation(model.module.gen_vision_model, self.accelerator) as unwrapped_model:
            dec = unwrapped_model.decode_code(generate_completion_ids.to(dtype=torch.int), shape=[generate_completion_ids.shape[0], 8, self.img_size // self.patch_size, self.img_size // self.patch_size])
            dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
            dec = np.clip((dec + 1) / 2 * 255, 0, 255)
            visual_img = np.zeros((generate_completion_ids.shape[0], self.img_size, self.img_size, 3), dtype=np.uint8)
            visual_img[:, :, :] = dec
            images = [Image.fromarray(visual_img[idx]) for idx in range(visual_img.shape[0])]

        return images


    def compute_loss(self, model, batches, return_outputs=False, num_items_in_batch=None):
        device = self.accelerator.device
        loss_dict = {}
        
        ################################ understand ################################
        understand_input_ids, understand_attention_masks, understand_input_embeds = self.get_understand_inputs(batches, device, model)

        torch.set_grad_enabled(False)

        understand_completion_ids, understand_completion_masks = self.infer_text(model, device, understand_attention_masks, understand_input_embeds)

        model.module.language_model.gradient_checkpointing_enable()
        torch.set_grad_enabled(True)

        understand_concat_ids = torch.cat([understand_input_ids, understand_completion_ids], dim=1)
        understand_concat_embeds = torch.cat([understand_input_embeds, model.module.language_model.get_input_embeddings()(understand_completion_ids)], dim=1)
        understand_concat_attention_masks = torch.cat([understand_attention_masks, understand_completion_masks], dim=1)

        per_token_logps = self._get_per_token_logps(
            model=model.module,
            input_embeds=understand_concat_embeds,
            text_ids=understand_concat_ids,
            img_ids=None,
            attention_mask=understand_concat_attention_masks
        )
        
        per_token_logps = per_token_logps[:, understand_input_ids.shape[1] - 1:]

        with torch.inference_mode():
            if self.ref_model is not None:
                self.ref_model.language_model.gradient_checkpointing_enable()
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model,
                    understand_concat_embeds,
                    understand_concat_ids,
                    None,
                    understand_concat_attention_masks
                )
                ref_per_token_logps = ref_per_token_logps[:, understand_input_ids.shape[1] - 1:]
            else:
                ref_per_token_logps = torch.zeros_like(per_token_logps)

        loss_dict['understand'] = {
            'per_token_logps': per_token_logps,
            'ref_per_token_logps': ref_per_token_logps,
            'completion_mask': understand_completion_masks,
        }

        torch.set_grad_enabled(False)

        torch.cuda.empty_cache()

        ################################ generate ################################
        generate_input_ids, generate_attention_masks = self.get_generate_inputs(batches, device)

        torch.set_grad_enabled(False)
        generate_completion_ids, generate_completion_masks = self.infer_image(model, generate_input_ids, generate_attention_masks)

        torch.set_grad_enabled(True)

        generate_concat_embeds = torch.cat([model.module.language_model.get_input_embeddings()(generate_input_ids), model.module.prepare_gen_img_embeds(generate_completion_ids)], dim=1)
        generate_concat_attention_masks = torch.cat([generate_attention_masks, generate_completion_masks], dim=1)

        generate_per_token_logps = self._get_per_token_logps(
            model=model.module,
            input_embeds=generate_concat_embeds,
            text_ids=None,
            img_ids=generate_completion_ids,
            attention_mask=generate_concat_attention_masks
        )

        generate_per_token_logps = generate_per_token_logps[:, generate_input_ids.shape[1] - 1:]

        with torch.inference_mode():
            if self.ref_model is not None:
                self.ref_model.language_model.gradient_checkpointing_enable()
                generate_ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model,
                    input_embeds=generate_concat_embeds,
                    text_ids=None,
                    img_ids=generate_completion_ids,
                    attention_mask=generate_attention_masks
                )
                generate_ref_per_token_logps = generate_ref_per_token_logps[:, generate_input_ids.shape[1] - 1:]
            else:
                generate_ref_per_token_logps = torch.zeros_like(generate_per_token_logps)

        loss_dict['generate'] = {
            'per_token_logps': generate_per_token_logps,
            'ref_per_token_logps': generate_ref_per_token_logps,
            'completion_mask': generate_completion_masks,
        }

        torch.set_grad_enabled(False)

        ################################ reward ################################
        generated_texts = self.get_generated_texts(understand_completion_ids, device) if self.num_generations_text != 0 else None
        generated_images = self.get_generated_images(model, generate_completion_ids, device) if self.num_generations_image != 0 else None
        
        answers = [batch["understand_answer"] for batch in batches for _ in range(self.num_generations_text)]
        prompts = [batch["generate_prompt"] for batch in batches for _ in range(self.num_generations_image)]
        image_paths = [batch["generate_image_path"] for batch in batches for _ in range(self.num_generations_image)]

        # similarity coefficients per sample (from dataset), expanded per generation
        similarities = torch.tensor([batch["similarity"] for batch in batches], dtype=torch.float32, device=device)
        similarities = torch.sqrt(similarities)
        understand_similarity = similarities.repeat_interleave(self.num_generations_text, dim=0) if self.num_generations_text != 0 else torch.empty(0, device=device)
        generate_similarity = similarities.repeat_interleave(self.num_generations_image, dim=0) if self.num_generations_image != 0 else torch.empty(0, device=device)
        
        understand_rewards_per_func = torch.zeros(len(answers), len(self.understand_reward_funcs), device=device)
        for i, (reward_func) in enumerate(self.understand_reward_funcs):
            output_reward_func = reward_func(preds=generated_texts, gts=answers)
            understand_rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)
        understand_rewards = understand_rewards_per_func.sum(dim=1)

        generate_rewards_per_func = torch.zeros(len(prompts), len(self.generate_reward_funcs), device=device)
        for i, (reward_func) in enumerate(self.generate_reward_funcs):
            output_reward_func = reward_func(prompts=prompts, images=generated_images, image_paths=image_paths)
            generate_rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)
        generate_rewards = generate_rewards_per_func.sum(dim=1)

        understand_rewards_grouped = understand_rewards.view(-1, self.num_generations_text)
        understand_mean = understand_rewards_grouped.mean(dim=1)
        understand_std = understand_rewards_grouped.std(dim=1)
        understand_mean = understand_mean.repeat_interleave(self.num_generations_text, dim=0)
        understand_std = understand_std.repeat_interleave(self.num_generations_text, dim=0)
        understand_advantages = (understand_rewards - understand_mean) / (understand_std + 1e-4)
        # apply similarity scaling to advantages
        if understand_advantages.numel() != 0:
            understand_advantages = understand_advantages * understand_similarity

        generate_rewards_grouped = generate_rewards.view(-1, self.num_generations_image)
        generate_mean = generate_rewards_grouped.mean(dim=1)
        generate_std = generate_rewards_grouped.std(dim=1)
        generate_mean = generate_mean.repeat_interleave(self.num_generations_image, dim=0)
        generate_std = generate_std.repeat_interleave(self.num_generations_image, dim=0)
        generate_advantages = (generate_rewards - generate_mean) / (generate_std + 1e-4)
        # apply similarity scaling to advantages and multiply by 2
        if generate_advantages.numel() != 0:
            generate_advantages = generate_advantages * generate_similarity

        advantages = torch.cat([understand_advantages, generate_advantages], dim=0)

        torch.set_grad_enabled(True)

        per_token_logps_list = [loss_dict[key]['per_token_logps'] for key in ['understand', 'generate']]
        ref_per_token_logps_list = [loss_dict[key]['ref_per_token_logps'] for key in ['understand', 'generate']]
        completion_mask_list = [loss_dict[key]['completion_mask'] for key in ['understand', 'generate']]

        max_len = max(x.shape[1] for x in per_token_logps_list)

        def pad_to_max_len(tensor_list, pad_value=0.0):
            return [F.pad(x, (0, max_len - x.shape[1]), value=pad_value) for x in tensor_list]

        per_token_logps = torch.cat(pad_to_max_len(per_token_logps_list), dim=0)  # [B, max_len]
        ref_per_token_logps = torch.cat(pad_to_max_len(ref_per_token_logps_list), dim=0)
        completion_mask = torch.cat(pad_to_max_len(completion_mask_list, pad_value=0.0), dim=0)  # bool mask
        
        per_token_loss = - torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)

        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
        per_token_loss = per_token_loss + self.beta * per_token_kl
        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()
        mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()

        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
        self._metrics["loss"].append(self.accelerator.gather_for_metrics(loss).mean().item())

        completion_length = self.accelerator.gather_for_metrics(loss_dict['understand']['completion_mask'].sum(1)).float().mean().item()
        self._metrics["completion_length"].append(completion_length)

        reward_per_func_understand = self.accelerator.gather_for_metrics(understand_rewards_per_func).mean(0)
        for i, reward_func in enumerate(self.understand_reward_funcs):
            reward_func_name = reward_func.__class__.__name__
            self._metrics[reward_func_name].append(reward_per_func_understand[i].item())

        reward_per_func_generate = self.accelerator.gather_for_metrics(generate_rewards_per_func).mean(0)
        for i, reward_func in enumerate(self.generate_reward_funcs):
            reward_func_name = reward_func.__class__.__name__
            self._metrics[reward_func_name].append(reward_per_func_generate[i].item())
        
        return loss


    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics.clear()
