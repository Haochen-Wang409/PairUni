# Copyright (c) 2023-2024 DeepSeek.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


# check if python version is above 3.10
import sys
from transformers import AutoModelForCausalLM
from janus.models import MultiModalityCausalLM, VLChatProcessor
import torch
from janus.utils.io import load_pil_images
from PIL import Image
import numpy as np


if sys.version_info >= (3, 10):
    print("Python version is above 3.10, patching the collections module.")
    # Monkey patch collections
    import collections
    import collections.abc

    for type_name in collections.abc.__all__:
        setattr(collections, type_name, getattr(collections.abc, type_name))

def load_janus(device, checkpoint):
    vl_chat_processor = VLChatProcessor.from_pretrained(checkpoint)
    tokenizer = vl_chat_processor.tokenizer

    vl_gpt = AutoModelForCausalLM.from_pretrained(
        checkpoint, trust_remote_code=True
    )

    # Convert model to bfloat16 before moving to device
    vl_gpt = vl_gpt.to(torch.bfloat16).to(device).eval()

    return vl_chat_processor, tokenizer, vl_gpt


def generate_text(vl_chat_processor, tokenizer, model, image, question, device):
    conversation = [
        {
            "role": "<|User|>",
            "content": f"<image_placeholder>{question}",
            "images": [image],
        },
        {"role": "<|Assistant|>", "content": ""},
    ]
    
    # load images and prepare for inputs
    if not isinstance(image, Image.Image):
        pil_images = load_pil_images(conversation)
    else:
        pil_images = [image]

    prepare_inputs = vl_chat_processor(
        conversations=conversation, images=pil_images, force_batchify=True
    ).to(device)

    # run image encoder to get the image embeddings
    inputs_embeds = model.prepare_inputs_embeds(**prepare_inputs)

    # run the model to get the response
    outputs = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=prepare_inputs.attention_mask,
        pad_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=1024,
        do_sample=False,
        use_cache=True,
    )

    text = tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)

    return text

@torch.inference_mode()
def generate_image(model, vl_chat_processor, ann, batch_size, device, args):
    # Fixed hyperparameters for Janus generation
    cfg_weight = 5.0
    image_token_num_per_image = 576
    img_size = 384
    patch_size = 16
    temperature = 1.0

    with torch.inference_mode():
        conversation = [
            {"role": "User", "content": ann["prompt"]},
            {"role": "Assistant", "content": ""},
        ]

        sft_format = vl_chat_processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=vl_chat_processor.sft_format,
            system_prompt="",
        )

        prompt = sft_format + vl_chat_processor.image_start_tag

        # Prepare input tokens
        input_ids = vl_chat_processor.tokenizer.encode(prompt)
        input_ids = torch.LongTensor(input_ids).to(device)

        # Prepare conditional and unconditional tokens
        tokens = torch.zeros((batch_size * 2, len(input_ids)), dtype=torch.int, device=device)
        for i in range(batch_size * 2):
            tokens[i, :] = input_ids
            if i % 2 != 0:  # Unconditional version
                tokens[i, 1:-1] = vl_chat_processor.pad_id

        # Get input embeddings
        inputs_embeds = model.language_model.get_input_embeddings()(tokens)

        # Initialize generated tokens
        generated_tokens = torch.zeros((batch_size, image_token_num_per_image), dtype=torch.int, device=device)

        # Generate tokens autoregressively
        for i in range(image_token_num_per_image):
            outputs = model.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=outputs.past_key_values if i != 0 else None
            )
            hidden_states = outputs.last_hidden_state

            # Get logits from generation head
            logits = model.gen_head(hidden_states[:, -1, :])
            logit_cond = logits[0::2, :]
            logit_uncond = logits[1::2, :]

            # Apply classifier-free guidance
            logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
            probs = torch.softmax(logits / temperature, dim=-1)

            # Sample next token
            next_token = torch.multinomial(probs, num_samples=1)
            generated_tokens[:, i] = next_token.squeeze(dim=-1)

            # Prepare next input embeddings
            next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
            img_embeds = model.prepare_gen_img_embeds(next_token)
            inputs_embeds = img_embeds.unsqueeze(dim=1)

        # Decode the generated tokens into images
        images = model.gen_vision_model.decode_code(
            generated_tokens.to(dtype=torch.int),
            shape=[batch_size, 8, img_size // patch_size, img_size // patch_size]
        )

        images = images.to(torch.float32).cpu().numpy()
        images = np.transpose(images, (0, 2, 3, 1))
        images = np.clip((images + 1) / 2 * 255, 0, 255).astype(np.uint8)

        visual_img = np.zeros((batch_size, img_size, img_size, 3), dtype=np.uint8)
        visual_img[:, :, :] = images

        return visual_img
