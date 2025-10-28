import torch
from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer

class GenerateReward:
    def __init__(self, device):
        self.ckpt_path = "./reward_weight/HPS_v2.1_compressed.pt"
        self.model, self.preprocess_train, self.preprocess_val = create_model_and_transforms(
            'ViT-H-14',
            pretrained='laion2b_s32b_b79k',
            precision='amp',
            device=device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False
        )

        checkpoint = torch.load(self.ckpt_path, map_location='cpu')
        self.model.load_state_dict(checkpoint['state_dict'])
        for param in self.model.parameters():
            param.requires_grad = False

        self.tokenizer = get_tokenizer('ViT-H-14')
        self.model = self.model.to(device)
        self.model.eval()

    @property
    def __name__(self):
        return 'GenerateReward'


    def __call__(self, prompts, images, **kwargs):
        # image_list is a list of PIL image
        device = list(self.model.parameters())[0].device
        result = []
        for i, (prompt, image) in enumerate(zip(prompts, images)):

            with torch.no_grad():
                # Process the image
                image = self.preprocess_val(image).unsqueeze(0).to(device=device, non_blocking=True)
                # Process the prompt
                text = self.tokenizer([prompt]).to(device=device, non_blocking=True)
                # Calculate the HPS
                with torch.amp.autocast(device_type='cuda'):
                    outputs = self.model(image, text)
                    image_features, text_features = outputs["image_features"], outputs["text_features"]
                    logits_per_image = image_features @ text_features.T

                    hps_score = torch.diagonal(logits_per_image).cpu().numpy()
            result.append(hps_score[0])

        return result