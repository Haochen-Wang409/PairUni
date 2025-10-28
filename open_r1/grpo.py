from dataclasses import dataclass, field

from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser
from open_r1.trainer import JanusUnifiedRewardTrainer
from open_r1.dataset import PairedDataset


@dataclass
class GRPOConfig(GRPOConfig):
    num_generations_image: int = field(default=1, metadata={"help": "The number of new generations of image to generate"})
    num_generations_text: int = field(default=1,metadata={"help": "The number of new generations of image to generate"})
    image_token_num_per_image: int = field(default=576, metadata={"help": "The number of image tokens to generate"})
    cfg_weight: float = field(default=3.0, metadata={"help": "The cfg weight for image generation"})
    img_size: int = field(default=384, metadata={"help": "The size of the image to generate"})
    patch_size: int = field(default=16, metadata={"help": "The patch size of the image to generate"})



@dataclass
class GRPOScriptArguments(ScriptArguments):
    pair_data_path: str = field(default="")

def main(script_args, training_args, model_args):
    dataset = PairedDataset(pair_data_path=script_args.pair_data_path)

    trainer_cls = JanusUnifiedRewardTrainer

    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=None,
        attn_implementation=model_args.attn_implementation,
        script_args=script_args,
    )

    # Train and push the model to the Hub
    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
