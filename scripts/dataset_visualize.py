import argparse
import os
from os.path import join

import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

from olmo.data.data_formatter import DataFormatter
from olmo.data.dataset import DeterministicDataset
from olmo.data.get_dataset import get_dataset_by_name
from olmo.data.legacy_data_formatter import LegacyDataFormatter
from olmo.html_utils import example_to_html_dict, build_html_table
from olmo.model_configs import SIGLIP2_VISION_BACKBONE
from olmo.models.molmo2.example_preprocessor import Molmo2PreprocessorConfig
from olmo.models.molmo_point.molmo_point_data_formatter import \
    MolmoPointDataFormatter
from olmo.models.molmo_point.molmo_point_example_preprocessor import \
    ImagePreprocessorConfig, MolmoPointPreprocessorConfig
from olmo.models.molmo_point.molmo_point import MolmoPointConfig
from olmo.models.molmo_point.molmo_point_video_preprocessor import \
    VideoPreprocessorConfig as TokIxVideoPreprocessorConfig
from olmo.models.molmo2.molmo2 import Molmo2Config
from olmo.nn.llm import LlmConfig
from olmo.nn.vision_backbone import MolmoVisionBackboneConfig
from olmo.preprocessing.multicrop_preprocessor import (
    MultiCropConfig,
)
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig
from olmo.tokenizer import TokenizerConfig
from olmo.util import prepare_cli_environment, clean_opt


def build_qualitative_table(
    name,
    split,
    n,
    preprocessor,
    shuffle=True,
    show_patches=False,
    show_crops=False,
    asset_cache=None
):
    dataset = get_dataset_by_name(name, split)
    data = DeterministicDataset(dataset, preprocessor, 0)
    if shuffle:
        ix = list(range(len(data)))
        np.random.shuffle(ix)
    else:
        ix = range(n)
    it = (data[i] for i in ix[:n])

    voc = preprocessor.tokenizer

    table = []
    n_images = []
    n_tokens = []
    for ix, ex in enumerate(tqdm(it, total=n)):
        n_tokens.append((ex["target_tokens"] != -1).sum())
        if "images" in ex:
            n_images.append(ex["images"].shape[0])
        else:
            n_images.append(0)
        table.append(example_to_html_dict(ex, preprocessor, show_patches, show_crops,
                                          asset_cache=asset_cache))
    print("Mean num tokens: " + str(np.mean(n_tokens)))
    print("Mean num crops: " + str(np.mean(n_images)))
    return build_html_table(table)


def main():
    parser = argparse.ArgumentParser(prog="Visualize a dataste used in Molmo")
    parser.add_argument("task", help="Task name")
    parser.add_argument(
        "output_dir", default=".", help="Directory to save the visualization"
    )
    parser.add_argument("--model", default="molmo2",
                        help="Model preprocessor to be used")
    parser.add_argument(
        "--output_name", default=None, help="Override the default file name"
    )
    parser.add_argument("--asset_cache")
    parser.add_argument(
        "--debug", action="store_true", help="Turn on tf.data.dataset debugging mode"
    )
    parser.add_argument("--eval", action="store_true", help="Run in eval model")
    parser.add_argument(
        "--inference",
        action="store_true",
        help="Run in inference model (so responses will not be included)",
    )
    parser.add_argument("--tokenizer", default="Qwen/Qwen2-7B", help="Tokenizer to use")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument(
        "--show_patches",
        action="store_true",
        help="Visualize how the patch features are interleaved with the text",
    )
    parser.add_argument(
        "--show_crops",
        action="store_true",
        help="Show the crops used by the preprocessor",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--num_examples", default=10, type=int, help="Number of examples to show"
    )

    # Note preprocessor settings can override through OmegaConf
    args, unknown_args = parser.parse_known_args()
    prepare_cli_environment()

    name = args.task
    output_name = args.output_name if args.output_name is not None else f"{name}.html"

    output_file = join(args.output_dir, output_name.replace("/", "-"))
    print(f"Getting qual. examples for {name}")

    split = args.split
    is_training = not args.eval

    formatter = DataFormatter(
        prompt_templates="uber_model_v2",
        system_prompt="demo_or_style_v2",
    )

    if args.tokenizer == "Qwen/Qwen2-7B":
        llm_config = LlmConfig(tokenizer=TokenizerConfig(args.tokenizer),
                               vocab_size=152064, embedding_size=152064)
    elif args.tokenizer == "Qwen/Qwen3-4B":
        llm_config = LlmConfig(tokenizer=TokenizerConfig(args.tokenizer),
                               vocab_size=151936, embedding_size=151936)
    else:
        raise NotImplementedError(args.tokenizer)

    if args.model == "molmo2":
        model_cfg = Molmo2Config(
            llm=llm_config,
            vision_backbone=MolmoVisionBackboneConfig(vit=SIGLIP2_VISION_BACKBONE),
            data_formatter=formatter,
            mm_preprocessor=Molmo2PreprocessorConfig(
                video=VideoPreprocessorConfig(
                    pooling_h=3,
                    pooling_w=3,
                    time_mode="per-frame-compact",
                    max_frames=128,
                    loading_method="torchcodec_exact",
                    time_sampling=True,
                    frame_sample_mode="uniform_last_frame",
                    max_fps=[2],
                    max_subtitle_tokens=None,
                ),
                image=MultiCropConfig(
                    crop_mode="resize",
                    max_crops=4,
                    max_images=5,
                    max_multi_image_crops=4,
                )
            ),
        )
    elif args.model == "molmo_point":
        model_cfg = MolmoPointConfig(
            data_formatter=MolmoPointDataFormatter(
                prompt_templates=formatter.prompt_templates,
                message_format=formatter.message_format,
                system_prompt=formatter.system_prompt,
                always_start_with_space=formatter.always_start_with_space,
            ),
            llm=llm_config,
            vit=SIGLIP2_VISION_BACKBONE,
            mm_preprocessor=MolmoPointPreprocessorConfig(
                video=TokIxVideoPreprocessorConfig(
                    pooling_h=3,
                    pooling_w=3,
                    max_frames=16,
                    frame_sample_mode="uniform_last_frame",
                    time_sampling=True,
                    loading_method="torchcodec_exact",
                    max_fps=[2],
                ),
                image=ImagePreprocessorConfig(
                    crop_mode="overlap-and-resize-c2",
                    max_crops=4,
                    max_images=6,
                    max_multi_image_crops=4
                ),
            ),
        )
    else:
        raise NotImplementedError(args.model)

    # Update the config with any other CLI arguments
    conf = OmegaConf.create(model_cfg)
    overrides = [clean_opt(arg) for arg in unknown_args]
    conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(overrides))

    # Build the preprocessor
    preprocessor = OmegaConf.to_object(conf).build_preprocessor(
        is_training=is_training,
        for_inference=args.inference,
        include_image=True
    )

    tasks = [args.task]
    for task in tasks:
        print(f"Starting {task}...")
        html = build_qualitative_table(
            task,
            args.split,
            args.num_examples,
            preprocessor,
            show_patches=args.show_patches,
            show_crops=args.show_crops,
            shuffle=args.shuffle,
            asset_cache=args.asset_cache
        )
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Save examples to {output_file}")
    with open(output_file, "w") as f:
        f.write(html)
    print("Done")


if __name__ == "__main__":
    main()
