"""Build `CocoTrain`'s table (see `olmo/data/coco_train_data.py`); `CocoTrain.download` runs this"""
import argparse
from os.path import join

from olmo.data.academic_datasets import ACADEMIC_DATASETS, CocoTrain
from olmo.data.dataset import DATA_HOME
from olmo.data.coco_train_data import build_coco_train_data
from olmo.util import prepare_cli_environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, help="Build only this many images, from sources already downloaded")
    args = parser.parse_args()
    prepare_cli_environment()
    if args.sample:
        build_coco_train_data(join(ACADEMIC_DATASETS, "lvis", "lvis_v1_train.json"), join(DATA_HOME, "refcoco"),
                              join(ACADEMIC_DATASETS, "coco_data_hf_v2"), sample=args.sample)
    else:
        CocoTrain.download()


if __name__ == '__main__':
    main()
