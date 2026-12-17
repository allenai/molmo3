import json
from collections import defaultdict
from os.path import join
from typing import List

import datasets

from olmo.hf_datasets.google_drive import check_drive_downloads, drive_url


def _columns(rows):
    """A list of dicts as a dict of lists, the form a `Sequence` of features takes"""
    return {k: [r[k] for r in rows] for k in rows[0]}


class PlotQaBuilder(datasets.GeneratorBasedBuilder):

    VERSION = datasets.Version("1.0.0")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, dataset_name="plot_qa")

    def _info(self):
        return datasets.DatasetInfo(
            features=datasets.Features({
                'image': datasets.Image(decode=False),
                "image_index": datasets.Value("int64"),
                "questions": datasets.Sequence(datasets.Features({
                    "question": datasets.Value("string"),
                    "answer": datasets.Value("string"),
                    "question_id": datasets.Value("int64"),
                }))
            }),
        )

    def _split_generators(self, dl_manager: datasets.DownloadManager) -> List[datasets.SplitGenerator]:
        file_ids = dict(
            train_images="1AYuaPX-Lx7T0GZvnsPgN11Twq2FZbWXL",
            validation_images="1i74NRCEb-x44xqzAovuglex5d583qeiF",
            test_images="1D_WPUy91vOrFl6cJUkE55n3ZuB6Qrc4u",
            train_annotations="1UNvkdq1YJD_ne6D3zbWtoQij37AtfpNp",
            validation_annotations="1y9RwXSye2hnX0e2IlfSK34ESbeVblhH_",
            test_annotations="1OQBkoe_dpvFs-jnWAdRdxzh1-hgNd9bO",
        )
        downloaded_files = dl_manager.download({k: drive_url(v) for k, v in file_ids.items()})
        check_drive_downloads(downloaded_files)
        extracted_files = dl_manager.extract(downloaded_files)
        return [
            datasets.SplitGenerator(name=k, gen_kwargs={"image_dir": extracted_files[f"{k}_images"], "annotations": extracted_files[f"{k}_annotations"]})
            for k in [datasets.Split.TRAIN, datasets.Split.VALIDATION, datasets.Split.TEST]
        ]

    def _generate_examples(self, image_dir, annotations):
        with open(annotations, "r") as f:
            data = json.load(f)
        grouped_by_image = defaultdict(list)
        for question in data["qa_pairs"]:
            grouped_by_image[question["image_index"]].append(question)
        out = []
        for image_index, questions_data in grouped_by_image.items():
            questions = []
            for q in questions_data:
                answer = q["answer"]
                questions.append(dict(
                    question=q["question_string"],
                    answer=str(answer),
                    question_id=q["question_id"],
                ))
            with open(join(image_dir, "png", str(image_index) + ".png")) as f:
                image_bytes = f.read()
            yield image_index, dict(
                image=image_bytes,
                image_index=image_index,
                questions=_columns(questions),
            )


if __name__ == "__main__":
    PlotQaBuilder().download_and_prepare()
