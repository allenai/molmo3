"""The source videos of `allenai/molmo2-track-instruction` and `allenai/Molmo2-VideoTrackEval`.

After Molmo2's `molmo2_video_track_datasets.py`: each source fetches its frames or videos (or says
how to get them by hand) and cuts the clips the annotations use, as
`VIDEO_TRACK_HOME/<source>/clips/<split>/fps<fps>/<clip>.mp4`. Clips are keyed by fps as well
since some appear at two rates (e.g. 25fps and the same frames played at 24fps).
"""
import json
import logging
import os
import shutil
import subprocess
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from os.path import exists, join
from typing import ClassVar, Dict, Iterable, List, Optional

from olmo.data.dataset import VIDEO_DATA_HOME
from olmo.data.download_urls import fetch
from olmo.data.video_datasets import hf_snapshot, require_files
from olmo.data.video_object_tracking_datasets import (
    encode_frames, extract_video_frames, fetch_drive, h264_encoder, image_files, run_ffmpeg)

log = logging.getLogger(__name__)

VIDEO_TRACK_HOME = join(VIDEO_DATA_HOME, "video_track")


def cut_video(source: str, output_path: str, fps: float, start_frame: Optional[int] = None,
              end_frame: Optional[int] = None):
    """Frames `start_frame..end_frame` (counted at `fps`) of a video, re-encoded at `fps`"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp = output_path + ".tmp.mp4"
    cmd = []
    if start_frame is not None:
        cmd += ["-ss", str(start_frame / fps)]
    cmd += ["-i", source]
    if start_frame is not None:
        cmd += ["-t", str((end_frame - start_frame + 1) / fps)]
    cmd += ["-r", str(fps), "-c:v", h264_encoder(), "-b:v", "4M", "-pix_fmt", "yuv420p", "-g", "60",
            "-movflags", "+faststart", tmp]
    run_ffmpeg(cmd)
    os.replace(tmp, output_path)


def _extract_archive(path: str, out_dir: str):
    log.info(f"Extracting {path}")
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(out_dir)
    else:
        subprocess.run(["tar", "--warning=no-unknown-keyword", "-xf", path, "-C", out_dir], check=True)


class TrackVideoSource:
    """One source of clips: its frames (`frames_dir`) or videos (`video_file`) after `prepare`"""
    NAME: ClassVar[str] = None
    """The annotations' `video_dataset`"""
    DIR: ClassVar[str] = None
    NATIVE_FPS: ClassVar[Optional[int]] = None
    """The frames' rate, when clips use every n-th frame"""
    AS_IS: ClassVar[bool] = False
    """Whole-video clips link `video_file` instead of re-encoding it"""

    @classmethod
    def home(cls) -> str:
        return join(VIDEO_TRACK_HOME, cls.DIR)

    @classmethod
    def clip_path(cls, split: str, clip: str, fps: float) -> str:
        return join(cls.home(), "clips", split, f"fps{float(fps):g}", clip + ".mp4")

    @classmethod
    def prepare(cls, split: str, n_procs=1):
        """Fetch and extract the frames or videos of `split`"""
        raise NotImplementedError()

    @classmethod
    def frames_dir(cls, split: str, video: str) -> Optional[str]:
        return None

    @classmethod
    def video_file(cls, split: str, video: str) -> Optional[str]:
        return None

    @classmethod
    def _make_clip(cls, split, row):
        out = cls.clip_path(split, row["clip"], row["fps"])
        whole = row["clip"] == row["video"]
        frames_dir = cls.frames_dir(split, row["video"])
        if frames_dir is not None:
            frames = image_files(frames_dir)
            if cls.NATIVE_FPS:
                frames = frames[::round(cls.NATIVE_FPS / row["fps"])]
            if not whole:
                frames = frames[row["start_frame"]:row["end_frame"] + 1]
            if not frames:
                raise FileNotFoundError(f"No frames for {row['clip']} in {frames_dir}")
            encode_frames(frames, out, row["fps"])
            return
        src = cls.video_file(split, row["video"])
        if whole and cls.AS_IS:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            os.symlink(os.path.abspath(src), out)
        elif whole:
            cut_video(src, out, row["fps"])
        else:
            cut_video(src, out, row["fps"], row["start_frame"], row["end_frame"])

    @classmethod
    def make_clips(cls, split: str, rows: Iterable[Dict], n_procs=1):
        """Create the missing clips of `rows` (dicts of video, clip, fps, start_frame, end_frame)"""
        todo = {}
        for row in rows:
            if not exists(cls.clip_path(split, row["clip"], row["fps"])):
                todo[(row["clip"], row["fps"])] = row
        if not todo:
            return
        log.info(f"{cls.NAME}: creating {len(todo)} clips for {split}")
        cls.prepare(split, n_procs)
        failed = []

        def _run(row):
            try:
                cls._make_clip(split, row)
            except Exception as e:  # noqa: BLE001 -- reported below
                failed.append((row["clip"], str(e)[-300:]))
        with ThreadPoolExecutor(max(n_procs, 1)) as pool:
            list(pool.map(_run, todo.values()))
        if failed:
            raise RuntimeError(f"{cls.NAME}: {len(failed)} of {len(todo)} clips failed, e.g. {failed[:3]}")


class APTv2Source(TrackVideoSource):
    NAME = "APTv2"
    DIR = "APTv2"

    @classmethod
    def prepare(cls, split, n_procs=1):
        if not exists(join(cls.home(), "APTv2", "data")):
            zip_file = join(cls.home(), "APTv2.zip")
            require_files([zip_file], "Download APTv2.zip (see https://github.com/ViTAE-Transformer/APTv2) from "
                                      "https://1drv.ms/f/s!AimBgYV7JjTlgckmLjVg2Z7B3DZXeQ?e=cHUoj9")
            _extract_archive(zip_file, cls.home())

    @classmethod
    def frames_dir(cls, split, video):
        difficulty, category, vid_id = video.split("_", 2)  # e.g. hard_19tiger_video0_clip13_frame
        return join(cls.home(), "APTv2", "data", difficulty, category, vid_id)


class DanceTrackSource(TrackVideoSource):
    NAME = "dancetrack"
    DIR = "DanceTrack"
    ZIPS: ClassVar[Dict[str, List[str]]] = {"train": ["train1", "train2"], "val": ["val"]}

    @staticmethod
    def _data_split(split):
        return "val" if split == "test" else split  # the eval clips are from the val videos

    @classmethod
    def prepare(cls, split, n_procs=1):
        data_split = cls._data_split(split)
        root = join(cls.home(), data_split)
        if exists(root):
            return
        names = cls.ZIPS[data_split]
        hf_snapshot("noahcao/dancetrack", cls.home(), n_procs, [f"{n}.zip" for n in names])
        for name in names:
            _extract_archive(join(cls.home(), f"{name}.zip"), cls.home())
            if name != data_split:  # train1/ and train2/ are merged into train/
                os.makedirs(root, exist_ok=True)
                for item in os.listdir(join(cls.home(), name)):
                    shutil.move(join(cls.home(), name, item), join(root, item))
                os.rmdir(join(cls.home(), name))
            os.remove(join(cls.home(), f"{name}.zip"))

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), cls._data_split(split), video, "img1")


class SportsMOTSource(TrackVideoSource):
    NAME = "sportsmot"
    DIR = "SportsMOT"

    @classmethod
    def prepare(cls, split, n_procs=1):
        if not exists(join(cls.home(), "sportsmot_publish", "dataset")):
            zip_file = join(cls.home(), "sportsmot_publish.zip")
            require_files([zip_file], "Join the SportsMOT challenge (https://codalab.lisn.upsaclay.fr/competitions/12424) "
                                      "and download sportsmot_publish.zip")
            _extract_archive(zip_file, cls.home())

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "sportsmot_publish", "dataset", "val" if split == "test" else split, video, "img1")


class PersonPath22Source(TrackVideoSource):
    NAME = "personpath22"
    DIR = "personpath22"
    AS_IS = True

    @classmethod
    def prepare(cls, split, n_procs=1):
        require_files([join(cls.home(), "full_videos")],
                      "Download PersonPath22's videos with https://github.com/amazon-science/tracking-dataset/"
                      f"blob/main/download.py and put the mp4s in {join(cls.home(), 'full_videos')}")

    @classmethod
    def video_file(cls, split, video):
        return join(cls.home(), "full_videos", video + ".mp4")


class SAVSource(TrackVideoSource):
    """SA-V; its 24fps videos are decoded to frames and every 4th one used"""
    NAME = "sav"
    DIR = "sav"
    NATIVE_FPS = 24

    @classmethod
    def _frames_root(cls, split):
        return join(cls.home(), f"sav_{split}", "JPEGImages_24fps")

    @classmethod
    def prepare(cls, split, n_procs=1):
        instructions = ("Request SA-V at https://ai.meta.com/datasets/segment-anything-video/ and put "
                        f"sav_000.tar .. sav_003.tar (train) and sav_test.tar (eval) in {cls.home()}")
        if split == "test":
            if not exists(cls._frames_root(split)):
                require_files([join(cls.home(), "sav_test.tar")], instructions)
                os.makedirs(cls.home(), exist_ok=True)
                _extract_archive(join(cls.home(), "sav_test.tar"), cls.home())
            return
        for part in [f"sav_{i:03d}" for i in range(4)]:
            video_dir = join(cls.home(), "sav_train", part)
            if not exists(video_dir):
                require_files([join(cls.home(), f"{part}.tar")], instructions)
                os.makedirs(join(cls.home(), "sav_train"), exist_ok=True)
                _extract_archive(join(cls.home(), f"{part}.tar"), join(cls.home(), "sav_train"))
            todo = [f for f in sorted(os.listdir(video_dir)) if f.endswith(".mp4") and
                    not exists(cls.frames_dir(split, f[:-4]))]

            def _extract(f):
                extract_video_frames(join(video_dir, f), cls.frames_dir(split, f[:-4]))
            with ThreadPoolExecutor(max(n_procs, 1)) as pool:
                list(pool.map(_extract, todo))

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls._frames_root(split), video)


class MOSESource(TrackVideoSource):
    NAME = "mose"
    DIR = "MOSE"

    @classmethod
    def prepare(cls, split, n_procs=1):
        release = join(cls.home(), "MOSE_release")
        if exists(join(release, "train", "JPEGImages")):
            return
        if not exists(release):
            hf_snapshot("FudanCVL/MOSE", cls.home(), n_procs, ["MOSE_release.zip"])
            _extract_archive(join(cls.home(), "MOSE_release.zip"), cls.home())
        _extract_archive(join(release, "train.tar.gz"), release)

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "MOSE_release", "train", "JPEGImages", video)


class MOSEv2Source(TrackVideoSource):
    NAME = "mosev2"
    DIR = "MOSEv2"

    @classmethod
    def prepare(cls, split, n_procs=1):
        if exists(join(cls.home(), "train", "JPEGImages")):
            return
        hf_snapshot("FudanCVL/MOSEv2", cls.home(), n_procs, ["train.tar.gz.*"])
        parts = sorted(glob(join(cls.home(), "train.tar.gz.*")))
        cat = subprocess.Popen(["cat"] + parts, stdout=subprocess.PIPE)
        subprocess.run(["tar", "--warning=no-unknown-keyword", "-xzf", "-", "-C", cls.home()],
                       stdin=cat.stdout, check=True)
        if cat.wait() != 0:
            raise RuntimeError(f"Reading {parts} failed")

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "train", "JPEGImages", video)


class VIPSegSource(TrackVideoSource):
    NAME = "vipseg"
    DIR = "VIPSeg"

    @classmethod
    def prepare(cls, split, n_procs=1):
        require_files([join(cls.home(), "VIPSeg_720P", "images")],
                      "Download VIPSeg (https://github.com/VIPSeg-Dataset/VIPSeg-Dataset), convert it to 720P with "
                      f"its change2_720p.py and put the result in {join(cls.home(), 'VIPSeg_720P')}")

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "VIPSeg_720P", "images", video)


class AnimalTrackSource(TrackVideoSource):
    NAME = "animaltrack"
    DIR = "animaltrack"
    AS_IS = True

    @classmethod
    def prepare(cls, split, n_procs=1):
        fetch_drive("1SKijkh5ddCdIoVhpEnVvtflvOWvwo1EN", cls.home(), "animaltrack.zip", "videos_all")

    @classmethod
    def video_file(cls, split, video):
        return join(cls.home(), "videos_all", video + ".mp4")


class BFTSource(TrackVideoSource):
    """Bird Flock Tracking, from NetTrack (https://george-zhuang.github.io/nettrack/)"""
    NAME = "bft"
    DIR = "bft"

    @classmethod
    def prepare(cls, split, n_procs=1):
        # The zip holds a folder per video
        fetch_drive("1iEebl-2yPjapQByOotoLG_0ud_1q_hZs", join(cls.home(), "JPEGImages"), "bft.zip", "Gr5001")

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "JPEGImages", video)


class SoccerNetSource(TrackVideoSource):
    NAME = "soccernet"
    DIR = "SoccerNet"

    @classmethod
    def prepare(cls, split, n_procs=1):
        root = join(cls.home(), "tracking")
        if not exists(join(root, split)):
            require_files([join(root, f"{split}.zip")],
                          "Sign SoccerNet's NDA (https://www.soccer-net.org/data) and download the tracking data with "
                          f"`SoccerNetDownloader(LocalDirectory='{cls.home()}').downloadDataTask(task='tracking', "
                          f"split=['{split}'])`")
            _extract_archive(join(root, f"{split}.zip"), root)

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "tracking", split, video, "img1")


class TeamTrackSource(TrackVideoSource):
    NAME = "teamtrack"
    DIR = "TeamTrack"
    AS_IS = True

    @classmethod
    def prepare(cls, split, n_procs=1):
        fetch_drive("12KOMgl9BFirmPVHbbUTUWacc9vLG94er", cls.home(), "teamtrack.zip", "teamtrack")

    @classmethod
    def _videos(cls, split):
        if not hasattr(cls, "_video_map"):
            # e.g. teamtrack/soccer_side/train/videos/F_20200220_1_0180_0210.mp4
            cls._video_map = {os.path.basename(v)[:-4]: v for v in
                              glob(join(cls.home(), "teamtrack", "*", split, "videos", "*.mp4"))}
        return cls._video_map

    @classmethod
    def video_file(cls, split, video):
        return cls._videos(split)[video]


class MOT20Source(TrackVideoSource):
    """The MOT15, MOT16, MOT17 and MOT20 training videos"""
    NAME = "mot2020"
    DIR = "MOT20"

    @classmethod
    def prepare(cls, split, n_procs=1):
        for year in ["15", "16", "17", "20"]:
            url = f"https://motchallenge.net/data/MOT{year}.zip"
            if year == "16":  # this zip has no top-level folder
                fetch(url, join(cls.home(), "MOT16"), "train")
            else:
                fetch(url, cls.home(), f"MOT{year}")

    @classmethod
    def frames_dir(cls, split, video):
        name = next((n for n in ["MOT20", "MOT17", "MOT16"] if n in video), "MOT15")
        return join(cls.home(), name, split, video, "img1")


class BDD100KSource(TrackVideoSource):
    """BDD100K's `train_00` videos"""
    NAME = "bdd100k"
    DIR = "bdd100k"

    @classmethod
    def prepare(cls, split, n_procs=1):
        # Molmo2's link (http://128.32.162.150/bdd100k/video_parts/) is gone
        if not exists(join(cls.home(), "bdd100k", "videos")):
            zip_file = join(cls.home(), "bdd100k_videos_train_00.zip")
            require_files([zip_file], "Register at http://bdd-data.berkeley.edu and download "
                                      "bdd100k_videos_train_00.zip")
            _extract_archive(zip_file, cls.home())

    @classmethod
    def video_file(cls, split, video):
        return join(cls.home(), "bdd100k", "videos", split, video + ".mov")


class UAVDTSource(TrackVideoSource):
    NAME = "uavdt"
    DIR = "UAVDT"

    @classmethod
    def prepare(cls, split, n_procs=1):
        fetch_drive("1m8KA6oPIRK_Iwt9TYFquC87vBc_8wRVc", cls.home(), "UAV-benchmark-M.zip", "UAV-benchmark-M")

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "UAV-benchmark-M", video)


class SeaDronesSeeSource(TrackVideoSource):
    """SeaDronesSee's MOT images, grouped into videos by its annotations

    Videos with the same name get a `_2` suffix, and long ones are split into `<name>-<n>` videos
    that are clips of the same frames.
    """
    NAME = "seadrones"
    DIR = "SeaDronesSee"
    URL: ClassVar[str] = "https://cloud.cs.uni-tuebingen.de/public.php/dav/files/W4ztazMxqfHdYWA/"

    @classmethod
    def prepare(cls, split, n_procs=1):
        frames_root = join(cls.home(), "frames")
        if exists(frames_root):
            return
        fetch(cls.URL + "SeaDronesSee_MOT_jpg_compressed.zip", cls.home(), "Compressed")
        ann_name = "instances_train_objects_in_water.json"
        fetch(cls.URL + "annotations/" + ann_name, cls.home(), ann_name)
        with open(join(cls.home(), ann_name)) as f:
            ann = json.load(f)
        names, counts = {}, defaultdict(int)
        for v in sorted(ann["videos"], key=lambda x: x["id"]):
            base = v.get("name:", v.get("name", "")).split("/")[-1].rsplit(".", 1)[0]
            counts[base] += 1
            names[v["id"]] = base if counts[base] == 1 else f"{base}_{counts[base]}"
        by_video = defaultdict(list)
        for img in ann["images"]:
            by_video[img["video_id"]].append(img)
        tmp = frames_root + ".tmp"
        for vid, frames in by_video.items():
            if vid not in names:
                continue
            out = join(tmp, names[vid])
            os.makedirs(out, exist_ok=True)
            for i, frame in enumerate(sorted(frames, key=lambda x: x["frame_index"])):
                # The annotations name the images .png, but they are .jpg files
                src = join(cls.home(), "Compressed", "train", frame["file_name"].replace(".png", ".jpg"))
                if exists(src):
                    os.symlink(os.path.abspath(src), join(out, f"{i:05d}.jpg"))
        os.replace(tmp, frames_root)

    @classmethod
    def frames_dir(cls, split, video):
        return join(cls.home(), "frames", video)

    @classmethod
    def _make_clip(cls, split, row):
        # `<name>-<n>` videos are parts of `<name>`, with frames counted from its start
        super()._make_clip(split, dict(row, video=row["video"].rsplit("-", 1)[0]))


SOURCES: Dict[str, TrackVideoSource] = {cls.NAME: cls for cls in [
    MOSESource, MOSEv2Source, SAVSource, VIPSegSource, AnimalTrackSource, APTv2Source, BFTSource,
    SoccerNetSource, SportsMOTSource, TeamTrackSource, MOT20Source, PersonPath22Source,
    DanceTrackSource, BDD100KSource, UAVDTSource, SeaDronesSeeSource]}


def make_clips(rows: Iterable[Dict], split: str, n_procs=1, sources: Optional[List[str]] = None):
    """Create the clips of annotation `rows` (with `video_dataset`, video, clip, fps, start_frame,
    end_frame), source by source; sources whose files are missing are reported at the end"""
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["video_dataset"]].append(row)
    errors = []
    for name in sorted(by_source):
        if sources is not None and name not in sources:
            continue
        try:
            SOURCES[name].make_clips(split, by_source[name], n_procs)
        except (FileNotFoundError, RuntimeError) as e:
            errors.append(f"{name}: {e}")
    if errors:
        raise FileNotFoundError("Some clips could not be created:\n" + "\n".join(errors))
