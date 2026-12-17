# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""
Evaluation utilites for point tracking.
Different from object tracking which marks as correct if within segmentation mask,
point tracking requires the predicted point to be within a certain pixel distance.

Prediction should also include occlusion prediction even if point is in the view.
"""

import ast
import re
from typing import Dict, List

import numpy as np
import torch

from olmo.data.video_object_tracking_utils import PointTrajectoryEntry
from olmo.eval.object_tracking_utils import convert_point_tracking_to_trajectory_format
from olmo.util import get_absolute_coordinates


class PointTrackingParser:
    """
    Parser for point tracking prediction formats.
    """

    SUPPORTED_FORMATS = [
        'video_point_track_all_frames_with_occlusion',
    ]

    @staticmethod
    def parse_video_point_track_all_frames_with_occlusion(text, width, height, video_fps):
        return parse_tracking_prediction_with_occlusion_to_point_trajectory(
            text, width, height, video_fps
        )

    @classmethod
    def parse_prediction(cls, text, width, height, video_fps, format=None) -> List[PointTrajectoryEntry]:
        """
        Parse model prediction text to standardized trajectory format.
        Supported prediction types:
            - video_point_track_all_frames_with_occlusion
        
        Args:
            text: Raw prediction text
            width: Video width for coordinate conversion
            height: Video height for coordinate conversion
            video_fps: Video FPS for frame calculation
            format: Type of prediction format
        Returns:
            List of PointTrajectoryEntry dicts
        """

        if not format:
            format = 'video_point_track_all_frames_with_occlusion'

        if format == 'video_point_track_all_frames_with_occlusion':
            return cls.parse_video_point_track_all_frames_with_occlusion(text, width, height, video_fps)
        else:
            raise ValueError(f"Unhandled prediction_type: {format}")

def extract_video_point_track_per_frame_with_occlusion(
    text: str, width: int, height: int
) -> List[Dict]:
    """
    Extract points from video_point_track_all_frames_with_occlusion format.
    Text format example (yes if occluded):
        time 0.50
        {0: [52.4, 40.7], 1: [52.4, 41.5]}
        time 1.00
        {0: [52.4, 40.7, yes], 1: [52.4, 41.5], 2: [52.8, 40.5, yes]}
    
    Returns:
        List of timestamped points
        [{'time': 0.5, 'points': [{'id': 0, 'point': [x, y], 'occluded': False}, ...]}, ...]
    """
    timestamp_pattern = r'time\s+(\d+\.?\d*)\s*\n\s*(\{[^}]+\})'

    result = []

    for match in re.finditer(timestamp_pattern, text, re.MULTILINE):
        timestamp_str = match.group(1).strip()
        json_content = match.group(2).strip()

        try:
            timestamp = float(timestamp_str)
        except ValueError:
            continue
        
        points = []
        try:
            object_points = ast.literal_eval(json_content)
            for obj_id, coords in object_points.items():
                if len(coords) == 2:
                    x, y = coords
                    occluded = False
                elif len(coords) == 3:
                    x, y, occluded_str = coords
                    occluded = occluded_str.strip().lower() in ['yes', 'true', '1']
                if np.max([x, y]) > 100:
                    continue

                # Convert from normalized coordinates to pixel coordinates
                point = get_absolute_coordinates([x, y], width, height)
                points.append({
                    'id': int(obj_id),
                    'point': point,
                    'occluded': occluded
                })

        except (ValueError, SyntaxError):
            continue

        if points:
            result.append({
                'time': timestamp,
                'points': points
            })

    return result

def parse_tracking_prediction_with_occlusion_to_point_trajectory(
    prediction_text: str, video_width: int, video_height: int, video_fps: int
) -> List[PointTrajectoryEntry]:
    
    extracted_points_data = extract_video_point_track_per_frame_with_occlusion(prediction_text, video_width, video_height)
    trajectory_data = convert_point_tracking_to_trajectory_format(extracted_points_data, video_fps)

    return trajectory_data


def reduce_masked_mean(input, mask, dim=None, keepdim=False, eps=1e-6):
    r"""Masked mean
    `reduce_masked_mean(x, mask)` computes the mean of a tensor :attr:`input`
    over a mask :attr:`mask`, returning
    .. math::
            \text{output} =
            \frac
            {\sum_{i=1}^N \text{input}_i \cdot \text{mask}_i}
            {\epsilon + \sum_{i=1}^N \text{mask}_i}
    where :math:`N` is the number of elements in :attr:`input` and
    :attr:`mask`, and :math:`\epsilon` is a small constant to avoid
    division by zero.
    `reduced_masked_mean(x, mask, dim)` computes the mean of a tensor
    :attr:`input` over a mask :attr:`mask` along a dimension :attr:`dim`.
    Optionally, the dimension can be kept in the output by setting
    :attr:`keepdim` to `True`. Tensor :attr:`mask` must be broadcastable to
    the same dimension as :attr:`input`.
    The interface is similar to `torch.mean()`.
    Args:
        input (Tensor): input tensor.
        mask (Tensor): mask.
        dim (int, optional): Dimension to sum over. Defaults to None.
        keepdim (bool, optional): Keep the summed dimension. Defaults to False.
        eps (float, optional): Avoid division by zero.
    Returns:
            Tensor: mean tensor.
    """

    mask = mask.expand_as(input)
    eps = 1e-6

    prod = input * mask

    if dim is None:
            numer = torch.sum(prod)
            denom = torch.sum(mask)
    else:
            numer = torch.sum(prod, dim=dim, keepdim=keepdim)
            denom = torch.sum(mask, dim=dim, keepdim=keepdim)

    mean = numer / (denom + eps)
    return mean

