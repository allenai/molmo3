from typing import TypedDict, List, Dict


class Point(TypedDict):
    point: List[float] # [x, y] coordinates
    occluded: bool


class PointTrajectoryEntry(TypedDict):
    frame: int # frame index
    time: float # time in seconds
    points: Dict[str, Point] # object_id -> {'point': [x, y], 'occluded': bool}


class QueryPoint(TypedDict):
    id: int | str # point id
    point: List[float] # [x, y] coordinates
    time: float # time in seconds
    frame: int # frame index
