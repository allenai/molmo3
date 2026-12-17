from olmo.models.molmo2.grounding_formatter import GroundingPreprocessor, \
    seconds_to_timestamp


def test_seconds_to_timestamp():
    assert seconds_to_timestamp(1, 2) == "00:00:01.00"
    assert seconds_to_timestamp(1, 1) == "00:00:01.0"
    assert seconds_to_timestamp(100.1, 1) == "00:01:40.1"
    assert seconds_to_timestamp(60*60*3 + 0.09, 1) == "03:00:00.1"
    assert seconds_to_timestamp(60*60*3 + 0.01, 1) == "03:00:00.0"
    assert seconds_to_timestamp(60*60*3 + 0.01, 2) == "03:00:00.01"


def test_format_video_points_single_frame():
    fmt = GroundingPreprocessor()
    # Two points at one timestamp; sorted by x then y: (0.9,0.4) < (0.911,0.8)
    out = fmt.format_video_points([0.1], [[(0.911, 0.8), (0.9, 0.4)]], "aasdf")
    assert out == '<points coords="0.1 1 900 400 2 911 800">aasdf</points>'


def test_format_video_points_two_frames():
    fmt = GroundingPreprocessor()
    # Point indices continue across frames
    out = fmt.format_video_points([0.1, 0.2], [[(0.911, 0.8)], [(0.9, 0.4)]], "aasdf")
    assert out == '<points coords="0.1 1 911 800\t0.2 2 900 400">aasdf</points>'


def test_format_tracks_single_object():
    fmt = GroundingPreprocessor()
    # Coordinates pre-normalized (divide old pixel values by scale=1000)
    frames_dict = {
        0.0: {0: (259.197/1000, 339.931/1000)},
        1: {0: (138.281/1000, 426.572/1000)},
        2.0: {0: (248.412/1000, 334.896/1000)},
    }
    out = fmt.format_video_tracks(frames_dict, "debug")
    assert out == '<tracks coords="0.0 1 259 340\t1.0 1 138 427\t2.0 1 248 335">debug</tracks>'


# ---------------------------------------------------------------------------
# format_video_tracks — sorting
# ---------------------------------------------------------------------------

def test_track_sorting_small():
    fmt = GroundingPreprocessor()
    # Object 1 at (10,30), object 0 at (10.0000001,20): xy-sort puts obj0 first (smaller y)
    # so obj0 → remapped idx 1, obj1 → remapped idx 2
    frames_dict = {
        0.0: {1: (0.010, 0.030), 0: (0.0100000001, 0.020)},
        5.0: {0: (0.100, 0.100), 1: (0.200, 0.200)},
    }
    out = fmt.format_video_tracks(frames_dict, "debug")
    assert out == '<tracks coords="0.0 1 010 020 2 010 030\t5.0 1 100 100 2 200 200">debug</tracks>'


def test_track_sorting_chaos():
    """
    Chaotic scenario (ported from test_point_formatter):
    - Frame 0: 3 objects appear
    - Frame 1: 2 new objects appear, one existing disappears
    - Frame 2: disappeared object returns, positions scrambled, new object appears
    Object id remapping is stable: first appearance in xy-sort order determines index.
    """
    frames_dict = {
        0.0: {
            '3': (500/1000, 200/1000),
            '2': (200/1000, 800/1000),
            '1': (200/1000, 100/1000),
        },
        1.0: {
            '3': ( 50/1000,  50/1000),
            '1': (900/1000, 900/1000),
            '5': (100/1000, 100/1000),
            '4': ( 60/1000,  60/1000),
        },
        2.0: {
            '3': (999/1000, 999/1000),
            '2': (  1/1000,   1/1000),
            '1': (500/1000, 500/1000),
            '5': (400/1000, 400/1000),
            '4': (450/1000, 450/1000),
            '6': (425/1000, 425/1000),
        },
    }
    expected = (
        '<tracks coords="'
        '0.0 1 200 100 2 200 800 3 500 200\t'
        '1.0 1 900 900 3 050 050 4 060 060 5 100 100\t'
        '2.0 1 500 500 2 001 001 3 999 999 4 450 450 5 400 400 6 425 425'
        '">debug</tracks>'
    )
    assert GroundingPreprocessor().format_video_tracks(frames_dict, "debug") == expected

    # html-v3: semicolon separator, no sort_by_object_id (output in xy order)
    expected_v3 = (
        '<tracks coords="'
        '0.0 1 200 100 2 200 800 3 500 200;'
        '1.0 3 050 050 4 060 060 5 100 100 1 900 900;'
        '2.0 2 001 001 5 400 400 6 425 425 4 450 450 1 500 500 3 999 999'
        '">debug</tracks>'
    )
    fmt_v3 = GroundingPreprocessor(image_sep=";", sort_by_object_id=False)
    assert fmt_v3.format_video_tracks(frames_dict, "debug") == expected_v3


def test_format_tracks_multi_object():
    fmt = GroundingPreprocessor()
    # Frames with no points are omitted; integer timestamps formatted as "N.0"
    frames_dict = {
        2: {0: (0.3, 0.3)},
        3: {0: (0.3, 0.3), 1: (0.4, 0.4)},
        6: {2: (0.4, 0.1)},
        7: {0: (0.3, 0.3), 1: (0.4, 0.4), 2: (0.4, 0.4)},
    }
    out = fmt.format_video_tracks(frames_dict, "debug")
    assert out == '<tracks coords="2.0 1 300 300\t3.0 1 300 300 2 400 400\t6.0 3 400 100\t7.0 1 300 300 2 400 400 3 400 400">debug</tracks>'

