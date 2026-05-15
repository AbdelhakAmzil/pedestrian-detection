"""
tests/test_tracker.py — Unit tests for the centroid tracker
Run with: python -m pytest tests/
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest
from tracker import CentroidTracker


def test_register_on_first_frame():
    t = CentroidTracker()
    objects = t.update([(10, 10, 50, 50)])
    assert len(objects) == 1


def test_empty_frame_ages_out():
    t = CentroidTracker(max_disappeared=2)
    t.update([(10, 10, 50, 50)])
    t.update([])
    t.update([])
    result = t.update([])
    assert len(result) == 0


def test_stable_tracking_same_object():
    t = CentroidTracker()
    id1 = t.update([(100, 100, 200, 200)])
    id2 = t.update([(102, 101, 201, 202)])  # slightly moved
    assert list(id1.keys()) == list(id2.keys())


def test_two_objects_tracked_separately():
    t = CentroidTracker()
    t.update([(0, 0, 50, 50), (300, 300, 350, 350)])
    result = t.update([(2, 2, 52, 52), (302, 302, 352, 352)])
    assert len(result) == 2


def test_count_property():
    t = CentroidTracker()
    t.update([(0, 0, 10, 10), (100, 100, 110, 110), (200, 200, 210, 210)])
    assert t.count == 3