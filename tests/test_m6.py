import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))


def test_m6_gluing():
    """Loop + tau-gauge segment + radial lead hits a full field vector."""
    import m6_gluing as m6
    out, tried = m6.main(quiet=True)
    assert out is not None
    assert out["total_error_extrap"] < 1e-8
    assert out["junction_gap"] < 1e-12 and out["junction_tangent_angle_deg"] < 1e-5
    assert out["lead_field"] < 1e-12
    assert out["field_curve_regularity_segment_side"] > 0.1
    assert abs(out["field_curve_torsion_segment_side"] - out["distance_at_junction"]) < 1e-9
    assert out["segment_max_curvature"] <= 10.0
