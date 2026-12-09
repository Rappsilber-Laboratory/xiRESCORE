import numpy as np
import polars as pl

from xirescore.XiRescore import XiRescore
from xirescore.column_generating import generate as generate_columns
from xirescore.readers import read_protein_highscores


def _make_synthetic_df() -> pl.DataFrame:
    rows = []
    # P1: strong self-link target (score 25.0) + weak crosslink + REV_P1 decoy
    # P2: moderate target (score 12.0)
    # P3: noise-only entrapment protein (score 4.0) + REV_P3 decoy (score 4.5)
    rng = np.random.default_rng(7)
    for i in range(40):
        # High-scoring TT self-links on P1
        rows.append({
            "spectrum_id": f"s_tt1_{i}",
            "protein_p1": "P1",
            "protein_p2": "P1",
            "decoy_p1": False,
            "decoy_p2": False,
            "sequence_p1": f"PEPTIDEA{i % 5}K",
            "sequence_p2": f"PEPTIDEB{i % 5}K",
            "link_pos_p1": 1,
            "link_pos_p2": 1,
            "charge": 3,
            "score": 25.0 if i == 0 else 15.0 + float(rng.uniform(0, 5)),
            "f1": 10.0 + float(rng.normal()),
            "f2": 5.0 + float(rng.normal()),
        })
        # Low-scoring TD decoys on REV_P1
        rows.append({
            "spectrum_id": f"s_td1_{i}",
            "protein_p1": "REV_P1",
            "protein_p2": "P2",
            "decoy_p1": True,
            "decoy_p2": False,
            "sequence_p1": f"DECOYA{i % 5}K",
            "sequence_p2": f"PEPTIDEC{i % 5}K",
            "link_pos_p1": 1,
            "link_pos_p2": 1,
            "charge": 3,
            "score": 5.0 + float(rng.uniform(0, 2)),
            "f1": 1.0 + float(rng.normal()),
            "f2": 1.0 + float(rng.normal()),
        })
    # Protein group & P3 entrapment pair
    rows.append({
        "spectrum_id": "s_pg",
        "protein_p1": "P2;P1",
        "protein_p2": "REV_P3",
        "decoy_p1": False,
        "decoy_p2": True,
        "sequence_p1": "GROUPPEPK",
        "sequence_p2": "NOISEDECOYK",
        "link_pos_p1": 1,
        "link_pos_p2": 1,
        "charge": 3,
        "score": 4.5,
        "f1": 2.0,
        "f2": 2.0,
    })
    rows.append({
        "spectrum_id": "s_p3",
        "protein_p1": "P3",
        "protein_p2": "P2",
        "decoy_p1": False,
        "decoy_p2": False,
        "sequence_p1": "NOISETARGK",
        "sequence_p2": "PEPTIDEDK",
        "link_pos_p1": 1,
        "link_pos_p2": 1,
        "charge": 3,
        "score": 12.0,
        "f1": 6.0,
        "f2": 3.0,
    })
    return pl.DataFrame(rows)


def test_protein_highscore_symmetry_and_groups():
    df = _make_synthetic_df()
    hs = read_protein_highscores(
        df,
        protein_p1_col="protein_p1",
        protein_p2_col="protein_p2",
        score_col="score",
        decoy_adjunct="REV_",
        sequence_p2_col="sequence_p2",
        only_pairs=True,
    )
    assert hs["P1"] == 25.0
    assert hs["P2"] == 12.0
    assert hs["P3"] == 12.0  # max across TT(s_p3=12.0) and TD(s_pg=4.5)
    assert "REV_P1" not in hs

    opts = {
        "input": {
            "columns": {
                "protein_p1": "protein_p1",
                "protein_p2": "protein_p2",
                "decoy_p1": "decoy_p1",
                "decoy_p2": "decoy_p2",
                "sequence_p1": "sequence_p1",
                "sequence_p2": "sequence_p2",
                "base_sequence_p1": "base_sequence_p1",
                "base_sequence_p2": "base_sequence_p2",
                "link_pos_p1": "link_pos_p1",
                "link_pos_p2": "link_pos_p2",
                "charge": "charge",
                "score": "score",
                "spectrum_id": ["spectrum_id"],
                "top_ranking": "top_ranking",
                "decoy_class": "decoy_class",
                "is_tt": "is_tt",
            },
            "constants": {
                "decoy_adjunct": "REV_",
                "tt_class": "TT",
                "td_class": "TD",
                "dt_class": None,
                "dd_class": "DD",
            },
        },
        "rescoring": {
            "generate_protein_highscore_features": True,
            "protein_highscores": hs,
        },
    }
    out = generate_columns(df, options=opts)
    # P1 (target) and REV_P1 (decoy) must receive identical protein_highscore_p1
    p1_vals = out.filter(pl.col("protein_p1") == "P1")["protein_highscore_p1"].unique().to_list()
    rev_p1_vals = out.filter(pl.col("protein_p1") == "REV_P1")["protein_highscore_p1"].unique().to_list()
    assert p1_vals == [25.0]
    assert rev_p1_vals == [25.0]
    # Protein group P2;P1 takes max(12.0, 25.0) = 25.0
    pg_row = out.filter(pl.col("spectrum_id") == "s_pg")
    assert pg_row["protein_highscore_p1"][0] == 25.0
    assert pg_row["protein_highscore_p2"][0] == 12.0


def test_xirescore_end_to_end_with_protein_highscore():
    df = _make_synthetic_df()
    opts = {
        "input": {
            "columns": {
                "features": ["f1", "f2"],
                "feature_prefix": "",
                "decoy_p1": "decoy_p1",
                "decoy_p2": "decoy_p2",
                "score": "score",
                "spectrum_id": ["spectrum_id"],
                "csm_id": ["spectrum_id"],
            }
        },
        "rescoring": {
            "generate_protein_highscore_features": True,
            "train_selection_mode": "self-targets-all-decoys",
            "train_unique_csms": False,
            "kfold_type": "standard",
            "n_splits": 2,
            "max_jobs": 1,
            "softplus_result": True,
            "model_params": {
                "C": [1.0],
                "solver": ["liblinear"],
                "penalty": ["l2"],
                "random_state": [0],
            },
        },
    }
    r = XiRescore(df, options=opts)
    r.run()
    out = r.get_rescored_output()
    assert "protein_highscore_p1" in r.train_features
    assert "protein_highscore_p2" in r.train_features
    assert "protein_highscore_p1" in out.columns
    assert "protein_highscore_p2" in out.columns
    assert np.all(np.isfinite(out["rescore"].to_numpy()))
    assert np.all(out["rescore"].to_numpy() > 0.0)
