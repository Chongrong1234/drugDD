"""Official LaMGen (Nature Communications 2026, DOI: 10.1038/s41467-026-71737-w)
Benchmark Assets, Supplementary Table 5 Reference Actives, and Verbatim Source Data Baselines.

All molecular structures, target pairs, quantitative thresholds, and baseline figures in this
module are extracted directly from the peer-reviewed Nature Communications article, Supplementary
Information (MOESM1), Source Data (MOESM4), and official GitHub repository (cholin01/LaMGen).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

OFFICIAL_ONCOLOGY_ACTIVES_37: Dict[str, List[str]] = {
    "EGFR_HER2": [
        "N1=C(N=CC=C1)S(=O)(=O)NC1=CC=C(C=C1)N=CC=1C(NC2=CC=CC=C2C1O)=O",
        "COC1=CC=C(C=C1)OC2=NC3=CC=C(C=C3C=C2/C=N/NC(CN4C=C(N=C4C)[N+]([O-])=O)=O)C",
        "CN(C)C/C=C/C(=O)NC1=C(O[C@H]2CCOC2)C=C2N=CN=C(NC3=CC(Cl)=C(F)C=C3)C2=C1",
        "CCOC1=C(NC(=O)/C=C/CN(C)C)C=C2C(=C1)N=CC(C#N)=C2NC1=CC(Cl)=C(OCC2=NC=CC=C2)C=C1",
        "FC(C(Cl)=C(C=C1)Cl)=C1NC(N=CN=C2C=C3OC)=C2C=C3OC(N4C[C@@H]5C[C@H]4CN5C(C=C)=O)=O",
        "O=C(Nc(c1)c(OCCOCC)cc2c1c(Nc3cc(Cl)c(F)cc3)ncn2)/C=C/CN(CC)CC",
        "ClC1=CC(NC2=NC=NC3=CC(OCCN4C(/C=C/CN(C)C)=O)=C4C=C32)=CC=C1OCC5=CC=CC(F)=C5",
        "Fc1ccc(Nc2ncnc3c2c(C)nn3c4ccc(F)cc4)cc1Cl",
        "CCOc(c1)c(NC(/C=C/c2cnccc2)=O)cc3c1ncc(C#N)c3Nc4ccc(OCc5ccccc5)cc4",
        r"Clc1ccc(/C=C2N=C(N(NC\2=O)C(Cc(nc3n(c4ccccc4)nc(C)c35)[nH]c5=O)=O)c6ccc(C)cc6)cc1",
        "Clc1ccc(C(N(NC/2=O)C(Cc(nc3n(c4ccccc4)nc(C)c35)[nH]c5=O)=O)=NC2=C/c6ccc(OC)cc6)cc1",
    ],
    "PI3K_mTOR": [
        "N1(CCOCC1)C1=NC(=NC(=N1)C=1SC(=CC1)CN1CCOCC1)C1=CC=C(C=C1)NC(=O)NC=1C=NC=CC1",
        "CC1=C(SC2=C(N=C(N=C12)C3=CN=C(N=C3)N)N4CCOCC4)CN5CCN(CC5)C([C@H](O)C)=O",
        "CC1(C)OB(C2=CC(C3=NC4=C(OC5=NC=CC=C54)C(N4CCOCC4)=N3)=CC=C2)OC1(C)C",
        "O=C1NC(=O)/C(=C/C2=CC=C3N=CC=C(C4=CC=NC=C4)C3=C2)S1",
        "COC1=NC=C(C2=CC=C3N=CC(C#N)=C(N4CCOCC4)C3=C2)C=C1NS(C)(=O)=O",
        "CO[C@@H](C)CN1C(=O)N(C)C2=C1C1=CC(C3=CC(C(C)(C)O)=CN=C3)=CC=C1N=C2",
        "C[C@H]1COCCN1C1=NC(C2(S(C)(=O)=O)CC2)=CC(C2=C(F)C=C(N)N=C2)=N1",
        "CCN1C(=O)C(C2=CC=NN2)=CC2=C(C)N=C(N)N=C21",
        "COC1=NC=C(C2=CC3=C(C)N=C(N)N=C3N([C@H]3CC[C@H](OCCO)CC3)C2=O)C=C1",
        "C[C@H]1CN(C2=NC3=C(SC(C4=CC=NN4)=C3)C(N3CCOCC3)=N2)C[C@@H](C)O1",
        "COC1=CC=C(C(=O)NNC(=O)C2=CC3=C(S2)C(N2CCOCC2)=NC(C2=CN=C(N)N=C2)=N3)C=C1",
        "CC1(C)CCCN2C1=NC1=C2N=C(C2=CN=C(N)N=C2)N=C1N1CCOCC1",
        "NC(=O)C1CCCN1C(=O)C1=CC2=C(C=C1)N=C(NC1=CC=C(C3=NC(N4CCOCC4)=NC(N4CCOCC4)=N3)C=C1)N2",
        "O=C(C1=CC2=C(C=C1)N=C(NC1=CC=C(C3=NC(N4CCOCC4)=NC(N4CCOCC4)=N3)C=C1)N2)N1CCOCC1",
        "CC(C)OC(=O)N1CCC(NC2=NC=NC3=C2N=C(C2=CN=C(Cl)C(NS(=O)(=O)C4=C(F)C=C(F)C=C4)=C2)C=C3)CC1",
        "CC1=NC=C(C2=CC=C3N=CC4=C(C3=N2)N(C2CCN(C(=O)[C@H](C)O)CC2)C(=O)N4C)C=C1",
        "COC1=NC=C2C=C1NS(=O)(=O)C1=C(F)C=C(F)C(=C1)C(=O)NCC1=CN=CC(=C1)C1=CC=NC3=CC=C2N=C31",
    ],
    "LSD1_HDAC6": [
        "C1=CC=C(C=C1)[C@@H]2C[C@H]2NCC3=CN(CC4=CC=C(C=C4)C(=O)NO)N=C3",
        "O=C(NO)C1=CC=C(/C=C/C2=CC=NC(C3=C(O)C=CC=C3)=C2)C=C1",
        "CC1=CC=C(C2=CC(/C=C/C3=CC=C(C(=O)NO)C=C3)=CC=N2)C(F)=C1",
        "O=C(NO)C1=CC=C(CN2CCC(CNC3C[C@H]3C3=CC=CC=C3)CC2)C=C1",
        "O=C(NO)C1=CC=C(CCCN2CCC(CN[C@H]3C[C@@H]3C3=CC=CC=C3)CC2)C=C1",
        "[H][C@@]1(CC1C2=CC=CC=C2)NCC3CCN(CC3)CC4=CC=C(C=C4)C(NO)=O",
        "O=C(C1=CC=C(CNC(C2=CC(C3=CC=C(OC)C=C3)=NC=C2)=O)C=C1)NO",
        "C#CCN(C)CC1=CC=CC(NC(=O)CCCCCCC(=O)NO)=C1",
    ],
    "EGFR_HER2_VEGFR2": [
        "CCN1CCN(CC1)CC2=CC=C(C=C2)C3=CC4=C(N=CN=C4N3)N[C@@H](C5=CC=CC=C5)C",
    ],
}

OFFICIAL_TEST_SET_1_TABLE: List[Tuple[str, str, float, float, float, float, float, float]] = [
    ("P03366_WT", "O43451_WT", -9.57, -8.39, -9.57, -8.51, -9.23, -7.99),
    ("P03472_WT", "P49327_WT", -8.02, -9.58, -7.37, -8.16, -7.47, -8.89),
    ("P0A749_WT", "Q9NY46_WT", -9.17, -10.09, -6.78, -8.44, -8.64, -9.36),
    ("P0AD68_WT", "P14770_WT", -7.46, -8.10, -7.19, -7.56, -7.50, -7.65),
    ("P0DP24_WT", "P50859_WT", -10.38, -10.15, -9.73, -10.19, -9.78, -9.20),
    ("P10696_WT", "Q02880_WT", -7.47, -7.14, -6.54, -4.35, -7.30, -6.86),
    ("P11926_WT", "P0AC13_WT", -8.82, -8.41, -8.04, -7.60, -8.18, -7.77),
    ("P14770_WT", "P01137_WT", -8.11, -6.88, -7.39, -7.06, -7.82, -6.61),
    ("P16444_WT", "P50859_WT", -7.49, -10.44, -6.98, -8.96, -7.17, -9.66),
    ("P49327_WT", "P02768_WT", -9.58, -9.25, -9.23, -9.05, -8.93, -8.67),
    ("P50336_WT", "P0ABP8_WT", -9.50, -8.70, -7.59, -7.93, -9.01, -7.91),
    ("P50859_WT", "P51788_WT", -10.60, -8.79, -10.17, -8.54, -9.75, -8.27),
    ("P51168_WT", "O43451_WT", -9.20, -8.35, -9.13, -8.06, -8.70, -7.96),
    ("P9WNL5_WT", "P26358_WT", -8.37, -8.48, -7.10, -6.76, -7.31, -7.50),
    ("P9WP31_WT", "O60760_WT", -8.79, -8.49, -7.18, -6.90, -7.99, -8.04),
    ("Q8II73_WT", "Q9UP95_WT", -6.93, -7.67, -7.38, -7.38, -6.74, -7.71),
    ("Q969P6_WT", "P0DP24_WT", -7.47, -10.16, -6.09, -8.56, -7.39, -9.65),
    ("Q969P6_WT", "P31327_WT", -7.62, -6.82, -6.76, -6.41, -7.67, -6.72),
    ("Q9BZX2_WT", "O14717_WT", -8.73, -8.62, -7.55, -7.46, -8.22, -8.15),
    ("Q9UBN4_WT", "P62136_WT", -9.70, -7.68, -7.93, -6.35, -9.28, -7.39),
]

OFFICIAL_TEST_SET_1_SUMMARY: Dict[str, Dict[str, Any]] = {
    "LaMGen": {
        "top50_mean_vina": -8.63,
        "all_valid_mean_vina": -7.90,
        "all_valid_max_vina_mean": -7.33,
        "all_valid_max_vina_std": 1.50,
        "dual_lt_minus8_rate": 0.331,
        "qed_mean": 0.557,
        "sa_mean": 2.932,
        "posebusters_pass_rate": 0.920,
        "ff_relax_rmsd_mean": 0.50,
        "sec_per_mol": 0.44,
    },
    "LaMGen_wo_3D": {
        "top50_mean_vina": -8.14,
        "sec_per_mol": 0.41,
    },
    "DualDiff": {
        "top50_mean_vina": -7.73,
        "all_valid_mean_vina": -7.16,
        "all_valid_max_vina_mean": -6.61,
        "all_valid_max_vina_std": 1.48,
        "dual_lt_minus8_rate": 0.178,
        "qed_mean": 0.505,
        "sa_mean": 4.510,
        "posebusters_pass_rate": 0.680,
        "ff_relax_rmsd_mean": 0.89,
        "sec_per_mol": 12.30,
    },
}

OFFICIAL_TEST_SET_2_TABLE: List[Dict[str, Any]] = [
    {"target1": "P05023_WT", "target2": "Q99808_WT", "qed": 0.47, "logp": 3.37, "sa": 4.04, "tpsa": 98.21, "mw": 453.61, "vina1": -7.89, "vina2": -8.99},
    {"target1": "P05177_WT", "target2": "P54284_WT", "qed": 0.56, "logp": 4.11, "sa": 2.58, "tpsa": 74.44, "mw": 394.64, "vina1": -9.61, "vina2": -8.72},
    {"target1": "P07550_WT", "target2": "P47870_WT", "qed": 0.61, "logp": 3.37, "sa": 2.71, "tpsa": 70.07, "mw": 361.10, "vina1": -9.27, "vina2": -8.76},
    {"target1": "P07900_WT", "target2": "P04150_WT", "qed": 0.53, "logp": 4.20, "sa": 3.69, "tpsa": 85.40, "mw": 444.39, "vina1": -8.60, "vina2": -8.04},
    {"target1": "P21917_WT", "target2": "P47870_WT", "qed": 0.65, "logp": 3.63, "sa": 2.74, "tpsa": 56.29, "mw": 356.98, "vina1": -9.13, "vina2": -8.90},
    {"target1": "P27338_WT", "target2": "P00533_WT", "qed": 0.51, "logp": 4.31, "sa": 2.67, "tpsa": 74.96, "mw": 423.86, "vina1": -9.30, "vina2": -8.27},
    {"target1": "P28223_WT", "target2": "P05023_WT", "qed": 0.58, "logp": 3.59, "sa": 3.21, "tpsa": 72.99, "mw": 411.97, "vina1": -9.46, "vina2": -8.02},
    {"target1": "P35968_WT", "target2": "P13637_WT", "qed": 0.47, "logp": 4.03, "sa": 3.25, "tpsa": 94.75, "mw": 445.48, "vina1": -8.16, "vina2": -8.90},
    {"target1": "P48736_WT", "target2": "O14757_WT", "qed": 0.53, "logp": 3.48, "sa": 2.89, "tpsa": 96.99, "mw": 421.92, "vina1": -8.51, "vina2": -8.73},
    {"target1": "Q15125_WT", "target2": "P28223_WT", "qed": 0.58, "logp": 4.02, "sa": 2.80, "tpsa": 61.37, "mw": 419.31, "vina1": -9.64, "vina2": -9.60},
]

OFFICIAL_TEST_SET_2_LAMGEN_SUMMARY: Dict[str, Any] = {
    "validity": 0.950,
    "int_div": 0.890,
    "train_sim": 0.110,
    "vina_t1_mean": -8.96,
    "vina_t2_mean": -8.69,
    "qed_mean": 0.549,
    "sa_mean": 3.058,
    "dual_lt_minus8_rate": 0.2166,
    "dual_lt_minus9_rate": 0.1229,
    "sec_per_mol": 0.44,
}

JNK3_GSK3B_REFERENCE_THRESHOLDS: Dict[str, float] = {
    "jnk3_vina_threshold": -9.383,
    "gsk3b_vina_threshold": -9.477,
    "qed_threshold": 0.548,
    "sa_threshold": 2.640,
    "pose_centroid_max_dist_angstrom": 4.0,
}

OFFICIAL_JNK3_GSK3B_BASELINES: Dict[str, Dict[str, float]] = {
    "AIxFuse": {
        "validity": 1.000,
        "int_div": 0.719,
        "usr_qed": 0.0911,
        "usr_sa": 0.1563,
        "usr_docking": 0.3180,
        "success_rate": 0.0540,
        "sec_per_mol": 1.64,
    },
    "MARS": {
        "validity": 1.000,
        "int_div": 0.597,
        "usr_qed": 0.0387,
        "usr_sa": 0.0220,
        "usr_docking": 0.0392,
        "success_rate": 0.0215,
        "sec_per_mol": 2.10,
    },
    "REINVENT_2_0": {
        "validity": 0.989,
        "int_div": 0.722,
        "usr_qed": 0.0250,
        "usr_sa": 0.1791,
        "usr_docking": 0.2873,
        "success_rate": 0.0173,
        "sec_per_mol": 1.15,
    },
    "RationaleRL": {
        "validity": 0.999,
        "int_div": 0.656,
        "usr_qed": 0.1640,
        "usr_sa": 0.0241,
        "usr_docking": 0.1761,
        "success_rate": 0.0232,
        "sec_per_mol": 1.85,
    },
    "LaMGen_ZeroShot": {
        "validity": 0.942,
        "int_div": 0.863,
        "usr_qed": 0.0840,
        "usr_sa": 0.1190,
        "usr_docking": 0.2102,
        "success_rate": 0.0484,
        "sec_per_mol": 0.44,
    },
    "LaMGen_FT": {
        "validity": 0.963,
        "int_div": 0.864,
        "usr_qed": 0.1287,
        "usr_sa": 0.2130,
        "usr_docking": 0.3301,
        "success_rate": 0.0846,
        "sec_per_mol": 0.44,
    },
}

OFFICIAL_ONCOLOGY_LAMGEN_TOP500: Dict[str, Dict[str, float]] = {
    "EGFR_HER2": {
        "top10_max_vina": -10.79,
        "max_vina_mean": -8.79,
        "max_vina_std": 1.05,
        "mean_vina": -9.38,
        "qed_mean": 0.361,
        "sa_mean": 3.001,
        "sec_per_mol": 0.44,
    },
    "PI3K_mTOR": {
        "top10_max_vina": -9.29,
        "max_vina_mean": -8.09,
        "max_vina_std": 0.63,
        "mean_vina": -8.55,
        "qed_mean": 0.462,
        "sa_mean": 2.893,
        "sec_per_mol": 0.44,
    },
    "LSD1_HDAC6": {
        "top10_max_vina": -9.47,
        "max_vina_mean": -8.11,
        "max_vina_std": 0.79,
        "mean_vina": -8.67,
        "qed_mean": 0.343,
        "sa_mean": 2.271,
        "sec_per_mol": 0.44,
    },
    "EGFR_HER2_VEGFR2": {
        "top10_max_vina": -9.51,
        "max_vina_mean": -7.40,
        "max_vina_std": 2.83,
        "mean_vina": -8.10,
        "qed_mean": 0.330,
        "sa_mean": 2.854,
        "sec_per_mol": 0.44,
    },
}
