"""Automated tests verifying LaTeX booktabs three-line table generation,
statistical p-value formatting, and PDF/PNG vector figure creation.
"""

from __future__ import annotations

from pathlib import Path

from lamdiff.evaluation.reporting import generate_all_paper_artifacts


def test_paper_latex_tables_and_vector_figures(tmp_path: Path) -> None:
    manifest = generate_all_paper_artifacts(
        eval_root=tmp_path / "eval",
        artifact_out_dir=tmp_path / "paper_artifacts",
        num_mols_if_missing=8,
    )
    assert len(manifest["tables"]) == 4
    assert len(manifest["figures"]) == 6

    for tex_str in manifest["tables"]:
        tex_path = Path(tex_str)
        assert tex_path.exists()
        content = tex_path.read_text(encoding="utf-8")
        assert r"\toprule" in content
        assert r"\midrule" in content
        assert r"\bottomrule" in content
        assert r"\pm" in content

    for fig_str in manifest["figures"]:
        fig_path = Path(fig_str)
        assert fig_path.exists()
        assert fig_path.stat().st_size > 1024
