"""Export structured JSON and HTML dossiers for the top-ranked candidates."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.interpretation.atom_attribution import AtomAttribution
from trc_topogen.interpretation.context_attribution import ContextFeatureAttribution
from trc_topogen.models.predictors.bias_predictor import BiasPredictor
from trc_topogen.ranking.dossier_builder import DossierBuilder
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("export_dossier")
    ranked = pd.read_parquet("data/processed/candidates/ranked_candidates.parquet")
    top_n = min(100, len(ranked))
    chemistry_filter = ChemistryFilter(config)
    featurizer = MolecularFeaturizer(config)
    bias_predictor = BiasPredictor(config)
    bias_ckpt = Path("data/processed/models/bias_predictor_best.pt")
    if bias_ckpt.exists():
        state = torch.load(bias_ckpt, map_location="cpu")
        bias_predictor.load_state_dict(state.get("model_state_dict", state), strict=False)
    bias_predictor.eval()
    attributor = AtomAttribution(bias_predictor)
    context_attributor = ContextFeatureAttribution(bias_predictor)
    builder = DossierBuilder(chemistry_filter)
    out_dir = Path("data/processed/dossiers")
    out_dir.mkdir(parents=True, exist_ok=True)
    html_parts = [
        "<html><head><title>TRC-TopoGen Candidate Dossiers</title>",
        "<style>body{font-family:Helvetica,Arial,sans-serif;margin:24px;} .candidate{border:1px solid #ddd;padding:16px;margin:12px 0;border-radius:8px;} input{padding:8px;width:360px;} .meta{color:#555;font-size:14px;} svg{max-width:360px;}</style>",
        "<script>function filterCards(){const q=document.getElementById('search').value.toLowerCase();document.querySelectorAll('.candidate').forEach(card=>{card.style.display=card.dataset.smiles.includes(q)?'block':'none';});}</script>",
        "</head><body><h1>TRC-TopoGen Candidate Dossiers</h1><input id='search' onkeyup='filterCards()' placeholder='Filter by SMILES substring' />",
    ]
    for _, row in ranked.head(top_n).iterrows():
        dossier = builder.build_dossier(
            row["smiles"],
            row.to_dict(),
            bias_predictor,
            featurizer,
            attributor,
            context_attributor,
            list(config.genomics.trc_score.include_features),
        )
        dossier_path = out_dir / f"{abs(hash(row['smiles']))}.json"
        dossier_path.write_text(json.dumps(dossier, indent=2), encoding="utf-8")
        html_parts.append(
            "<div class='candidate' data-smiles='{smiles}'>"
            "<h2>{smiles}</h2>"
            "<div class='meta'>rank_score={rank:.3f} bias_ratio={bias:.3f} novelty={novelty:.3f}</div>"
            "{svg}"
            "<p>{rationale}</p>"
            "</div>".format(
                smiles=row["smiles"],
                rank=float(row.get("rank_score", 0.0)),
                bias=float(row.get("bias_ratio", row.get("bias_ratio_mean", 0.0))),
                novelty=float(row.get("novelty_score", 0.0)),
                svg=dossier.get("structure_svg", ""),
                rationale=dossier["rationale"],
            )
        )
    html_parts.append("</body></html>")
    (out_dir / "dossier_report.html").write_text("\n".join(html_parts), encoding="utf-8")
    ranked.head(top_n).to_csv(out_dir / "dossier_summary.csv", index=False)
    logger.info("Exported %d dossiers.", top_n)


if __name__ == "__main__":
    main()
