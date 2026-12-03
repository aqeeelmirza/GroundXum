<div align="center">

# GroundXum: Entity-level Hallucination Audit for Generative Video Summarization

<a href="https://orcid.org/0009-0004-1832-297X"><b>Maham Nazir</b></a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://orcid.org/0000-0002-0523-6042"><b>Marco Cristani</b></a><sup>2</sup> &nbsp;·&nbsp;
<a href="https://orcid.org/0000-0002-0015-5534"><b>Francesco Setti</b></a><sup>2</sup> &nbsp;·&nbsp;
<a href="https://orcid.org/0009-0000-5095-605X"><b>Muhammad Aqeel</b></a><sup>2</sup>

<sup>1</sup>Beihang University, China &nbsp;&nbsp; <sup>2</sup>University of Verona, Italy

<img src="https://img.shields.io/badge/RRPR%20%40%20ICPR-2026-blue" alt="RRPR @ ICPR 2026">
<img src="https://img.shields.io/badge/CVIU-under%20review-lightgrey" alt="CVIU under review">
<img src="https://img.shields.io/badge/License-MIT-yellowgreen" alt="License MIT">
<img src="https://img.shields.io/badge/Data-CC%20BY--NC%204.0-green" alt="Data license CC BY-NC 4.0">

</div>

---

GroundXum audits hallucination in generative video summarization by extracting the entities a summary names and testing whether each is visually observable in the source video, using BLIP-ITM and CLIP as grounding scorers and Qwen2.5-VL-7B as the visual-presence judge.

## Papers

> **Video-Grounded Factuality: An Entity-level Hallucination Audit for Generative Video Summarization and Its Sensitivity to Design Choices**  
> M. Nazir, F. Setti, M. Aqeel  
> Computer Vision and Image Understanding, under review

> **Auditing the Auditor: A Reproducibility Study of Grounded Hallucination Auditing in Video Summarization**  
> M. Nazir, M. Cristani, F. Setti, M. Aqeel  
> Reproducible Research in Pattern Recognition (RRPR 2026), International Conference on Pattern Recognition (ICPR 2026), Springer Nature

Every table and figure in the RRPR paper regenerates from the cached outputs in this repository. All analyses except the judge-prompt sweep and the determinism check run on CPU in under 30 seconds and need neither the source videos nor a GPU.

## Repository structure

```
groundxum/
├── grounding/ground.py          # grounding operator: scores entities against frames
├── kg_extraction/extract.py     # extraction operator: entity graph from summary text
├── annotation/
│   ├── auto_annotate.py         # VLM judge over frame grids
│   └── make_grids.py            # render 4x4 keyframe grids
├── sweeps/                      # reproducibility sweep scripts
│   ├── _common.py
│   ├── sweep_threshold.py
│   ├── sweep_aggregation.py
│   ├── sweep_frames_cached.py
│   ├── sweep_judge_prompt.py
│   └── sweep_per_type.py
├── outputs/
│   ├── grounding/               # cached per-frame grounding scores
│   ├── annotation/              # VLM judge verdicts and human judgment labels
│   └── results/                 # sweep CSVs
├── prompts/extract.md           # LLM entity extraction prompt
├── master_analysis.py           # reproduces all aggregate numbers
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt

# Ollama models (required only for the judge and the extractor)
ollama pull qwen2.5vl:7b
ollama pull qwen2.5:14b-instruct
```

Hardware: a single NVIDIA GPU with 24 GB VRAM (tested on an RTX 4090) for the GPU steps. The CPU-only analyses (threshold, aggregation, keyframes, per-type) need no GPU.

## Reproducing the RRPR paper

All commands run from the repository root.

| Result | Script | Compute |
|---|---|---|
| Table 2: threshold stability | `sweeps/sweep_threshold.py` | CPU |
| Table 3: aggregation sensitivity | `sweeps/sweep_aggregation.py` | CPU |
| Fig. 2 and Table 4: keyframe sensitivity | `sweeps/sweep_frames_cached.py` | CPU |
| Table 5: judge-prompt kappa | `sweeps/sweep_judge_prompt.py` | GPU |
| Tables 6 to 8: per-type human agreement | `sweeps/sweep_per_type.py` | CPU |
| All aggregate numbers | `master_analysis.py` | CPU |

```bash
# Table 2
python sweeps/sweep_threshold.py --scorer clip \
  --entry "MM=outputs/grounding/youcook2/mm_blip_clip.jsonl=outputs/annotation/vlm/youcook2_mm_blip_full.jsonl=outputs/annotation/judegements/youcook2_mm_blip_judgments.jsonl" \
  --entry "TXT=outputs/grounding/youcook2/blip_base_clip.jsonl=outputs/annotation/vlm/youcook2_blip_base_full.jsonl=outputs/annotation/judegements/youcook2_blip_base_judgments.jsonl" \
  --grid 60 --out outputs/results/sweep_threshold_youcook2_clip.csv

# Table 3
python sweeps/sweep_aggregation.py \
  --entry "MM=outputs/grounding/youcook2/mm_blip_clip.jsonl=outputs/annotation/vlm/youcook2_mm_blip_full.jsonl" \
  --entry "TXT=outputs/grounding/youcook2/blip_base_clip.jsonl=outputs/annotation/vlm/youcook2_blip_base_full.jsonl" \
  --grid 60 --out outputs/results/sweep_aggregation_youcook2_clip.csv

# Fig. 2 and Table 4
python sweeps/sweep_frames_cached.py --scorer clip --thresh 0.20 \
  --entry "MM=outputs/grounding/youcook2/mm_blip_clip.jsonl=outputs/annotation/vlm/youcook2_mm_blip_full.jsonl" \
  --entry "TXT=outputs/grounding/youcook2/blip_base_clip.jsonl=outputs/annotation/vlm/youcook2_blip_base_full.jsonl" \
  --ks 1,2,4,8,16 --ref-k 16 --out outputs/results/sweep_frames_cached_youcook2_clip.csv

# Table 5 (GPU and keyframe grids required)
python sweeps/sweep_judge_prompt.py \
  --judgments outputs/annotation/judegements/youcook2_mm_blip_judgments.jsonl \
  --csv outputs/annotation/youcook2_mm_blip.csv \
  --variants v0_original,v1_reworded,v2_cot,v3_no_ambiguous,v4_order_swap \
  --out outputs/results/sweep_judge_prompt_youcook2_mm.csv \
  --pred-out outputs/results/sweep_judge_prompt_youcook2_mm_preds.jsonl

# Tables 6 to 8
python sweeps/sweep_per_type.py --datasets youcook2,videoxum --models mm,blip \
  --out outputs/results/sweep_per_type.csv

# All aggregate numbers
python master_analysis.py
```

## Keyframe grids

The 4x4 keyframe grids are needed only for the GPU steps (judge-prompt sweep and determinism check). They are hosted on Zenodo:

**[Download keyframe grids](https://zenodo.org/records/21227987?preview=1&token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6ImU5NjhlNDIzLWI5NTgtNDhlNC05YTE0LTE2NTBlOTE1NjUyNiIsImRhdGEiOnt9LCJyYW5kb20iOiIwMjVhZDU1OGM5MWIxMzQ5ZGQ4YTllMDY1NWU4OGEzOSJ9.d4lOLDfKsF87-OwPi2wrxfrMaG7g0uca91V-A01wFxRCWXJGa6pdiYc1I1sMSry5syhI_AiY17k0KJwG4TW_tg)**

| File | Contents | Size |
|---|---|---|
| `frames_youcook2.zip` | 457 grid PNGs, YouCook2 test split | 593&nbsp;MB |
| `frames_videoxum.zip` | 4,000 grid PNGs, VideoXum test split | 4.72&nbsp;GB |

Verify the downloads with `md5sum -c` against:

```
7c1f734505ce7ebdfc8e46aa60506a8d  frames_youcook2.zip
e2e89b87d026c5224342caeb352b8db0  frames_videoxum.zip
```

Extract both archives to `outputs/annotation/frames/{youcook2,videoxum}/`. The RRPR GPU steps use only the YouCook2 grids, so `frames_youcook2.zip` alone is enough to reproduce that paper.

The grids are derived from the [YouCook2](http://youcook2.eecs.umich.edu/) and [VideoXum](https://videoxum.github.io/) source videos. The underlying video content remains the property of its original owners; the grids are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial research use, subject to the terms of the source datasets.

## Audited systems

- **MM**: multimodal generative summarizer (cross-modal attention; subject of separate work under review). The audit uses only its generated summaries, which are included in the cached outputs.
- **TXT**: text-only baseline on the same backbone and training data.

## Citation

```bibtex
@inproceedings{nazir2026auditing,
  title     = {Auditing the Auditor: A Reproducibility Study of Grounded Hallucination Auditing in Video Summarization},
  author    = {Nazir, Maham and Cristani, Marco and Setti, Francesco and Aqeel, Muhammad},
  booktitle = {International Conference on Pattern Recognition, Reproducible Research in Pattern Recognition (RRPR 2026)},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  year      = {2026}
}
```

## License

Code: [MIT](LICENSE). Keyframe grids: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), subject to the terms of the source datasets.

## Contact

Muhammad Aqeel: muhammad.aqeel@univr.it
