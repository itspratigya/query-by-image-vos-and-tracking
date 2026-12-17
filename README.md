# Query-by-Image Video Object Search and Tracking Using SAM 2
 
Give the system a picture of an object, and it finds that object in a video and tracks it through every frame, with no manual clicks or boxes.
 
SAM 2 normally needs a user to prompt the target on a specific frame. This project adds a training-free search stage in front of it: SAM 2.1 proposes candidate regions, DINOv2 matches them to the query image, and the best match becomes the box prompt for SAM 2.1 tracking.
 
**Authors:** Pratigya Ranjan (search) and Manju Tadi (tracking)
 
## How it works
 
```mermaid
flowchart TD
    Q["Query image (one target object)"] --> QE["DINOv2 embedding"]
    V["Video frames (DAVIS 2017)"] --> S["Frame sampling (Sample every 5th frame)"]
    S --> C["SAM 2.1 candidate masks generation"]
    C --> CE["DINOv2 embeddings, cached per video"]
    QE --> M["Cosine similarity and ranking"]
    CE --> M
    M --> D{Score and margin pass?}
    D -- No --> A["Abstain"]
    D -- Yes --> P["Seed: frame index + box"]
    P --> T["SAM 2.1 tracking, forward and backward"]
    T --> O["Object masks for the whole video"]
```
 
1. **Index:** sample frames, generate candidate masks, and cache their embeddings. This runs once per video and is reused for every query.
2. **Search:** embed the query image and rank the candidates by cosine similarity.
3. **Decide:** accept the top match as a seed, or abstain if it fails the thresholds.
4. **Track:** prompt SAM 2.1 with the seed's frame and box, propagate in both directions, and merge the results.
 
## Results
 
Evaluated on DAVIS 2017 with 140 query-target pairs.
 
### Search
 
| Metric | Value |
|---|---|
| Recall@1 (box IoU ≥ 0.5) | 0.75 |
| Seeds produced | 123 of 140 |
| Abstention rate | 12% (17 of 140) |
| Candidate coverage (IoU ≥ 0.4) | about 0.75 |
 
Tuning SAM's quality filters mattered far more than a denser point grid. On batch 1, coverage rose from 0.21 with default settings to 0.69 with tuned settings, both on a 16 × 16 grid.
 
### Tracking
 
Each of the 123 accepted queries was tracked twice from the same frame: once with the retrieved box and once with an oracle box derived from the ground-truth mask.
 
| Metric | Retrieved box | Oracle box |
|---|---|---|
| Prompt box IoU | 0.794 | 1.000 |
| Initial IoU | 0.761 | 0.868 |
| Mean J | 0.754 | 0.852 |
| Mean F | 0.697 | 0.786 |
| **J&F** | **0.726** | **0.819** |
| Tracking FPS (T4) | 2.18 | 2.18 |
 
Retrieved boxes keep 88.6% of the oracle J&F. This covers accepted queries only; the 17 abstentions are not included.
 
A separate oracle-only run on DAVIS, prompted from a middle frame, gave a J&F of 0.798.
 
## Repository structure
 
```
.
├── docs/               # Project report
├── figures/            # Diagrams and plots
├── notebooks/          # Colab notebooks for search and tracking
├── results/
│   ├── search/         # Seeds and search metrics
│   └── track/          # Tracking metrics
├── .gitignore
├── README.md
└── requirements.txt
```
 
## Setup
 
The project was run on Google Colab (free tier) with an NVIDIA T4 GPU. A GPU is required.
 
1. Clone the repository and install the dependencies:
 
   ```bash
   git clone https://github.com/itspratigya/query-by-image-vos-and-tracking.git
   cd query-by-image-vos-and-tracking
   pip install -r requirements.txt
   ```
 
2. Install [SAM 2](https://github.com/facebookresearch/sam2) and download the `sam2.1_hiera_small.pt` checkpoint by following the instructions in its repository.
 
3. Download the DAVIS 2017 train and validation sets at 480p from the [DAVIS website](https://davischallenge.org/davis2017/code.html).
 
DINOv2 ViT-B/14 downloads automatically through `torch.hub`.
 
## Usage
 
Open the notebooks in `notebooks/` in Colab, select a GPU runtime, and update the dataset and Drive paths.
 
1. Run the **search** notebook to build the index and generate seeds. Indexing is the slowest step, at around 30 minutes per batch on a T4.
2. Run the **tracking** notebook, which reads those seeds and produces the masks and metrics.
 
### Seed format
 
Seeds connect the two stages. They are stored as a list of dictionaries, with abstentions recorded as `null`. Each seed holds:
 
| Field | Description |
|---|---|
| `frame_idx` | Index of the matched frame |
| `box` | Bounding box in pixels, `[x1, y1, x2, y2]` |
| `score` | Cosine similarity to the query |
| `margin` | Score gap to the best different region in the same frame |
 
## Key parameters
 
| Parameter | Value |
|---|---|
| Frame stride | 5 |
| SAM points per side | 16 |
| `pred_iou_thresh` | 0.75 (default 0.88) |
| `stability_score_thresh` | 0.85 (default 0.95) |
| `box_nms_thresh` | 0.85 (default 0.70) |
| Crop layers | 1 |
| Minimum candidate area | 400 pixels |
| Similarity threshold τ | 0.5 |
| Margin threshold δ | 0 |
| Frames excluded around the query | ±12 |
 
τ and δ are working values and have not been tuned.
 
## Limitations
 
- Query images are cut from the same video using ground-truth masks, so results on photos from other sources may be lower.
- Every query's target appears in its video, so false positives on absent targets were not measured.
- DAVIS videos are short, so long videos and long occlusions are untested.
- There is no comparison against other query localization methods.
 
See the report in `docs/` for the full discussion and future work.
 
## Acknowledgements
 
This project builds on:
 
- [SAM 2](https://github.com/facebookresearch/sam2): Ravi et al., "SAM 2: Segment Anything in Images and Videos," ICLR 2025
- [DINOv2](https://github.com/facebookresearch/dinov2): Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," TMLR 2024
- [DAVIS 2017](https://davischallenge.org/davis2017/code.html): Pont-Tuset et al., "The 2017 DAVIS Challenge on Video Object Segmentation," 2017
 
