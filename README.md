# Classical Image Processing for Musculoskeletal X-Rays

Group project for MSAI 3135 Image Processing (Clark University, Fall 2026).

We build a classical (non-deep-learning) pipeline for fractured X-rays from the
FracAtlas dataset. The pipeline enhances an image, segments bone, and marks
candidate fractures and orthopedic hardware.

> This is an educational project. It is not a clinical diagnostic tool.

## What the pipeline does

1. Enhance the image (non-local means denoising, then CLAHE).
2. Segment bone (GrabCut seeded from Otsu levels, then morphological cleanup).
3. Score fracture candidates (SIFT keypoint density, ridge filters and Canny edges, inside the bone mask).
4. Check for hardware (bright, elongated shapes and straight lines, one score per image).
5. Save one four-panel figure: original, enhanced, bone mask overlay, detections.

## Repository layout

```
Final_Project_xray_image_processing/
  Curated_30_shortlist/            the 30 images used (jpg)
  Task0_Task1_Task2_notebook/
    Group_Project_Notebook.ipynb   all tasks, run top to bottom
    pipeline.py                    single entry point (one image in, one figure out)
    subset.csv                     image names, region, hardware tag, tuning/evaluation split
    bone_masks/                    hand-labeled bone masks
    bone_masks_second/             second annotator masks (5 images)
    enhanced/                      enhanced images from Task 1
    figures/                       Task 0 and Task 1 figures
    results/                       tables and figures for Tasks 1 to 3 and the pipeline
  requirements.txt
  README.md
```

## Setup

Python 3.11 is recommended.

```
conda create -n msai3135 python=3.11
conda activate msai3135
pip install -r requirements.txt
```

SURF needs an OpenCV build with the nonfree modules. The standard
`opencv-contrib-python` wheel does not include it, so SURF is reported as
unavailable unless you use such a build.

## Run the pipeline on one image

From the `Task0_Task1_Task2_notebook` folder:

```
python pipeline.py Curated_30_shortlist/IMG0002370.jpg
```

The figure is saved to `results/pipeline/<image name>_pipeline.png`. Use
`--out my_figure.png` to choose another path. A large image takes under a
minute. Random seeds are fixed at 42.

## Run the notebook

1. Download FracAtlas (figshare or Kaggle) and place `FracAtlas.zip` in the repository root.
2. Open `Group_Project_Notebook.ipynb`, select the `msai3135` kernel, and run all cells in order.

Task 2 (feature maps) is the slowest part and takes about 20 minutes.

## Data and license

FracAtlas is released under CC BY 4.0. If you use it, cite:

Abedeen, I., Rahman, M. A., Prottyasha, F. Z., Ahmed, T., Chowdhury, T. M., & Shatabda, S. (2023).
FracAtlas: A dataset for fracture classification, localization and segmentation of
musculoskeletal radiographs. Scientific Data, 10, 521.
https://doi.org/10.1038/s41597-023-02432-4

The images are real, de-identified patient scans. Do not attempt to re-identify anyone.
The dataset itself is not stored in this repository.
