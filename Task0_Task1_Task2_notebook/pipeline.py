"""Integrated pipeline: enhancement -> bone segmentation -> fracture and hardware detection.

Usage:
    python pipeline.py path/to/xray.jpg
    python pipeline.py path/to/xray.jpg --out my_figure.png

Saves one figure with four panels:
    1. original   2. enhanced   3. bone mask overlay       4. fracture candidates and hardware classification


"""

import argparse
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.filters import frangi, sato, threshold_multiotsu, threshold_otsu
from skimage.morphology import disk

SEED = 42

# ---- Frozen settings from the notebook (Task 1, Task 2) ----
NLM_STRENGTH = 5
CLAHE_CLIP = 3
CLAHE_TILES = 16

CANNY_SIGMA = 1.2
CANNY_MEDIAN_RATIO = 0.33
RIDGE_SIGMAS = (1.0, 2.0, 3.0, 5.0)
FRANGI_WEIGHT = 0.8
FUSION_WEIGHTS = {'ridge': 0.3, 'canny': 0.1, 'keypoint': 0.6}
# Use the notebook's SURF cutoff when available; retain the existing SIFT fallback cutoff.
FRACTURE_THRESHOLDS = {
    'SURF': 0.015873015873015872,
    'SIFT': 0.01391941391941392,
}
MAX_KEYPOINTS = 1200
BOXES_TO_SHOW = 5
CANDIDATE_MIN_AREA_FRACTION = 0.0002   # ignore regions smaller than 0.02% of the image
CANDIDATE_MAX_AREA_FRACTION = 0.02     # ignore regions larger than 2% of the image

HARDWARE_PERCENTILE = 99.5
HARDWARE_MIN_INTENSITY = 220
HARDWARE_WEIGHTS = np.array([0.75, 0.25])
HARDWARE_SCALES = np.array([0.03553766486814485, 0.154324685982552])
HARDWARE_THRESHOLD = 0.3764466448321713


# ---------------- Stage 1: enhancement (Task 1) ----------------
def enhance(img):
    """NLM denoising (h = 5), then CLAHE (clip 3, 16 x 16 tiles)."""
    big = max(img.shape) / 2880 > 0.5
    if big:
        denoised = cv2.fastNlMeansDenoising(img, None, NLM_STRENGTH, 7, 21)
    else:
        denoised = cv2.fastNlMeansDenoising(img, None, NLM_STRENGTH, 5, 11)
    tool = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILES, CLAHE_TILES))
    return tool.apply(denoised)


# ---------------- Stage 2: bone segmentation (Task 3, GrabCut) ----------------
def clean_mask(mask):
    """Remove isolated specks, bridge small gaps, and fill only small holes."""
    opening_radius = max(1, round(max(mask.shape) * 0.001))
    closing_radius = 2 * opening_radius
    minimum_area = max(16, round(mask.size * 0.00005))

    pad = opening_radius + closing_radius
    padded = np.pad(mask, pad, mode='edge')
    opened = ndi.binary_opening(padded, structure=disk(opening_radius))
    closed = ndi.binary_closing(opened, structure=disk(closing_radius))
    closed = closed[pad:-pad, pad:-pad]
    components, _ = ndi.label(closed)
    sizes = np.bincount(components.ravel())
    keep = sizes >= minimum_area
    keep[0] = False
    foreground = keep[components]

    holes = ndi.binary_fill_holes(foreground) & ~foreground
    hole_labels, _ = ndi.label(holes)
    small = np.bincount(hole_labels.ravel()) <= 2 * minimum_area
    small[0] = False
    return foreground | small[hole_labels]


def grabcut_bone_score(image):
    """Grow bone from Otsu seeds with GrabCut; score = signed distance to the mask edge."""
    height, width = image.shape
    shrink = min(1.0, 768 / max(height, width))
    if shrink < 1.0:
        small = cv2.resize(image, (round(width * shrink), round(height * shrink)), interpolation=cv2.INTER_AREA)
    else:
        small = image

    if np.unique(small).size < 3:
        return image.astype(np.float32) - float(threshold_otsu(image))

    low_cutoff, high_cutoff = threshold_multiotsu(small, classes=3)
    otsu_cutoff = threshold_otsu(small)
    labels = np.full(small.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    labels[small > otsu_cutoff] = cv2.GC_PR_FGD
    labels[small > high_cutoff] = cv2.GC_FGD
    labels[small <= low_cutoff] = cv2.GC_BGD

    try:
        cv2.setRNGSeed(SEED)
        color = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        background_model = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros((1, 65), dtype=np.float64)
        cv2.grabCut(color, labels, None, background_model, foreground_model, 5, cv2.GC_INIT_WITH_MASK)
        bone = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    except cv2.error:
        bone = small > otsu_cutoff

    inside = cv2.distanceTransform(bone.astype(np.uint8), cv2.DIST_L2, 3)
    outside = cv2.distanceTransform((~bone).astype(np.uint8), cv2.DIST_L2, 3)
    score = ((inside - outside) / max(small.shape)).astype(np.float32)
    return cv2.resize(score, (width, height), interpolation=cv2.INTER_LINEAR)


def segment_bone(enhanced):
    return clean_mask(grabcut_bone_score(enhanced) > 0)


# ---------------- Stage 3a: fracture candidates (Task 2a and 2b) ----------------
def normalized_map(score):
    score = np.asarray(score, dtype=np.float32)
    low, high = float(score.min()), float(score.max())
    if high <= low:
        return np.zeros_like(score)
    return (score - low) / (high - low)


def gaussian_keypoint_map(shape, points):
    score = np.zeros(shape, dtype=np.float32)
    if not points:
        return score
    sigma = max(3.0, 0.006 * max(shape))
    radius = int(round(3 * sigma))
    for x, y, weight in points:
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - radius), min(shape[1], xi + radius + 1)
        y0, y1 = max(0, yi - radius), min(shape[0], yi + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        score[y0:y1, x0:x1] += weight * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return normalized_map(score)


def keypoint_map(img):
    try:
        detector = cv2.xfeatures2d.SURF_create(hessianThreshold=400)
        detector_name = 'SURF'
    except (AttributeError, cv2.error):
        detector = cv2.SIFT_create()
        detector_name = 'SIFT'

    keypoints = detector.detect(img, None)
    keypoints = sorted(keypoints, key=lambda k: k.response, reverse=True)[:MAX_KEYPOINTS]
    points = [(float(k.pt[0]), float(k.pt[1]), max(float(k.response), 1e-6)) for k in keypoints]
    return gaussian_keypoint_map(img.shape, points), detector_name


def canny_map(img, bone):
    median = float(np.median(img[bone]))
    low = max(0.0, (1 - CANNY_MEDIAN_RATIO) * median) / 255.0
    high = min(255.0, (1 + CANNY_MEDIAN_RATIO) * median) / 255.0
    edges = canny(img.astype(np.uint8), sigma=CANNY_SIGMA, low_threshold=low, high_threshold=high)
    return normalized_map(edges.astype(np.float32))


def ridge_map(img):
    x = img.astype(np.float32) / 255.0
    frangi_map = np.nan_to_num(frangi(x, sigmas=RIDGE_SIGMAS, black_ridges=True))
    sato_map = np.nan_to_num(sato(x, sigmas=RIDGE_SIGMAS, black_ridges=True))
    for array in (frangi_map, sato_map):
        array -= array.min()
        if array.max() > 0:
            array /= array.max()
    return normalized_map(FRANGI_WEIGHT * frangi_map + (1 - FRANGI_WEIGHT) * sato_map)


def fracture_score(enhanced, bone):
    ridge = ridge_map(enhanced)
    edges = canny_map(enhanced, bone)
    ridge[~bone] = 0
    edges[~bone] = 0
    keypoints, detector_name = keypoint_map(enhanced)
    keypoints *= bone
    score = normalized_map(FUSION_WEIGHTS['ridge'] * ridge + FUSION_WEIGHTS['canny'] * edges
                           + FUSION_WEIGHTS['keypoint'] * keypoints)
    return score, detector_name


def candidate_regions(score, bone, threshold):
    """Boxes around connected regions above the threshold, highest average score first.

    Very small regions (specks) and very large ones (a whole limb merged into one blob)
    are left out, because neither is a useful fracture candidate.
    """
    binary = ((score >= threshold) & bone).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    binary &= bone.astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    smallest = CANDIDATE_MIN_AREA_FRACTION * score.size
    largest = CANDIDATE_MAX_AREA_FRACTION * score.size
    boxes = []
    for index in range(1, len(stats)):
        x, y, w, h, area = stats[index]
        if smallest <= area <= largest:
            average = float(score[labels == index].mean())
            boxes.append((int(x), int(y), int(x + w - 1), int(y + h - 1), int(area), average))
    boxes.sort(key=lambda box: -box[5])
    return boxes


# ---------------- Stage 3b: hardware detection (Task 2c) ----------------
def hardware_score_of(enhanced):
    """Return one hardware score for the whole image (the detector scores images; it does not locate implants)."""
    scale = 1024 / max(enhanced.shape)
    size = tuple(round(d * scale) for d in enhanced.shape[::-1])
    image = cv2.resize(enhanced, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    threshold = max(HARDWARE_MIN_INTENSITY, np.percentile(image, HARDWARE_PERCENTILE))
    bright = (image >= threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edges = np.zeros_like(bright)
    component_score = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 24:
            continue
        _, (width, height), _ = cv2.minAreaRect(contour)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if min(width, height) == 0 or hull_area == 0:
            continue
        elongation = max(width, height) / min(width, height)
        solidity = area / hull_area
        shape_score = np.sqrt(area) * solidity * min(elongation / 3, 1)
        component_score = max(component_score, shape_score)
        cv2.drawContours(edges, [contour], -1, 255, 1)

    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=18, minLineLength=20, maxLineGap=5)
    longest_line = 0.0
    if lines is not None:
        x1, y1, x2, y2 = lines.reshape(-1, 4).T
        longest_line = float(np.hypot(x2 - x1, y2 - y1).max())

    side = max(image.shape)
    features = np.array([component_score / side, longest_line / side])
    score = float((features / HARDWARE_SCALES) @ HARDWARE_WEIGHTS)

    return score


# ---------------- Figure ----------------
def make_figure(original, enhanced, bone, fracture_boxes, hardware_score, detector_name, title, out_path):
    has_hardware = hardware_score >= HARDWARE_THRESHOLD
    fig, axes = plt.subplots(1, 4, figsize=(24, 7.5))

    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('1. Original')

    axes[1].imshow(enhanced, cmap='gray')
    axes[1].set_title('2. Enhanced (NLM + CLAHE)')

    axes[2].imshow(enhanced, cmap='gray')
    axes[2].imshow(np.ma.masked_equal(bone.astype(np.uint8), 0), cmap='winter', alpha=0.4, vmin=0, vmax=1)
    axes[2].contour(bone, levels=[0.5], colors='cyan', linewidths=1)
    axes[2].set_title('3. Bone mask overlay (GrabCut)')

    axes[3].imshow(enhanced, cmap='gray')
    for number, (x1, y1, x2, y2, _, _) in enumerate(fracture_boxes, start=1):
        axes[3].add_patch(plt.Rectangle((x1, y1), x2 - x1 + 1, y2 - y1 + 1,
                                        fill=False, edgecolor='yellow', linewidth=2))
        axes[3].text(x1, max(y1 - 6, 0), 'fracture candidate ' + str(number), color='yellow', fontsize=9,
                     bbox=dict(facecolor='black', alpha=0.6, pad=1))
    axes[3].set_title('4. Fracture candidates and hardware classification')

    if has_hardware:
        verdict = 'Keypoint detector: ' + detector_name
        verdict += '\nHardware: LIKELY in this image'
    else:
        verdict = 'Keypoint detector: ' + detector_name
        verdict += '\nHardware: not detected'
    verdict += '\nscore ' + format(hardware_score, '.3f') + ' vs cutoff ' + format(HARDWARE_THRESHOLD, '.3f')
    axes[3].text(0.02, 0.02, verdict, transform=axes[3].transAxes, color='white', fontsize=11, va='bottom',
                 bbox=dict(facecolor='black', alpha=0.7, pad=4))

    for axis in axes:
        axis.axis('off')
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def run(image_path, out_path):
    start = time.time()
    original = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise FileNotFoundError('Could not read the image: ' + str(image_path))
    np.random.seed(SEED)
    cv2.setRNGSeed(SEED)

    print('1/4 Enhancing...', flush=True)
    enhanced = enhance(original)
    print('2/4 Segmenting bone...', flush=True)
    bone = segment_bone(enhanced)
    print('3/4 Finding fracture candidates...', flush=True)
    score, detector_name = fracture_score(enhanced, bone)
    threshold = FRACTURE_THRESHOLDS[detector_name]
    regions = candidate_regions(score, bone, threshold)
    print('4/4 Checking for hardware...', flush=True)
    hardware_score = hardware_score_of(enhanced)

    make_figure(original, enhanced, bone, regions[:BOXES_TO_SHOW], hardware_score,
                detector_name, Path(image_path).name, out_path)
    print('Bone covers', format(bone.mean(), '.1%'), 'of the image;', len(regions), 'candidate regions found;',
          'hardware score', format(hardware_score, '.2f'))
    print('Keypoint detector:', detector_name, 'threshold:', format(threshold, '.6f'))
    print('Saved:', out_path, '(' + format(time.time() - start, '.0f') + ' s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Four-panel X-ray pipeline figure.')
    parser.add_argument('image', help='path to an X-ray image (jpg or png)')
    parser.add_argument('--out', help='output figure path (default: results/pipeline/<name>_pipeline.png)')
    arguments = parser.parse_args()

    default_out = Path(__file__).resolve().parent / 'results' / 'pipeline' / (Path(arguments.image).stem + '_pipeline.png')
    run(arguments.image, Path(arguments.out) if arguments.out else default_out)