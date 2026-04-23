"""
main.py
-------
Entry point for the 2DDHE+FCM project.

Usage:
    python main.py --input_dir ./images --output_dir ./results

What it does:
  1. Loads all images from input_dir
  2. Applies all enhancement methods:
       - HE    (standard histogram equalization)
       - BBHE  (bi-histogram equalization)
       - CLAHE (contrast limited adaptive HE)
       - 2DDHE (2D difference HE without correction)
       - 2DDHE+FCM (proposed method — full pipeline)
  3. Saves side-by-side comparison figures to output_dir
  4. Prints a metrics table (MV, EME) for all methods
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')                        # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Project modules (all from scratch) ──────────────────────────────
from image_io import load_image, save_image
from baselines import (histogram_equalization,
                       bbhe,
                       clahe,
                       apply_to_color)
from pipeline import enhance_color_image, enhance_color_image_no_correction
from metrics import compute_all_metrics


# ────────────────────────────────────────────────────────────────────
# Supported image extensions
# ────────────────────────────────────────────────────────────────────
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def get_image_paths(input_dir):
    paths = []
    for fname in sorted(os.listdir(input_dir)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in IMAGE_EXTS:
            paths.append(os.path.join(input_dir, fname))
    return paths


# ────────────────────────────────────────────────────────────────────
# Process one image through all methods
# ────────────────────────────────────────────────────────────────────

def process_image(img_path, output_dir, w=7, c=5):
    """
    Run all enhancement methods on a single image.
    Saves comparison figure and individual result images.
    Returns metrics dict.
    """
    name = os.path.splitext(os.path.basename(img_path))[0]
    print(f"\n{'='*60}")
    print(f"Image: {name}")
    print(f"{'='*60}")

    # ── Load ─────────────────────────────────────────────────────────
    img = load_image(img_path)
    print(f"Loaded: {img.shape[1]}×{img.shape[0]} pixels")

    results = {'Original': img}
    metrics = {'Original': compute_all_metrics(img)}

    # ── Baseline 1: HE ───────────────────────────────────────────────
    print("\n[1/5] Applying HE...")
    he = apply_to_color(img, histogram_equalization)
    results['HE'] = he
    metrics['HE'] = compute_all_metrics(he)
    print(f"      Done. MV={metrics['HE']['MV']:.1f}  EME={metrics['HE']['EME']:.1f}")

    # ── Baseline 2: BBHE ─────────────────────────────────────────────
    print("\n[2/5] Applying BBHE...")
    bh = apply_to_color(img, bbhe)
    results['BBHE'] = bh
    metrics['BBHE'] = compute_all_metrics(bh)
    print(f"      Done. MV={metrics['BBHE']['MV']:.1f}  EME={metrics['BBHE']['EME']:.1f}")

    # ── Baseline 3: CLAHE ────────────────────────────────────────────
    print("\n[3/5] Applying CLAHE...")
    cl = apply_to_color(img, clahe, tile_size=16, clip_limit=40)
    results['CLAHE'] = cl
    metrics['CLAHE'] = compute_all_metrics(cl)
    print(f"      Done. MV={metrics['CLAHE']['MV']:.1f}  EME={metrics['CLAHE']['EME']:.1f}")

    # ── Intermediate: 2DDHE without correction ───────────────────────
    print("\n[4/5] Applying 2DDHE (no correction)...")
    d2 = enhance_color_image_no_correction(img, w=w, verbose=True)
    results['2DDHE'] = d2
    metrics['2DDHE'] = compute_all_metrics(d2)
    print(f"      Done. MV={metrics['2DDHE']['MV']:.1f}  EME={metrics['2DDHE']['EME']:.1f}")

    # ── Proposed: 2DDHE + FCM ────────────────────────────────────────
    print("\n[5/5] Applying 2DDHE+FCM (proposed method)...")
    prop = enhance_color_image(img, w=w, c=c, verbose=True)
    results['2DDHE+FCM'] = prop
    metrics['2DDHE+FCM'] = compute_all_metrics(prop)
    print(f"      Done. MV={metrics['2DDHE+FCM']['MV']:.1f}  EME={metrics['2DDHE+FCM']['EME']:.1f}")

    # ── Save individual result images ────────────────────────────────
    img_out_dir = os.path.join(output_dir, name)
    os.makedirs(img_out_dir, exist_ok=True)
    for method_name, result in results.items():
        save_image(result, os.path.join(img_out_dir, f"{method_name}.png"))

    # ── Save comparison figure ───────────────────────────────────────
    save_comparison_figure(results, metrics, name, img_out_dir)

    # ── Save histogram comparison ────────────────────────────────────
    save_histogram_figure(results, name, img_out_dir)

    return metrics


# ────────────────────────────────────────────────────────────────────
# Visualization helpers
# ────────────────────────────────────────────────────────────────────

def save_comparison_figure(results, metrics, name, out_dir):
    """Save a side-by-side comparison of all methods with metrics."""
    methods = list(results.keys())
    n = len(methods)

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    fig.suptitle(f"Enhancement Comparison — {name}", fontsize=13, fontweight='bold', y=1.01)

    for ax, method in zip(axes, methods):
        img_show = results[method]
        ax.imshow(img_show)
        ax.axis('off')
        mv  = metrics[method]['MV']
        eme = metrics[method]['EME']
        title = f"{method}\nMV={mv:.1f} | EME={eme:.1f}"
        color = '#1a7abf' if method == '2DDHE+FCM' else 'black'
        ax.set_title(title, fontsize=9, color=color,
                     fontweight='bold' if method == '2DDHE+FCM' else 'normal')

    plt.tight_layout()
    fig_path = os.path.join(out_dir, f"{name}_comparison.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Comparison figure saved: {fig_path}")


def save_histogram_figure(results, name, out_dir):
    """Save histogram plots for original and all enhanced versions."""
    methods = list(results.keys())
    n = len(methods)
    L = 256

    fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 6))
    fig.suptitle(f"Images and Histograms — {name}", fontsize=12, fontweight='bold')

    for col, method in enumerate(methods):
        img = results[method]

        # Top row: image
        axes[0, col].imshow(img)
        axes[0, col].axis('off')
        axes[0, col].set_title(method, fontsize=9,
                                fontweight='bold' if method == '2DDHE+FCM' else 'normal')

        # Bottom row: histogram (luminance)
        gray = img.astype(np.float64).mean(axis=2).ravel().astype(np.int32)
        hist = np.zeros(L, dtype=np.float64)
        np.add.at(hist, gray, 1.0)
        hist = hist / hist.sum()

        color = '#1a7abf' if method == '2DDHE+FCM' else '#555555'
        axes[1, col].bar(np.arange(L), hist, color=color, width=1.0, alpha=0.8)
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_xlabel("Grey Level", fontsize=7)
        axes[1, col].set_ylabel("Frequency", fontsize=7)
        axes[1, col].tick_params(labelsize=6)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, f"{name}_histograms.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Histogram figure saved: {fig_path}")


def print_metrics_table(all_metrics):
    """Print a formatted metrics table for all images and methods."""
    methods = ['Original', 'HE', 'BBHE', 'CLAHE', '2DDHE', '2DDHE+FCM']

    print("\n" + "═" * 80)
    print("METRICS SUMMARY")
    print("═" * 80)

    # Header
    col_w = 14
    header = f"{'Image':<20}" + "".join(f"{'MV':>{col_w//2}}{'EME':>{col_w//2}}" for _ in methods)
    method_row = f"{'':20}" + "".join(f"{m:>{col_w}}" for m in methods)
    sub_row    = f"{'':20}" + "".join(f"{'MV':>{col_w//2}}{'EME':>{col_w//2}}" for _ in methods)

    print(method_row)
    print(sub_row)
    print("-" * 80)

    for img_name, img_metrics in all_metrics.items():
        row = f"{img_name:<20}"
        for m in methods:
            if m in img_metrics:
                mv  = img_metrics[m]['MV']
                eme = img_metrics[m]['EME']
                row += f"{mv:>{col_w//2}.1f}{eme:>{col_w//2}.1f}"
            else:
                row += f"{'N/A':>{col_w//2}}{'N/A':>{col_w//2}}"
        print(row)

    print("═" * 80)
    print("MV = Mean Value (brightness ↑), EME = Measure of Enhancement (contrast ↑)")


# ────────────────────────────────────────────────────────────────────
# Main entry point
# ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='2DDHE+FCM Dark Image Enhancement (Wang et al., ICIP 2023)'
    )
    parser.add_argument('--input_dir',  type=str, default='./images',
                        help='Directory containing input dark images')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save enhanced images and figures')
    parser.add_argument('--window',     type=int, default=7,
                        help='Neighborhood window size w (default 7)')
    parser.add_argument('--clusters',   type=int, default=5,
                        help='Number of FCM clusters c (default 5)')
    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Find images ───────────────────────────────────────────────────
    img_paths = get_image_paths(args.input_dir)
    if not img_paths:
        print(f"No images found in '{args.input_dir}'")
        print("Supported formats: .jpg, .jpeg, .png, .bmp, .tiff")
        sys.exit(1)

    print(f"Found {len(img_paths)} image(s) in '{args.input_dir}'")
    print(f"Results will be saved to '{args.output_dir}'")
    print(f"Parameters: window={args.window}, clusters={args.clusters}")

    # ── Process each image ────────────────────────────────────────────
    all_metrics = {}
    for img_path in img_paths:
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        try:
            metrics = process_image(img_path, args.output_dir,
                                    w=args.window, c=args.clusters)
            all_metrics[img_name] = metrics
        except Exception as e:
            print(f"  ERROR processing {img_name}: {e}")
            import traceback
            traceback.print_exc()

    # ── Print summary metrics table ───────────────────────────────────
    if all_metrics:
        print_metrics_table(all_metrics)

    print(f"\nDone! All results saved in '{args.output_dir}'")


if __name__ == '__main__':
    main()
