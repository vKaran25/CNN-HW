"""
extract_frames.py — Extract a few frames from many videos
==========================================================
Install requirements:
    pip install -r requirements.txt

Usage:
    # Point it at a folder of videos — saves N frames per video
    python extract_frames.py videos/crowd/       dataset/crowd

    # Control how many frames per video (default is 10)
    python extract_frames.py videos/crowd/       dataset/crowd  --per-video 15

    # Skip blurry or shaky frames
    python extract_frames.py videos/crowd/       dataset/crowd  --skip-blur

    # Single video
    python extract_frames.py myvideo.mp4         dataset/gaming

    # Check your dataset totals after extraction
    python extract_frames.py summary
"""

import cv2
import os
import sys
import argparse
import random


SUPPORTED_FORMATS = ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.flv')


# ─────────────────────────────────────────────────────────
#  Blur detection
# ─────────────────────────────────────────────────────────
def is_blurry(frame, threshold=100):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


# ─────────────────────────────────────────────────────────
#  Extract N frames from ONE video
# ─────────────────────────────────────────────────────────
def extract_from_video(video_path, output_folder, per_video=10,
                       skip_blur=False, blur_threshold=100):

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"      Could not open: {os.path.basename(video_path)}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30

    # Skip first and last 3% (logos, fades, black screens)
    start = int(total_frames * 0.03)
    end   = int(total_frames * 0.97)
    if end <= start:
        start, end = 0, total_frames

    # Pick 4x more candidates than needed to survive blur rejection
    pool = random.sample(
        range(start, end),
        min(per_video * 4, end - start)
    )
    pool.sort()

    prefix = os.path.splitext(os.path.basename(video_path))[0]
    saved  = 0

    for frame_idx in pool:
        if saved >= per_video:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        if skip_blur and is_blurry(frame, blur_threshold):
            continue

        filename = os.path.join(output_folder, f"{prefix}_{frame_idx:06d}.jpg")
        cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1

    cap.release()
    return saved


# ─────────────────────────────────────────────────────────
#  Process a FOLDER of videos
# ─────────────────────────────────────────────────────────
def extract_from_folder(videos_folder, output_folder, per_video=10,
                        skip_blur=False, blur_threshold=100):

    os.makedirs(output_folder, exist_ok=True)

    videos = sorted([
        f for f in os.listdir(videos_folder)
        if f.lower().endswith(SUPPORTED_FORMATS)
    ])

    if not videos:
        print(f"  No video files found in: {videos_folder}")
        print(f"  Supported formats: {', '.join(SUPPORTED_FORMATS)}")
        return

    print(f"\n  Found {len(videos)} video(s) — saving {per_video} frames each\n")

    total_saved = 0
    for i, video_file in enumerate(videos, 1):
        video_path = os.path.join(videos_folder, video_file)
        saved = extract_from_video(
            video_path, output_folder,
            per_video=per_video,
            skip_blur=skip_blur,
            blur_threshold=blur_threshold
        )
        total_saved += saved
        print(f"  [{i:>2}/{len(videos)}] {video_file:<40}  +{saved} frames")

    print(f"\n  Done — {total_saved} frames saved to: {output_folder}/")


# ─────────────────────────────────────────────────────────
#  Dataset summary
# ─────────────────────────────────────────────────────────
def show_summary(dataset_dir="dataset"):
    classes = ["food_stalls", "robotics", "cultural", "gaming", "crowd"]
    print(f"\n  Dataset summary  ({dataset_dir}/)")
    print("  " + "-" * 42)
    total = 0
    for cls in classes:
        folder = os.path.join(dataset_dir, cls)
        if os.path.exists(folder):
            n = len([f for f in os.listdir(folder)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            bar    = "#" * (n // 5)
            status = "OK " if n >= 80 else ("LOW" if n >= 40 else "BAD")
            print(f"  [{status}]  {cls:<15}  {n:>4} images   {bar}")
            total += n
        else:
            print(f"  [---]  {cls:<15}  folder missing")
    print("  " + "-" * 42)
    print(f"         {'TOTAL':<15}  {total:>4} images")
    needed = max(0, 400 - total)
    if needed == 0:
        print("\n  Ready to train!\n")
    else:
        print(f"\n  Need ~{needed} more images (aim for 80+ per class)\n")


# ─────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract frames from videos for CNN dataset"
    )
    parser.add_argument("input",
        help="Video file, folder of videos, or 'summary'")
    parser.add_argument("output", nargs="?", default=None,
        help="Output folder  e.g. dataset/crowd")
    parser.add_argument("--per-video", type=int, default=10,
        help="Frames to extract per video (default: 10)")
    parser.add_argument("--skip-blur", action="store_true",
        help="Skip blurry or shaky frames")
    parser.add_argument("--blur-threshold", type=float, default=100,
        help="Blur sensitivity, lower = stricter (default: 100)")
    parser.add_argument("--dataset-dir", default="dataset",
        help="Root dataset folder for summary (default: dataset)")

    args = parser.parse_args()

    # summary mode
    if args.input == "summary":
        show_summary(args.dataset_dir)
        sys.exit(0)

    if not args.output:
        print("Please also give an output folder.")
        print("Example:  python extract_frames.py videos/crowd/ dataset/crowd")
        sys.exit(1)

    print("=" * 55)
    print("  Frame Extractor")
    print("=" * 55)
    print(f"  Input       : {args.input}")
    print(f"  Output      : {args.output}")
    print(f"  Per video   : {args.per_video} frames")
    print(f"  Skip blur   : {args.skip_blur}")
    print("=" * 55)

    if os.path.isdir(args.input):
        extract_from_folder(
            args.input, args.output,
            per_video=args.per_video,
            skip_blur=args.skip_blur,
            blur_threshold=args.blur_threshold
        )
    elif os.path.isfile(args.input):
        os.makedirs(args.output, exist_ok=True)
        saved = extract_from_video(
            args.input, args.output,
            per_video=args.per_video,
            skip_blur=args.skip_blur,
            blur_threshold=args.blur_threshold
        )
        print(f"\n  Done — {saved} frames saved to: {args.output}/")
    else:
        print(f"Not found: {args.input}")
        sys.exit(1)

    show_summary(args.dataset_dir)