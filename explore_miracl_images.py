import os
import cv2
from pathlib import Path
from collections import Counter


def explore_miracl_images(dataset_path):
    """
    Explore the MIRACL-VC1 image dataset structure
    """
    print("=" * 60)
    print("EXPLORING MIRACL-VC1 IMAGE DATASET")
    print("=" * 60)

    # Check if path exists
    if not os.path.exists(dataset_path):
        print(f"Error: Path {dataset_path} does not exist!")
        print("Please update the dataset_path variable")
        return []

    # Get all files and folders
    print(f"\nDataset location: {dataset_path}")
    print("\nFolder structure (first 3 levels):")

    for root, dirs, files in os.walk(dataset_path):
        level = root.replace(dataset_path, '').count(os.sep)

        if level > 2:  # Limit depth
            continue

        indent = '  ' * level
        print(f'{indent}{os.path.basename(root)}/')

        # Show first 5 files per folder
        subindent = '  ' * (level + 1)
        for i, file in enumerate(files[:5]):
            print(f'{subindent}{file}')
        if len(files) > 5:
            print(f'{subindent}... and {len(files) - 5} more files')

    # Count image files by extension
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
    image_files = []
    extension_counts = Counter()

    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                full_path = os.path.join(root, file)
                image_files.append(full_path)
                extension_counts[ext] += 1

    print(f"\n📊 Image Statistics:")
    print(f"   Total image files: {len(image_files)}")
    print(f"   File types:")
    for ext, count in extension_counts.most_common():
        print(f"     {ext}: {count}")

    # Analyze folder structure
    print(f"\n📁 Folder Analysis:")
    folders = set()
    for img_path in image_files:
        folder = os.path.dirname(img_path)
        folders.add(folder)

    print(f"   Total folders with images: {len(folders)}")

    # Sample paths
    print(f"\n🔍 Sample file paths:")
    for i, img_path in enumerate(image_files[:5]):
        rel_path = os.path.relpath(img_path, dataset_path)
        print(f"   {i + 1}. {rel_path}")

    # Try reading a sample image
    if image_files:
        sample_image_path = image_files[0]
        print(f"\n📷 Testing sample image:")
        print(f"   Path: {os.path.relpath(sample_image_path, dataset_path)}")

        img = cv2.imread(sample_image_path)
        if img is not None:
            height, width, channels = img.shape
            print(f"   ✓ Image readable!")
            print(f"   - Resolution: {width}x{height}")
            print(f"   - Channels: {channels}")

            cv2.imshow("Sample Image - Press any key to close", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("   ✗ Could not read image")

    # Analyze filename patterns
    print(f"\n🏷️  Filename Patterns:")
    filename_parts = []

    for img_path in image_files[:100]:
        filename = os.path.basename(img_path)
        filename_no_ext = os.path.splitext(filename)[0]

        if '_' in filename_no_ext:
            parts = filename_no_ext.split('_')
            filename_parts.append(len(parts))

    if filename_parts:
        part_counts = Counter(filename_parts)
        print("   Most common filename structure:")
        for num_parts, count in part_counts.most_common(3):
            print(f"     {num_parts} parts (e.g., part1_part2_...): {count} files")

    return image_files


if __name__ == "__main__":
    print("\nEnter the path to your MIRACL images:")
    print("Example: dataset/miracl_original")

    dataset_path = input("Path: ").strip()

    if not dataset_path:
        dataset_path = "dataset/miracl_original"

    image_files = explore_miracl_images(dataset_path)

    print("\n" + "=" * 60)
    print("EXPLORATION COMPLETE")
    print("=" * 60)

    if image_files:
        print("\n✅ Images found successfully!")
        print("\nNext steps:")
        print("1. Run: python process_miracl_images.py")
        print("2. Follow the prompts to process your images")
    else:
        print("\n⚠ No images found!")
        print("Please check the dataset path and try again.")
