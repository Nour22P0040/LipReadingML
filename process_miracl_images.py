import os
import cv2
import numpy as np
from pathlib import Path

class MIRACLImageProcessorCV:
    def __init__(self, use_words=True):
        """
        use_words: True for words (10 classes), False for phrases (10 classes)
        """
        self.use_words = use_words

        # OpenCV face detector
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # Labels
        self.word_labels = {
            '01': 'begin', '02': 'choose', '03': 'connection', '04': 'navigation', '05': 'next',
            '06': 'previous', '07': 'start', '08': 'stop', '09': 'hello', '10': 'well'
        }
        self.phrase_labels = {
            '01': 'stop_navigation', '02': 'excuse_me', '03': 'i_am_sorry', '04': 'thank_you',
            '05': 'good_bye', '06': 'i_love_this_game', '07': 'nice_to_meet_you', '08': 'you_are_welcome',
            '09': 'how_are_you', '10': 'have_a_good_time'
        }

    def extract_lip_region(self, image):
        """Detect face and crop approximate lip region using OpenCV"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            return None

        # Take the first detected face
        x, y, w, h = faces[0]

        # Approximate lip region: lower-middle part of the face
        lip_y_min = y + int(h * 0.55)
        lip_y_max = y + int(h * 0.85)
        lip_x_min = x + int(w * 0.15)
        lip_x_max = x + int(w * 0.85)

        lip_region = image[lip_y_min:lip_y_max, lip_x_min:lip_x_max]

        if lip_region.size == 0:
            return None

        lip_region = cv2.resize(lip_region, (128, 128))
        return lip_region

    def get_label_from_path(self, file_path):
        """Extract label from MIRACL file path or filename"""
        path_parts = Path(file_path).parts
        filename = os.path.basename(file_path)
        filename_no_ext = os.path.splitext(filename)[0]

        word_id = None

        # Method 1: parent folder name
        if len(path_parts) >= 2:
            parent_folder = path_parts[-2]
            if parent_folder.isdigit():
                word_id = parent_folder.zfill(2)
            elif '_' in parent_folder:
                parts = parent_folder.split('_')
                if parts[-1].isdigit():
                    word_id = parts[-1].zfill(2)

        # Method 2: filename
        if not word_id:
            parts = filename_no_ext.split('_')
            for part in parts:
                if part.isdigit() and len(part) <= 2:
                    word_id = part.zfill(2)
                    if word_id in (self.word_labels if self.use_words else self.phrase_labels):
                        break

        if word_id:
            if self.use_words and word_id in self.word_labels:
                return self.word_labels[word_id]
            elif not self.use_words and word_id in self.phrase_labels:
                return self.phrase_labels[word_id]

        return 'unknown'

    def process_image(self, image_path, output_folder):
        """Process a single image and extract lip region"""
        label = self.get_label_from_path(image_path)
        if label == 'unknown':
            return 0, label

        label_folder = os.path.join(output_folder, label)
        os.makedirs(label_folder, exist_ok=True)

        image = cv2.imread(image_path)
        if image is None:
            return 0, label

        lip_region = self.extract_lip_region(image)
        if lip_region is None:
            return 0, label

        image_name = Path(image_path).stem
        output_path = os.path.join(label_folder, f"{image_name}_lip.jpg")
        cv2.imwrite(output_path, lip_region)

        return 1, label

    def process_all_images(self, input_folder, output_folder, limit=None):
        """Process all images in the dataset"""
        print("=" * 60)
        print("PROCESSING MIRACL-VC1 IMAGE DATASET (OpenCV ONLY)")
        print(f"Mode: {'WORDS' if self.use_words else 'PHRASES'}")
        print("=" * 60)

        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        image_files = []

        print(f"\nSearching for images in: {input_folder}")
        for root, dirs, files in os.walk(input_folder):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    image_files.append(os.path.join(root, file))

        print(f"Found {len(image_files)} image files")

        if len(image_files) == 0:
            print("\n✗ No images found!")
            return {}

        if limit:
            image_files = image_files[:limit]
            print(f"Processing first {limit} images (for testing)")

        # Sample paths
        print("\nSample file paths:")
        for i, img in enumerate(image_files[:3]):
            print(f"  {i + 1}. {img}")

        total_saved = 0
        label_counts = {}
        failed_images = []
        unknown_images = []

        print("\nProcessing images...")
        print("-" * 60)

        for i, image_path in enumerate(image_files):
            if (i + 1) % 50 == 0:
                print(f"[{i + 1}/{len(image_files)}] Processed {total_saved} lips so far...")

            saved, label = self.process_image(image_path, output_folder)

            if label == 'unknown':
                unknown_images.append(os.path.basename(image_path))
                continue

            if saved > 0:
                total_saved += saved
                label_counts[label] = label_counts.get(label, 0) + saved
            else:
                failed_images.append(os.path.basename(image_path))

        # Summary
        print("\n" + "=" * 60)
        print("PROCESSING COMPLETE")
        print("=" * 60)
        print(f"\nTotal lip regions extracted: {total_saved}")
        print(f"Successful images: {total_saved}/{len(image_files)}")
        print(f"Failed to detect face: {len(failed_images)}")
        print(f"Unknown label: {len(unknown_images)}")

        if unknown_images and len(unknown_images) <= 10:
            print(f"\n⚠ Unknown label images:")
            for img in unknown_images[:10]:
                print(f"  - {img}")

        if failed_images and len(failed_images) <= 10:
            print(f"\n⚠ Failed images (no face detected):")
            for img in failed_images[:10]:
                print(f"  - {img}")

        if label_counts:
            print("\n📊 Lip regions per label:")
            for label, count in sorted(label_counts.items()):
                bar = '█' * (count // 10)
                print(f"  {label:20s}: {count:4d} {bar}")
        else:
            print("\n✗ No lip regions extracted!")

        return label_counts


# ----------------- Main Execution -----------------
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MIRACL-VC1 IMAGE DATASET PROCESSOR (OpenCV)")
    print("=" * 60)

    # Mode
    print("\nWhat do you want to recognize?")
    print("1. Words (Begin, Choose, Connection, etc.)")
    print("2. Phrases (Stop navigation, Excuse me, etc.)")
    mode_choice = input("\nEnter choice (1 or 2): ")
    use_words = (mode_choice == '1')

    processor = MIRACLImageProcessorCV(use_words=use_words)

    # Paths
    print("\nEnter the path to your MIRACL images folder:")
    input_folder = input("Path: ").strip() or "dataset/miracl_original"
    output_folder = "dataset/processed_words" if use_words else "dataset/processed_phrases"

    if not os.path.exists(input_folder):
        print(f"\n✗ Input folder '{input_folder}' not found!")
        exit(1)

    # How many images to process
    print("\nHow many images do you want to process?")
    print("1. Test run (100 images)")
    print("2. Small dataset (500 images)")
    print("3. Medium dataset (1500 images)")
    print("4. All images")
    choice = input("\nEnter choice (1-4): ")
    limits = {'1': 100, '2': 500, '3': 1500, '4': None}
    limit = limits.get(choice, 100)

    # Process
    label_counts = processor.process_all_images(input_folder, output_folder, limit=limit)

    if label_counts:
        print(f"\n✅ Success! Check '{output_folder}/' folder")
    else:
        print("\n⚠ No data processed.")
