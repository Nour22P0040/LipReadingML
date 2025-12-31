import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import cv2


def analyze_miracl_dataset(dataset_path):
    """Analyze the processed MIRACL dataset"""

    print("=" * 60)
    print("MIRACL-VC1 DATASET ANALYSIS")
    print("=" * 60)

    if not os.path.exists(dataset_path):
        print(f"✗ Error: Dataset path '{dataset_path}' not found!")
        print(f"\nPlease process images first using: python process_miracl_images.py")
        return None

    # Count images per label
    label_counts = {}

    for label_folder in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label_folder)

        if os.path.isdir(label_path):
            images = [f for f in os.listdir(label_path)
                      if f.endswith('.jpg') or f.endswith('.png')]
            label_counts[label_folder] = len(images)

    # Sort by label name
    label_counts = dict(sorted(label_counts.items()))

    if not label_counts:
        print("✗ No data found! Process images first.")
        print(f"\nRun: python process_miracl_images.py")
        return None

    # Calculate statistics
    total_images = sum(label_counts.values())
    avg_per_label = total_images / len(label_counts) if len(label_counts) > 0 else 0

    print(f"\n📊 Dataset Statistics:")
    print(f"   Dataset path: {dataset_path}")
    print(f"   Total labels: {len(label_counts)}")
    print(f"   Total images: {total_images}")
    print(f"   Average per label: {avg_per_label:.1f}")
    print(f"   Min per label: {min(label_counts.values())}")
    print(f"   Max per label: {max(label_counts.values())}")

    print(f"\n📝 Images per label:")
    for label, count in label_counts.items():
        bar = '█' * int(count / 10) if count >= 10 else '▌'
        percentage = (count / total_images) * 100
        print(f"   {label:20s}: {count:4d} ({percentage:5.1f}%) {bar}")

    # Check for class imbalance
    max_count = max(label_counts.values())
    min_count = min(label_counts.values())
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

    print(f"\n⚖️  Class Balance:")
    if imbalance_ratio > 3:
        print(f"   ⚠ WARNING: Significant class imbalance detected!")
        print(f"   Imbalance ratio: {imbalance_ratio:.2f}:1")
        print(f"   Most represented: {max(label_counts, key=label_counts.get)} ({max_count} images)")
        print(f"   Least represented: {min(label_counts, key=label_counts.get)} ({min_count} images)")
        print(f"\n   Recommendation: Consider data augmentation or balanced sampling")
    elif imbalance_ratio > 2:
        print(f"   ⚠ Moderate class imbalance (ratio: {imbalance_ratio:.2f}:1)")
        print(f"   May affect model performance")
    else:
        print(f"   ✓ Dataset is well balanced (ratio: {imbalance_ratio:.2f}:1)")

    # Sample image quality check
    print(f"\n🔍 Sample Image Quality Check:")
    sample_checked = 0
    for label, count in list(label_counts.items())[:3]:  # Check first 3 labels
        label_path = os.path.join(dataset_path, label)
        images = [f for f in os.listdir(label_path) if f.endswith('.jpg') or f.endswith('.png')]
        if images:
            sample_img_path = os.path.join(label_path, images[0])
            img = cv2.imread(sample_img_path)
            if img is not None:
                h, w, c = img.shape
                print(f"   {label}: {w}x{h}, {c} channels ✓")
                sample_checked += 1

    if sample_checked == 0:
        print(f"   ⚠ Could not read sample images")

    # Create visualizations
    print(f"\n📈 Creating visualizations...")

    fig = plt.figure(figsize=(16, 10))

    # 1. Bar chart
    ax1 = plt.subplot(2, 2, 1)
    colors = plt.cm.Set3(np.linspace(0, 1, len(label_counts)))
    bars = ax1.bar(range(len(label_counts)), label_counts.values(),
                   color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Label', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
    ax1.set_title('Dataset Distribution', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(label_counts)))
    ax1.set_xticklabels(label_counts.keys(), rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{int(height)}',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 2. Pie chart
    ax2 = plt.subplot(2, 2, 2)
    wedges, texts, autotexts = ax2.pie(label_counts.values(),
                                       labels=label_counts.keys(),
                                       autopct='%1.1f%%',
                                       startangle=90,
                                       colors=colors,
                                       textprops={'fontsize': 9})
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax2.set_title('Dataset Proportion', fontsize=14, fontweight='bold')

    # 3. Horizontal bar chart (sorted by count)
    ax3 = plt.subplot(2, 2, 3)
    sorted_labels = dict(sorted(label_counts.items(), key=lambda x: x[1], reverse=True))
    bars = ax3.barh(range(len(sorted_labels)), list(sorted_labels.values()),
                    color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_yticks(range(len(sorted_labels)))
    ax3.set_yticklabels(sorted_labels.keys())
    ax3.set_xlabel('Number of Images', fontsize=12, fontweight='bold')
    ax3.set_title('Labels Sorted by Count', fontsize=14, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3, linestyle='--')

    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, sorted_labels.values())):
        ax3.text(value, i, f' {value}', va='center', fontsize=9, fontweight='bold')

    # 4. Statistics table
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')

    stats_data = [
        ['Total Labels', f'{len(label_counts)}'],
        ['Total Images', f'{total_images}'],
        ['Average per Label', f'{avg_per_label:.1f}'],
        ['Min per Label', f'{min(label_counts.values())}'],
        ['Max per Label', f'{max(label_counts.values())}'],
        ['Imbalance Ratio', f'{imbalance_ratio:.2f}:1'],
        ['Most Common', f'{max(label_counts, key=label_counts.get)}'],
        ['Least Common', f'{min(label_counts, key=label_counts.get)}']
    ]

    table = ax4.table(cellText=stats_data,
                      colLabels=['Metric', 'Value'],
                      cellLoc='left',
                      loc='center',
                      colWidths=[0.6, 0.4])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header
    for i in range(2):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(stats_data) + 1):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')

    ax4.set_title('Dataset Statistics Summary', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()

    # Save plot
    os.makedirs('results', exist_ok=True)
    output_path = 'results/dataset_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Analysis plot saved to '{output_path}'")

    plt.show()

    # Display sample images
    print(f"\n🖼️  Displaying sample images from each label...")
    show_sample_images(dataset_path, label_counts)

    return label_counts


def show_sample_images(dataset_path, label_counts, samples_per_label=3):
    """Display sample images from each label"""

    num_labels = len(label_counts)
    fig, axes = plt.subplots(num_labels, samples_per_label,
                             figsize=(samples_per_label * 3, num_labels * 2))

    if num_labels == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle('Sample Images from Each Label', fontsize=16, fontweight='bold')

    for i, (label, count) in enumerate(label_counts.items()):
        label_path = os.path.join(dataset_path, label)
        images = [f for f in os.listdir(label_path)
                  if f.endswith('.jpg') or f.endswith('.png')]

        for j in range(samples_per_label):
            ax = axes[i, j] if num_labels > 1 else axes[j]

            if j < len(images):
                img_path = os.path.join(label_path, images[j])
                img = cv2.imread(img_path)
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax.imshow(img_rgb)
                    ax.set_title(f'{label}\n({j + 1}/{count})', fontsize=9)
                else:
                    ax.text(0.5, 0.5, 'Error\nLoading',
                            ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, 'No Image',
                        ha='center', va='center', transform=ax.transAxes)

            ax.axis('off')

    plt.tight_layout()

    # Save
    sample_output = 'results/sample_images.png'
    plt.savefig(sample_output, dpi=200, bbox_inches='tight')
    print(f"✓ Sample images saved to '{sample_output}'")

    plt.show()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MIRACL-VC1 DATASET ANALYZER")
    print("=" * 60)

    print("\nWhich dataset do you want to analyze?")
    print("1. Words dataset (dataset/processed_words)")
    print("2. Phrases dataset (dataset/processed_phrases)")
    print("3. Custom path")

    choice = input("\nEnter choice (1-3): ").strip()

    if choice == '1':
        dataset_path = "dataset/processed_words"
    elif choice == '2':
        dataset_path = "dataset/processed_phrases"
    elif choice == '3':
        dataset_path = input("Enter dataset path: ").strip()
    else:
        print("Invalid choice! Using default: dataset/processed_words")
        dataset_path = "dataset/processed_words"

    # Run analysis
    label_counts = analyze_miracl_dataset(dataset_path)

    if label_counts:
        print("\n" + "=" * 60)
        print("✅ ANALYSIS COMPLETE!")
        print("=" * 60)
        print(f"\nResults saved in 'results/' folder:")
        print(f"  - dataset_analysis.png")
        print(f"  - sample_images.png")
        print(f"\nNext step: Run training")
        print(f"  python train_model.py")
    else:
        print("\n❌ Analysis failed. Please check error messages above.")