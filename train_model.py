import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time

warnings.filterwarnings('ignore')


class LipReadingModel:
    def __init__(self, dataset_path="dataset/processed_words"):
        self.dataset_path = dataset_path
        self.models = {}
        self.results = {}
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.pca = None
        self.images = None
        self.labels = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_dataset(self):
        """Load images and labels from dataset folder"""
        print("\n" + "=" * 60)
        print("LOADING DATASET")
        print("=" * 60)

        images, labels = [], []

        if not os.path.exists(self.dataset_path):
            print(f"✗ Dataset path '{self.dataset_path}' not found!")
            print("Please run: python process_miracl_images.py first")
            return None, None

        word_folders = [f for f in os.listdir(self.dataset_path)
                        if os.path.isdir(os.path.join(self.dataset_path, f))]

        if not word_folders:
            print(f"✗ No label folders found in '{self.dataset_path}'")
            return None, None

        print(f"\nFound {len(word_folders)} label categories: {word_folders}")

        total_images = 0
        for word in word_folders:
            word_path = os.path.join(self.dataset_path, word)
            image_files = [f for f in os.listdir(word_path)
                           if f.endswith('.jpg') or f.endswith('.png')]

            print(f"  {word:20s}: {len(image_files):4d} images", end='')

            for img_file in image_files:
                img_path = os.path.join(word_path, img_file)
                img = cv2.imread(img_path)
                if img is not None:
                    images.append(img)
                    labels.append(word)
                    total_images += 1
            print(" ✓")

        print(f"\n✅ Total images loaded: {total_images}")

        if total_images == 0:
            print("✗ No images loaded!")
            return None, None

        self.images = np.array(images)
        self.labels = np.array(labels)
        return self.images, self.labels

    @staticmethod
    def extract_features(images):
        """Extract features from images"""
        print("\n" + "=" * 60)
        print("EXTRACTING FEATURES")
        print("=" * 60)

        features = []

        for i, img in enumerate(images):
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(images)} images...")

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (32, 32))
            flat = resized.flatten()

            mean_val = np.mean(gray)
            std_val = np.std(gray)
            min_val = np.min(gray)
            max_val = np.max(gray)

            hist = cv2.calcHist([gray], [0], None, [8], [0, 256]).flatten()
            hist = hist / hist.sum()

            feature_vector = np.concatenate([flat, [mean_val, std_val, min_val, max_val], hist])
            features.append(feature_vector)

        features = np.array(features)
        print(f"\n✅ Feature extraction complete! Feature shape: {features.shape}")
        return features

    def apply_pca(self, X_train, X_test, n_components=100):
        """Apply PCA for dimensionality reduction"""
        print("\n" + "=" * 60)
        print("FEATURE SELECTION (PCA)")
        print("=" * 60)

        # Ensure n_components does not exceed min(n_samples, n_features)
        max_components = min(n_components, X_train.shape[0], X_train.shape[1])
        if max_components < n_components:
            print(f"⚠ n_components reduced to {max_components} due to dataset size.")

        self.pca = PCA(n_components=max_components, random_state=42)
        X_train_pca = self.pca.fit_transform(X_train)
        X_test_pca = self.pca.transform(X_test)

        explained_var = np.sum(self.pca.explained_variance_ratio_)
        print(f"\n✅ PCA applied! Explained variance: {explained_var:.2%}")
        return X_train_pca, X_test_pca

    def prepare_data(self, use_pca=True):
        """Prepare data for training"""
        print("\n" + "=" * 60)
        print("PREPARING DATA")
        print("=" * 60)

        images, labels = self.load_dataset()
        if images is None or labels is None:
            return None

        X = self.extract_features(images)
        y = self.label_encoder.fit_transform(labels)

        print("\n📋 Class mapping:")
        for i, label in enumerate(self.label_encoder.classes_):
            count = np.sum(y == i)
            print(f"   {i}: {label:20s} ({count} samples)")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"\n⚖️  Scaling features...")
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        if use_pca:
            X_train, X_test = self.apply_pca(X_train, X_test, n_components=100)

        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test
        print("\n✅ Data preparation complete!")
        return X_train, X_test, y_train, y_test

    def train_all_models(self):
        """Train multiple classifiers and store results"""
        print("\n" + "=" * 60)
        print("TRAINING MODELS")
        print("=" * 60)

        self.models = {
            'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            'SVM': SVC(kernel='rbf', random_state=42, probability=True),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42),
            'XGBoost': XGBClassifier(n_estimators=100, max_depth=6, random_state=42,
                                     use_label_encoder=False, eval_metric='mlogloss', n_jobs=-1)
        }

        for name, model in self.models.items():
            print(f"\n{'=' * 60}\nTraining: {name}\n{'=' * 60}")
            start_time = time.time()
            model.fit(self.X_train, self.y_train)
            training_time = time.time() - start_time

            y_pred_test = model.predict(self.X_test)
            train_accuracy = accuracy_score(self.y_train, model.predict(self.X_train))
            test_accuracy = accuracy_score(self.y_test, y_pred_test)
            precision, recall, f1, _ = precision_recall_fscore_support(
                self.y_test, y_pred_test, average='weighted', zero_division=0
            )

            self.results[name] = {
                'model': model,
                'train_accuracy': train_accuracy,
                'test_accuracy': test_accuracy,
                'predictions': y_pred_test,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'training_time': training_time
            }

            print(f"\n📊 Results: Train Acc={train_accuracy:.2%}, Test Acc={test_accuracy:.2%}, "
                  f"Precision={precision:.2%}, Recall={recall:.2%}, F1={f1:.2%}, Time={training_time:.2f}s")
            if train_accuracy - test_accuracy > 0.1:
                print("⚠ Possible overfitting detected!")

        return self.results

    def evaluate_models(self):
        """Detailed evaluation with confusion matrices"""
        print("\n" + "=" * 60)
        print("DETAILED EVALUATION")
        print("=" * 60)

        os.makedirs('results', exist_ok=True)

        for name, result in self.results.items():
            y_pred = result['predictions']
            print(f"\n{name}\n{'=' * 60}")
            print("\n📋 Classification Report:")
            print(classification_report(self.y_test, y_pred, target_names=self.label_encoder.classes_, zero_division=0))

            cm = confusion_matrix(self.y_test, y_pred)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=self.label_encoder.classes_,
                        yticklabels=self.label_encoder.classes_,
                        cbar_kws={'label': 'Count'})
            plt.title(f'Confusion Matrix - {name}', fontsize=14, fontweight='bold')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            filename = f'results/confusion_matrix_{name.replace(" ", "_")}.png'
            plt.savefig(filename, dpi=300)
            plt.show()  # <-- show plot interactively
            plt.close()
            print(f"✓ Confusion matrix saved: {filename}")

    def plot_comparison(self):
        """Comparison plots for all models with percentages"""
        print("\n" + "=" * 60)
        print("COMPARISON PLOTS")
        print("=" * 60)

        model_names = list(self.results.keys())
        train_acc = [self.results[m]['train_accuracy'] for m in model_names]
        test_acc = [self.results[m]['test_accuracy'] for m in model_names]
        precisions = [self.results[m]['precision'] for m in model_names]
        recalls = [self.results[m]['recall'] for m in model_names]
        f1_scores = [self.results[m]['f1_score'] for m in model_names]

        fig, axs = plt.subplots(2, 2, figsize=(16, 12))

        x = np.arange(len(model_names))
        width = 0.35

        # Train/Test accuracy bars
        axs[0, 0].bar(x - width/2, train_acc, width, label='Train')
        axs[0, 0].bar(x + width/2, test_acc, width, label='Test')
        axs[0, 0].set_xticks(x)
        axs[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axs[0, 0].set_title("Train vs Test Accuracy")
        axs[0, 0].legend()
        axs[0, 0].grid(axis='y', alpha=0.3)
        for i in range(len(x)):
            axs[0, 0].text(i - width/2, train_acc[i] + 0.01, f"{train_acc[i]:.1%}", ha='center')
            axs[0, 0].text(i + width/2, test_acc[i] + 0.01, f"{test_acc[i]:.1%}", ha='center')

        # Precision, Recall, F1 bars
        axs[0, 1].bar(x - width, precisions, width, label='Precision')
        axs[0, 1].bar(x, recalls, width, label='Recall')
        axs[0, 1].bar(x + width, f1_scores, width, label='F1')
        axs[0, 1].set_xticks(x)
        axs[0, 1].set_xticklabels(model_names, rotation=45, ha='right')
        axs[0, 1].set_title("Precision, Recall, F1")
        axs[0, 1].legend()
        axs[0, 1].grid(axis='y', alpha=0.3)
        for i in range(len(x)):
            axs[0, 1].text(i - width, precisions[i] + 0.01, f"{precisions[i]:.1%}", ha='center')
            axs[0, 1].text(i, recalls[i] + 0.01, f"{recalls[i]:.1%}", ha='center')
            axs[0, 1].text(i + width, f1_scores[i] + 0.01, f"{f1_scores[i]:.1%}", ha='center')

        plt.tight_layout()
        plt.savefig('results/model_comparison.png', dpi=300)
        plt.show()  # <-- show plot interactively
        plt.close()
        print("✓ Model comparison plot saved: results/model_comparison.png")


if __name__ == "__main__":
    model = LipReadingModel(dataset_path="dataset/processed_words")
    model.prepare_data(use_pca=True)
    model.train_all_models()
    model.evaluate_models()
    model.plot_comparison()
