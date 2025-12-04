# Named: RandomForest_with_plots.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier # <--- Import Random Forest
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Ignore warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- (Plotting functions adapted from the previous scripts) ---

def plot_activity_distribution(y_train, y_test, le, save_path):
    """Plots the activity distribution for train and test sets"""
    print(f"Saving plot: Activity Distribution...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    train_labels = le.inverse_transform(y_train)
    test_labels = le.inverse_transform(y_test)
    
    sns.countplot(y=train_labels, ax=ax1, order=le.classes_, palette="viridis")
    ax1.set_title('Training Set Activity Distribution')
    ax1.set_xlabel('Count')
    
    sns.countplot(y=test_labels, ax=ax2, order=le.classes_, palette="viridis")
    ax2.set_title('Test Set Activity Distribution')
    ax2.set_xlabel('Count')
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "1_activity_distribution.png"))
    plt.close(fig)

def plot_subject_distribution(subject_train, subject_test, save_path):
    """Plots the data point distribution for each subject"""
    print(f"Saving plot: Subject Data Distribution...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    sns.countplot(y=subject_train, ax=ax1, palette="plasma")
    ax1.set_title('Training Set (by Subject)')
    ax1.set_xlabel('Data Point Count')
    ax1.set_ylabel('Subject ID')
    
    sns.countplot(y=subject_test, ax=ax2, palette="plasma")
    ax2.set_title('Test Set (by Subject)')
    ax2.set_xlabel('Data Point Count')
    ax2.set_ylabel('Subject ID')
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "2_subject_distribution.png"))
    plt.close(fig)

def plot_pca_explained_variance(X_train, save_path, max_components=100):
    """Plots the PCA cumulative explained variance curve"""
    print(f"Saving plot: PCA Cumulative Explained Variance...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    pca = PCA(n_components=max_components, random_state=42)
    pca.fit(X_train_scaled)
    
    explained_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, max_components + 1), explained_variance_ratio, marker='.', markersize=5)
    ax.set_title('PCA Cumulative Explained Variance')
    ax.set_xlabel('Number of Principal Components')
    ax.set_ylabel('Cumulative Explained Variance Ratio')
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    var_at_60 = explained_variance_ratio[59] 
    ax.axvline(x=60, color='red', linestyle='--', label=f'60 Components (Explains {var_at_60*100:.2f}%)')
    ax.axhline(y=var_at_60, color='red', linestyle='--')
    ax.legend()
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "3_pca_explained_variance.png"))
    plt.close(fig)

def plot_pca_2d(X_pca, y_str, le, save_path):
    """Plots the first two principal components (PC1 vs PC2) after PCA"""
    print(f"Saving plot: PCA 2D Scatter Plot...")
    df = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'Activity': y_str})
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.scatterplot(
        x='PC1', 
        y='PC2', 
        hue='Activity', 
        palette='tab10', 
        data=df, 
        ax=ax,
        alpha=0.6,
        s=20 
    )
    ax.set_title('PCA Dimensionality Reduction (PC1 vs PC2)')
    ax.legend(loc='best', markerscale=2)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "4_pca_2d_scatter.png"))
    plt.close(fig)

# --- (NEW Plotting function for Random Forest) ---

def plot_feature_importance(model, n_features, save_path, top_n=20):
    """Plots the top N most important features from the Random Forest model."""
    print(f"Saving plot: Feature Importance (Top {top_n})...")
    importances = model.feature_importances_
    feature_names = [f'PC{i+1}' for i in range(n_features)]
    
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).head(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=df, palette='rocket', ax=ax)
    ax.set_title(f'Top {top_n} Feature Importances (from PCA Components)')
    ax.set_xlabel('Importance Score')
    ax.set_ylabel('Feature (Principal Component)')
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "5_feature_importance.png"))
    plt.close(fig)
    
# --- (Copied from previous scripts) ---

def plot_confusion_matrix(cm_df, save_path):
    """Plots a heatmap of the final prediction confusion matrix"""
    print(f"Saving plot: Prediction Confusion Matrix...")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_df, 
        annot=True, 
        fmt="d",  
        cmap="Blues", 
        ax=ax,
        linewidths=.5
    )
    # *** Updated Title for Random Forest ***
    ax.set_title('Random Forest Prediction Confusion Matrix') 
    ax.set_xlabel('Predicted Activity')
    ax.set_ylabel('True Activity')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    # *** Updated file number to 6 ***
    fig.savefig(os.path.join(save_path, "6_prediction_confusion_matrix.png"))
    plt.close(fig)

# --- (Core functions from randomforest1.py, translated and MODIFIED) ---

def load_data(train_path, test_path):
    """
    Loads training and test data from CSV files.
    We load 'subject' for data analysis plots, even if RF doesn't use it.
    """
    print(f"Loading data from:\n- {train_path}\n- {test_path}")
    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        print("Data loaded successfully.")

        # Assume 'Activity' and 'subject' columns exist
        feature_cols = [col for col in train_df.columns if col not in ['Activity', 'subject']]
        
        X_train = train_df[feature_cols].values
        y_train_str = train_df['Activity'].values
        subject_train = train_df['subject'].values # Load for plotting
        
        X_test = test_df[feature_cols].values
        y_test_str = test_df['Activity'].values
        subject_test = test_df['subject'].values # Load for plotting

        print(f"Train set size (X, y, subjects): {X_train.shape}, {y_train_str.shape}, {subject_train.shape}")
        print(f"Test set size (X, y, subjects): {X_test.shape}, {y_test_str.shape}, {subject_test.shape}")
        
        return X_train, y_train_str, subject_train, X_test, y_test_str, subject_test

    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None, None, None, None

def preprocess(X_train, X_test, n_components_pca=60):
    """
    Standardizes the data and applies PCA for dimensionality reduction. (Same as original)
    """
    print(f"\nStarting preprocessing... PCA reduction to {n_components_pca} features.")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    pca = PCA(n_components=n_components_pca, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    explained_variance = np.sum(pca.explained_variance_ratio_)
    print(f"PCA complete. {n_components_pca} components explain {explained_variance * 100:.2f}% of the variance.")
    
    return X_train_pca, X_test_pca

def main():
    # --- User Configuration ---
    TRAIN_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/train.csv"
    TEST_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/test.csv"
    
    # --- NEW: Plot Save Path ---
    SAVE_DIR = "C:/Users/admin/Desktop/临时文件/ML project new/pic5"
    
    # Ensure the save directory exists
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Plots will be saved to: {SAVE_DIR}")
    
    # --- RF Hyperparameters ---
    PCA_COMPONENTS = 60 # Keep consistent with GMM-HMM
    N_ESTIMATORS = 200  # Number of trees in the forest, 100-200 is a good start
    
    # 1. Load data (Now including subjects for plotting)
    X_train, y_train_str, subject_train, X_test, y_test_str, subject_test = load_data(
        TRAIN_CSV_PATH, TEST_CSV_PATH
    )
    if X_train is None:
        print("Data loading failed, terminating program.")
        return

    # 2. Encode labels (Activity string -> 0-5 integer)
    le = LabelEncoder()
    y_train_int = le.fit_transform(y_train_str)
    y_test_int = le.transform(y_test_str)
    N_CLASSES = len(le.classes_)
    print(f"\nActivity labels encoded (0-{N_CLASSES-1}). 0 = {le.inverse_transform([0])[0]}")

    # --- NEW: Plot calls (after data loading) ---
    plot_activity_distribution(y_train_int, y_test_int, le, SAVE_DIR)
    plot_subject_distribution(subject_train, subject_test, SAVE_DIR)

    # 3. Preprocessing (Standardization + PCA)
    X_train_pca, X_test_pca = preprocess(X_train, X_test, n_components_pca=PCA_COMPONENTS)
    
    # --- NEW: Plot calls (after preprocessing) ---
    plot_pca_explained_variance(X_train, SAVE_DIR, max_components=100)
    plot_pca_2d(X_train_pca, y_train_str, le, SAVE_DIR)
    
    # 4. Train Random Forest Classifier
    print(f"\nTraining Random Forest Classifier (N_Estimators={N_ESTIMATORS})...")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=42,
        n_jobs=-1  # Use all available CPU cores
    )
    
    start_time = time.time()
    model.fit(X_train_pca, y_train_int)
    end_time = time.time()
    print(f"Training complete. Time taken: {end_time - start_time:.2f} seconds.")
    
    # --- NEW: Plot call (after training) ---
    plot_feature_importance(model, PCA_COMPONENTS, SAVE_DIR, top_n=20)

    # 5. Make predictions
    print("\nMaking predictions with Random Forest...")
    start_time = time.time()
    # RF predicts directly, no sequence lengths needed
    y_pred = model.predict(X_test_pca)
    end_time = time.time()
    print(f"Prediction complete. Time taken: {end_time - start_time:.2f} seconds.")
    
    # 6. Evaluation
    # RF's y_test_int and y_pred are both flat, compare directly
    accuracy = accuracy_score(y_test_int, y_pred)
    print("\n--- Evaluation Results ---")
    print(f"Random Forest (PCA={PCA_COMPONENTS}) Accuracy: {accuracy * 100:.2f}%")
    
    print("\nConfusion Matrix:")
    labels_sorted_int = np.arange(N_CLASSES)
    labels_sorted_str = le.inverse_transform(labels_sorted_int)
    
    cm = confusion_matrix(y_test_int, y_pred, labels=labels_sorted_int)
    cm_df = pd.DataFrame(cm, index=labels_sorted_str, columns=labels_sorted_str)
    print(cm_df)
    print("\n(Rows: True Activity, Columns: Predicted Activity)")
    
    # --- NEW: Plot call (after evaluation) ---
    plot_confusion_matrix(cm_df, SAVE_DIR)
    
    print(f"\nAll {len(os.listdir(SAVE_DIR))} plots saved successfully to: {SAVE_DIR}")

if __name__ == "__main__":
    main()