# GMM1_optimized.py (已修复)

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from hmmlearn import hmm
import warnings
import time

# --- NEW: Plotting and OS libraries ---
import os
import matplotlib.pyplot as plt
import seaborn as sns
# --- FIX: Added missing imports ---
from sklearn.metrics import accuracy_score, confusion_matrix
# --- End fix ---

# Ignore GMM and HMM convergence warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning) 

# --- NEW: Plotting Functions (Unchanged) ---

def plot_activity_distribution(y_train_str, y_test_str, save_dir):
    '''Plots activity distribution'''
    print(f"\nPlotting activity distribution and saving to {save_dir}...")
    try:
        plt.figure(figsize=(14, 6))

        # Training Set
        plt.subplot(1, 2, 1)
        pd.Series(y_train_str).value_counts().sort_index().plot(kind='bar')
        plt.title("Training Set Activity Distribution")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha='right')

        # Test Set
        plt.subplot(1, 2, 2)
        pd.Series(y_test_str).value_counts().sort_index().plot(kind='bar')
        plt.title("Test Set Activity Distribution")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha='right')

        plt.tight_layout()
        save_path = os.path.join(save_dir, "activity_distribution.png")
        plt.savefig(save_path)
        plt.close()
        print(f"  - Saved: {save_path}")
    except Exception as e:
        print(f"  - Failed to plot activity distribution: {e}")

def plot_pca_explained_variance(pca, save_dir):
    '''Plots PCA explained variance'''
    print(f"\nPlotting PCA explained variance and saving to {save_dir}...")
    try:
        plt.figure(figsize=(10, 6))
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o')
        plt.xlabel("Number of Components")
        plt.ylabel("Cumulative Explained Variance")
        plt.title("PCA Explained Variance")
        plt.grid(True)

        # Mark total variance
        total_variance = np.sum(pca.explained_variance_ratio_)
        plt.axhline(y=total_variance, color='r', linestyle='--', 
                    label=f'Total Variance ({pca.n_components_} components) = {total_variance*100:.2f}%')
        plt.legend()

        save_path = os.path.join(save_dir, "pca_explained_variance.png")
        plt.savefig(save_path)
        plt.close()
        print(f"  - Saved: {save_path}")
    except Exception as e:
        print(f"  - Failed to plot PCA chart: {e}")

def plot_pca_scatter(X_pca_2d, y_int, labels_str, save_dir, title):
    '''Plots PCA scatter'''
    if X_pca_2d.shape[1] < 2:
        print("  - Fewer than 2 PCA components, skipping PCA scatter plot.")
        return

    print(f"\nPlotting PCA scatter plot ({title})...")
    try:
        plt.figure(figsize=(12, 8))
        # X_pca_2d[:, 0] is PC1, X_pca_2d[:, 1] is PC2
        scatter = plt.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=y_int, cmap='viridis', alpha=0.5, s=10)
        plt.title(title)
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")

        # Create legend
        handles, _ = scatter.legend_elements()
        plt.legend(handles, labels_str, title="Activities")

        save_path = os.path.join(save_dir, f"{title.lower().replace(' ', '_')}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"  - Saved: {save_path}")
    except Exception as e:
        print(f"  - Failed to plot PCA scatter: {e}")

def plot_heatmap(matrix, labels, title, save_dir, fmt='d', ylabel="From / True", xlabel="To / Predicted"):
    '''Plots heatmap'''
    print(f"\nPlotting heatmap ({title})...")
    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(matrix, annot=True, fmt=fmt, cmap='viridis',
                    xticklabels=labels, yticklabels=labels)
        plt.title(title)
        plt.ylabel(ylabel)
        plt.xlabel(xlabel)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        save_path = os.path.join(save_dir, f"{title.lower().replace(' ', '_')}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"  - Saved: {save_path}")
    except Exception as e:
        print(f"  - Failed to plot heatmap: {e}")

# --- *** NEW FUNCTION: Save results to TXT file *** ---

def save_results_to_txt(save_dir, pca_components, n_mix, cov_type, training_time, prediction_time, accuracy, cm_df):
    """
    Saves the key hyperparameters, runtimes, and results to a text file.
    """
    print(f"\nSaving results summary to {save_dir}...")
    txt_path = os.path.join(save_dir, "results_summary.txt")
    
    try:
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("--- GMM-HMM Model Results Summary ---\n")
            f.write("="*40 + "\n\n")
            
            f.write("=== Hyperparameters ===\n")
            f.write(f"PCA Components: {pca_components}\n")
            f.write(f"GMM Components (N_MIX): {n_mix}\n")
            f.write(f"Covariance Type: {cov_type}\n")
            f.write("\n")
            
            f.write("=== Performance ===\n")
            f.write(f"Training Time (HMM param calculation): {training_time:.2f} seconds\n")
            f.write(f"Prediction Time (Viterbi algorithm): {prediction_time:.2f} seconds\n")
            f.write("\n")
            
            f.write("=== Evaluation Results ===\n")
            f.write(f"Final Accuracy: {accuracy * 100:.2f}%\n")
            f.write("\n")
            
            f.write("=== Confusion Matrix ===\n")
            f.write(cm_df.to_string())
            f.write("\n\n(Rows: True Activity, Columns: Predicted Activity)\n")
            
        print(f"  - Saved: {txt_path}")
    except Exception as e:
        print(f"  - Failed to save results summary: {e}")

# --- End new function ---


def load_data(train_path, test_path):
    # Docstring removed to fix IndentationError
    print(f"Loading data from:\n- {train_path}\n- {test_path}")
    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        print("Data loaded successfully.")

        feature_cols = [col for col in train_df.columns if col not in ['Activity', 'subject']]

        X_train = train_df[feature_cols].values
        y_train_str = train_df['Activity'].values
        subject_train = train_df['subject'].values

        X_test = test_df[feature_cols].values
        y_test_str = test_df['Activity'].values
        subject_test = test_df['subject'].values

        print(f"Train set size (X, y, subjects): {X_train.shape}, {y_train_str.shape}, {subject_train.shape}")
        print(f"Test set size (X, y, subjects): {X_test.shape}, {y_test_str.shape}, {subject_test.shape}")

        return X_train, y_train_str, subject_train, X_test, y_test_str, subject_test

    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None, None, None, None

def preprocess(X_train, X_test, n_components_pca=60):
    # Docstring removed to fix IndentationError
    print(f"\nStarting preprocessing... PCA reduction to {n_components_pca} features.")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=n_components_pca, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    explained_variance = np.sum(pca.explained_variance_ratio_)
    print(f"PCA complete. {n_components_pca} components explain {explained_variance * 100:.2f}% of the variance.")

    return X_train_pca, X_test_pca, pca

def create_sequences(X, y, subjects):
    # Docstring removed to fix IndentationError
    X_sequences = []
    y_sequences = []
    lengths = []

    for subject_id in np.unique(subjects):
        mask = (subjects == subject_id)
        X_subject = X[mask]
        y_subject = y[mask]

        X_sequences.append(X_subject)
        y_sequences.append(y_subject)
        lengths.append(len(X_subject))

    X_flat = np.vstack(X_sequences)
    y_flat = np.concatenate(y_sequences)

    return X_flat, y_flat, lengths

def calculate_startprob(y_flat, lengths, n_states):
    # Docstring removed to fix IndentationError
    start_probs = np.zeros(n_states)
    start_indices = np.cumsum(lengths)[:-1] # Start index of each sequence
    start_labels = np.concatenate(([y_flat[0]], y_flat[start_indices]))

    for i in range(n_states):
        start_probs[i] = np.sum(start_labels == i)

    start_probs[start_probs == 0] = 1e-10 # Avoid log(0)
    return start_probs / np.sum(start_probs)

def calculate_transmat(y_flat, lengths, n_states):
    # Docstring removed to fix IndentationError
    trans_mat = np.zeros((n_states, n_states))

    current_idx = 0
    for length in lengths:
        y_seq = y_flat[current_idx : current_idx + length]
        for i in range(length - 1):
            trans_mat[y_seq[i], y_seq[i+1]] += 1
        current_idx += length

    # Normalize each row
    for i in range(n_states):
        row_sum = np.sum(trans_mat[i, :])
        if row_sum > 0:
            trans_mat[i, :] /= row_sum
        else:
            trans_mat[i, :] = 1.0 / n_states

    return trans_mat

def train_gmm_components(X_flat, y_flat, n_states, n_mix, cov_type):
    # Docstring removed to fix IndentationError
    print(f"\nTraining GMM emission models for the {n_states} HMM states (activities)...")

    n_features = X_flat.shape[1]

    all_means = np.zeros((n_states, n_mix, n_features))

    if cov_type == 'diag':
        all_covars = np.zeros((n_states, n_mix, n_features))
    elif cov_type == 'full':
        all_covars = np.zeros((n_states, n_mix, n_features, n_features))
    else:
        raise ValueError(f"Unsupported covariance type: {cov_type}")

    all_weights = np.zeros((n_states, n_mix))

    for i in range(n_states):
        print(f"  - Training GMM for state {i}...")
        X_state = X_flat[y_flat == i]

        if len(X_state) == 0:
            print(f"  - Warning: No training data for state {i}!")
            all_means[i, :, :] = np.mean(X_flat, axis=0)
            if cov_type == 'diag':
                all_covars[i, :, :] = np.var(X_flat, axis=0)
            elif cov_type == 'full':
                all_covars[i, :, :, :] = np.diag(np.var(X_flat, axis=0))
            all_weights[i, :] = 1.0 / n_mix
            continue

        gmm = GaussianMixture(
            n_components=n_mix,
            covariance_type=cov_type,
            random_state=42,
            n_init=3
        )
        gmm.fit(X_state)

        all_means[i, :, :] = gmm.means_
        all_covars[i, :, :] = gmm.covariances_
        
        # --- *** BUG FIX HERE *** ---
        # Was: all_weights[i, :, :] = gmm.weights_ (Incorrect 3D indexing)
        # Is:  all_weights[i, :] = gmm.weights_ (Correct 2D indexing)
        all_weights[i, :] = gmm.weights_
        # --- *** END BUG FIX *** ---

    print("GMM component training complete.")
    return all_means, all_covars, all_weights


def main():
    # --- User Configuration ---
    TRAIN_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/train.csv"
    TEST_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/test.csv"

    # --- *** MODIFICATION: Updated Image/Data save path *** ---
    SAVE_DIR = "C:/Users/admin/Desktop/临时文件/ML project new/pic final/pic1"
    
    # --- HMM Hyperparameters ---
    # **********************************
    # *** MODIFICATION REQUESTED (from original file) ***
    PCA_COMPONENTS = 60 # <-- Kept at 60
    # **********************************
    
    N_MIX = 8    
    COV_TYPE = 'diag' 

    # --- KEY FIX: Define N_STATES (was missing in original code) ---
    N_STATES = 6 # Corresponds to 6 activities (Walking, Walking_Up, etc.)

    # --- NEW: Create save directory ---
    try:
        os.makedirs(SAVE_DIR, exist_ok=True)
        print(f"Images and results will be saved to: {SAVE_DIR}")
    except Exception as e:
        print(f"Failed to create directory {SAVE_DIR}: {e}")
        print("Will attempt to save images in the current directory.")
        SAVE_DIR = "." # Fallback to current directory

    # 1. Load data (including subject this time)
    X_train, y_train_str, subject_train, X_test, y_test_str, subject_test = load_data(
        TRAIN_CSV_PATH, TEST_CSV_PATH
    )
    if X_train is None:
        print("Data loading failed, terminating program.")
        return

    # --- NEW PLOT (1): Activity Distribution ---
    plot_activity_distribution(y_train_str, y_test_str, SAVE_DIR)

    # 2. Encode labels (Activity string -> 0-5 integer)
    le = LabelEncoder()
    y_train_int = le.fit_transform(y_train_str)
    y_test_int = le.transform(y_test_str)
    print(f"\nActivity labels encoded (0-5). 0 = {le.inverse_transform([0])[0]}")

    # Get sorted label names for all plots
    labels_sorted_int = np.arange(N_STATES)
    labels_sorted_str = le.inverse_transform(labels_sorted_int)

    # 3. Preprocessing (Standardization + PCA)
    # --- Optimization: receive pca object ---
    X_train_pca, X_test_pca, pca = preprocess(X_train, X_test, n_components_pca=PCA_COMPONENTS)

    # --- NEW PLOT (2): PCA Explained Variance ---
    plot_pca_explained_variance(pca, SAVE_DIR)

    # --- NEW PLOT (3): PCA Scatter Plot ---
    # We will only plot the PCA scatter for the training set
    plot_pca_scatter(X_train_pca, y_train_int, labels_sorted_str, SAVE_DIR, "PCA of Training Data (PC1 vs PC2)")

    # 4. Create training sequences
    print("\nCreating training sequences...")
    X_train_flat, y_train_flat, lengths_train = create_sequences(
        X_train_pca, y_train_int, subject_train
    )

    # 5. Manually "train" HMM (Supervised Learning)
    # --- *** MODIFICATION: Start training timer *** ---
    train_start_time = time.time()
    
    # (A) Initial probabilities (pi)
    startprob = calculate_startprob(y_train_flat, lengths_train, N_STATES)

    # (B) Transition matrix (A)
    transmat = calculate_transmat(y_train_flat, lengths_train, N_STATES)

    # --- NEW PLOT (4): Transition Matrix Heatmap ---
    plot_heatmap(transmat, labels_sorted_str, "HMM Transition Matrix", SAVE_DIR, 
                 fmt=".2f", ylabel="From State", xlabel="To State")

    # (C) Emission probabilities (B) - GMM parameters
    means, covars, weights = train_gmm_components(
        X_train_flat, y_train_flat, N_STATES, N_MIX, COV_TYPE
    )
    
    # --- *** MODIFICATION: Stop training timer *** ---
    train_end_time = time.time()
    training_time = train_end_time - train_start_time
    print(f"HMM parameter calculation (training) complete. Time taken: {training_time:.2f} seconds.")


    # 6. Assemble GMM-HMM model
    print("\nAssembling GMM-HMM model...")
    model = hmm.GMMHMM(
        n_components=N_STATES, 
        n_mix=N_MIX,
        covariance_type=COV_TYPE,
        random_state=42,
        init_params="" # Important: We do not let it auto-initialize
    )

    # Manually set all parameters
    model.startprob_ = startprob
    model.transmat_ = transmat
    model.means_ = means
    model.covars_ = covars 
    model.weights_ = weights

    print("Model assembly complete.")

    # 7. Prepare test sequences and predict
    print("\nCreating test sequences and predicting...")
    X_test_flat, y_test_flat, lengths_test = create_sequences(
        X_test_pca, y_test_int, subject_test
    )

    start_time = time.time()
    # model.predict() uses the Viterbi algorithm to find the most likely hidden state sequence
    y_pred = model.predict(X_test_flat, lengths=lengths_test)
    end_time = time.time()
    
    # --- *** MODIFICATION: Capture prediction time *** ---
    prediction_time = end_time - start_time
    print(f"Prediction complete. Time taken: {prediction_time:.2f} seconds.")

    # 8. Evaluation
    # y_test_flat and y_pred are both flattened sequences and can be compared directly
    accuracy = accuracy_score(y_test_flat, y_pred)
    print("\n--- Evaluation Results ---")
    print(f"GMM-HMM Sequential Classifier Accuracy: {accuracy * 100:.2f}%")

    print("\nConfusion Matrix:")

    cm = confusion_matrix(y_test_flat, y_pred, labels=labels_sorted_int)
    cm_df = pd.DataFrame(cm, index=labels_sorted_str, columns=labels_sorted_str)
    print(cm_df)
    print("\n(Rows: True Activity, Columns: Predicted Activity)")

    # --- NEW PLOT (5): Confusion Matrix Heatmap ---
    plot_heatmap(cm, labels_sorted_str, "Confusion Matrix", SAVE_DIR, 
                 fmt="d", ylabel="True Activity", xlabel="Predicted Activity")

    # --- *** MODIFICATION: Save results to TXT file *** ---
    save_results_to_txt(
        SAVE_DIR, 
        PCA_COMPONENTS, 
        N_MIX, 
        COV_TYPE, 
        training_time, 
        prediction_time, 
        accuracy, 
        cm_df
    )

    print(f"\n--- All plots and results summary completed and saved to: {SAVE_DIR} ---")

if __name__ == "__main__":
    main()