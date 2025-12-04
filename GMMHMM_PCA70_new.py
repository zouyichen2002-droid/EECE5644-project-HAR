# GMMHMM1.py (已修改 PCA=70, 路径=pic6)

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score, confusion_matrix
from hmmlearn import hmm
import warnings
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Ignore convergence warnings from GMM and HMM
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- New Plotting Functions (Unchanged) ---

def plot_activity_distribution(y_train, y_test, le, save_path):
    """Plots the activity distribution for train and test sets"""
    print(f"Saving plot: Activity Distribution...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    # Convert back to string labels for readability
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

def plot_pca_explained_variance(X_train, save_path, max_components=100, pca_highlight=60):
    """Plots the PCA cumulative explained variance curve"""
    print(f"Saving plot: PCA Cumulative Explained Variance...")
    # Perform scaling and PCA fit independently within the plotting function to keep the main flow clean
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
    
    # Mark the position of the requested components
    if pca_highlight <= max_components and pca_highlight > 0:
        var_at_highlight = explained_variance_ratio[pca_highlight - 1] # index is components - 1
        ax.axvline(x=pca_highlight, color='red', linestyle='--', 
                   label=f'{pca_highlight} Components (Explains {var_at_highlight*100:.2f}%)')
        ax.axhline(y=var_at_highlight, color='red', linestyle='--')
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
        s=20 # reduce point size
    )
    ax.set_title('PCA Dimensionality Reduction (PC1 vs PC2)')
    ax.legend(loc='best', markerscale=2)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "4_pca_2d_scatter.png"))
    plt.close(fig)

def plot_start_probabilities(probs, le, save_path):
    """Plots the initial state probabilities (Pi)"""
    print(f"Saving plot: HMM Start Probabilities (Pi)...")
    labels = le.classes_
    df = pd.Series(probs, index=labels)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=df.index, y=df.values, ax=ax, palette="coolwarm")
    ax.set_title('HMM Initial State Probabilities (Pi)')
    ax.set_xlabel('Activity (State)')
    ax.set_ylabel('Probability')
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "5_hmm_start_probabilities.png"))
    plt.close(fig)

def plot_transition_matrix(transmat, le, save_path):
    """Plots a heatmap of the HMM state transition matrix (A)"""
    print(f"Saving plot: HMM Transition Matrix (A)...")
    labels = le.classes_
    df = pd.DataFrame(transmat, index=labels, columns=labels)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        df, 
        annot=True, 
        fmt=".2f", 
        cmap="viridis", 
        ax=ax,
        linewidths=.5
    )
    ax.set_title('HMM State Transition Matrix (A)')
    ax.set_xlabel('To State')
    ax.set_ylabel('From State')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "6_hmm_transition_matrix.png"))
    plt.close(fig)

def plot_confusion_matrix(cm_df, save_path):
    """Plots a heatmap of the final prediction confusion matrix"""
    print(f"Saving plot: Prediction Confusion Matrix...")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_df, 
        annot=True, 
        fmt="d",  # integer format
        cmap="Blues", 
        ax=ax,
        linewidths=.5
    )
    ax.set_title('GMM-HMM Prediction Confusion Matrix')
    ax.set_xlabel('Predicted Activity')
    ax.set_ylabel('True Activity')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "7_prediction_confusion_matrix.png"))
    plt.close(fig)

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


# --- Original Code Functions (Unmodified) ---

def load_data(train_path, test_path):
    """
    Loads training and test data from CSV files.
    This time, we keep the 'subject' column as it is crucial for building sequences.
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
    """
    Standardizes the data and applies PCA for dimensionality reduction.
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

def create_sequences(X, y, subjects):
    """
    Groups flat data by 'subject' and converts it into the sequence format required by HMM.
    Returns:
    - X_flat: Features of all sequences concatenated.
    - y_flat: Labels of all sequences concatenated.
    - lengths: A list containing the length of each sequence (per subject).
    """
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
    """
    Calculates the initial probabilities (pi): P(State_1)
    This is the probability that a subject's first window is a given activity.
    """
    start_probs = np.zeros(n_states)
    start_indices = np.cumsum(lengths)[:-1] # Start index of each sequence
    start_labels = np.concatenate(([y_flat[0]], y_flat[start_indices]))
    
    for i in range(n_states):
        start_probs[i] = np.sum(start_labels == i)
        
    start_probs[start_probs == 0] = 1e-10 # avoid log(0)
    return start_probs / np.sum(start_probs)

def calculate_transmat(y_flat, lengths, n_states):
    """
    Calculates the transition matrix (A): P(State_t | State_t-1)
    """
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
            # If a state never transitions out, give it a uniform distribution (or self-loop)
            trans_mat[i, :] = 1.0 / n_states
            
    return trans_mat

def train_gmm_components(X_flat, y_flat, n_states, n_mix, cov_type):
    """
    Trains a GMM for each hidden state (activity) to serve as its emission probability.
    This is very similar to the GMM classifier from our previous script.
    """
    print("\nTraining GMM emission models for the 6 HMM states (activities)...")
    
    # Find the feature dimensionality
    n_features = X_flat.shape[1]
    
    # Initialize HMM GMM parameters
    # `hmmlearn` requires a specific format
    all_means = np.zeros((n_states, n_mix, n_features))
    # 'diag' covariance shape is (n_states, n_mix, n_features)
    if cov_type == 'diag':
        all_covars = np.zeros((n_states, n_mix, n_features))
    elif cov_type == 'full':
        all_covars = np.zeros((n_states, n_mix, n_features, n_features))
    else:
        raise ValueError(f"Unsupported covariance type: {cov_type}")
        
    all_weights = np.zeros((n_states, n_mix))
    
    for i in range(n_states):
        print(f"  - GMM training for state {i} (of {n_states-1})...")
        X_state = X_flat[y_flat == i]
        
        if len(X_state) == 0:
            print(f"  - Warning: No training data for state {i}!")
            # Use a very broad GMM as a fallback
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
        all_weights[i, :] = gmm.weights_
        
    print("GMM component training complete.")
    return all_means, all_covars, all_weights


def main():
    # --- User Configuration ---
    TRAIN_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/train.csv"
    TEST_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/test.csv"
    
    # --- *** MODIFICATION: Updated Image/Data save path *** ---
    SAVE_DIR = "C:/Users/admin/Desktop/临时文件/ML project new/pic final/pic6"
    
    # Ensure the save directory exists
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Plots and results will be saved to: {SAVE_DIR}")

    # --- HMM Hyperparameters ---
    # --- *** MODIFICATION: Updated PCA Components *** ---
    PCA_COMPONENTS = 70 # <-- Changed from 50 to 70
    
    N_STATES = 6 # Number of hidden states (6 activities)
    N_MIX = 6    # Number of GMM components per state
    COV_TYPE = 'diag' # 'diag' is fastest and most stable

    # 1. Load data (including subject this time)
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
    print(f"\nActivity labels encoded (0-5). 0 = {le.inverse_transform([0])[0]}")

    # --- New plot calls (after data loading) ---
    plot_activity_distribution(y_train_int, y_test_int, le, SAVE_DIR)
    plot_subject_distribution(subject_train, subject_test, SAVE_DIR)

    # 3. Preprocessing (Standardization + PCA)
    X_train_pca, X_test_pca = preprocess(X_train, X_test, n_components_pca=PCA_COMPONENTS)
    
    # --- New plot calls (after preprocessing) ---
    # Pass original X_train for PCA variance analysis
    # --- *** MODIFICATION: Highlight 70 components in plot *** ---
    plot_pca_explained_variance(X_train, SAVE_DIR, max_components=100, pca_highlight=PCA_COMPONENTS)
    # Pass reduced X_train_pca and y_train_str for 2D scatter plot
    plot_pca_2d(X_train_pca, y_train_str, le, SAVE_DIR)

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
    # --- New plot call ---
    plot_start_probabilities(startprob, le, SAVE_DIR)
    
    # (B) Transition matrix (A)
    transmat = calculate_transmat(y_train_flat, lengths_train, N_STATES)
    # --- New plot call ---
    plot_transition_matrix(transmat, le, SAVE_DIR)
    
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
    
    # The `hmmlearn` library uses .covars_ instead of .covariances_
    model.covars_ = covars 
    
    model.weights_ = weights
    
    print("Model assembly complete.")
    
    # 7. Prepare test sequences and predict
    print("\nCreating test sequences and predicting...")
    X_test_flat, y_test_flat, lengths_test = create_sequences(
        X_test_pca, y_test_int, subject_test
    )
    
    start_time = time.time()
    # model.predict() uses the Viterbi algorithm to find the most likely sequence of hidden states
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
    labels_sorted_int = np.arange(N_STATES)
    labels_sorted_str = le.inverse_transform(labels_sorted_int)
    
    cm = confusion_matrix(y_test_flat, y_pred, labels=labels_sorted_int)
    cm_df = pd.DataFrame(cm, index=labels_sorted_str, columns=labels_sorted_str)
    print(cm_df)
    print("\n(Rows: True Activity, Columns: Predicted Activity)")
    
    # --- New plot call (after evaluation) ---
    plot_confusion_matrix(cm_df, SAVE_DIR)
    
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
    
    print(f"\nAll plots and results summary completed and saved to: {SAVE_DIR}")

if __name__ == "__main__":
    main()