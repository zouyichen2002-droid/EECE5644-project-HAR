# Named: LSTM3_CNN-LSTM_with_plots.py (已修改)

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Import TensorFlow and Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.layers import Conv1D, MaxPooling1D # <--- New imports
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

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

def plot_pca_explained_variance(X_train, save_path, max_components=100, pca_highlight=60):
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
    
    if pca_highlight <= max_components and pca_highlight > 0:
        var_at_highlight = explained_variance_ratio[pca_highlight - 1] 
        ax.axvline(x=pca_highlight, color='red', linestyle='--', label=f'{pca_highlight} Components (Explains {var_at_highlight*100:.2f}%)')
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
        s=20 
    )
    ax.set_title('PCA Dimensionality Reduction (PC1 vs PC2)')
    ax.legend(loc='best', markerscale=2)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "4_pca_2d_scatter.png"))
    plt.close(fig)

def plot_training_history(history, save_path):
    """Plots the model's training and validation accuracy/loss over epochs."""
    print(f"Saving plot: Model Training History...")
    history_df = pd.DataFrame(history.history)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # Plot Accuracy
    ax1.plot(history_df['accuracy'], label='Train Accuracy', color='blue')
    ax1.plot(history_df['val_accuracy'], label='Validation Accuracy', color='orange')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Plot Loss
    ax2.plot(history_df['loss'], label='Train Loss', color='blue')
    ax2.plot(history_df['val_loss'], label='Validation Loss', color='orange')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "5_training_history.png"))
    plt.close(fig)
    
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
    # *** Updated Title for CNN-LSTM ***
    ax.set_title('CNN-LSTM Prediction Confusion Matrix') 
    ax.set_xlabel('Predicted Activity')
    ax.set_ylabel('True Activity')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "6_prediction_confusion_matrix.png"))
    plt.close(fig)

# --- *** NEW FUNCTION: Save results to TXT file *** ---

def save_results_to_txt(save_dir, pca_components, time_steps, batch_size, epochs, cnn_filters, cnn_kernel_size, lstm_units, training_time, prediction_time, accuracy, cm_df, history, model_type="CNN-LSTM"):
    """
    Saves the key hyperparameters, runtimes, and results to a text file.
    """
    print(f"\nSaving results summary to {save_dir}...")
    txt_path = os.path.join(save_dir, "results_summary.txt")
    
    # Find actual epochs run (in case of EarlyStopping)
    actual_epochs = len(history.history['loss'])
    
    try:
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"--- {model_type} Model Results Summary ---\n")
            f.write("="*40 + "\n\n")
            
            f.write("=== Hyperparameters ===\n")
            f.write(f"Model Type: {model_type}\n")
            f.write(f"PCA Components: {pca_components}\n")
            f.write(f"Time Steps: {time_steps}\n")
            f.write(f"CNN Filters: {cnn_filters}\n")
            f.write(f"CNN Kernel Size: {cnn_kernel_size}\n")
            f.write(f"LSTM Units: {lstm_units}\n")
            f.write(f"Batch Size: {batch_size}\n")
            f.write(f"Epochs (Configured): {epochs}\n")
            f.write(f"Epochs (Actual Run): {actual_epochs}\n")
            f.write("\n")
            
            f.write("=== Performance ===\n")
            f.write(f"Training Time: {training_time:.2f} seconds\n")
            f.write(f"Prediction Time (model.predict): {prediction_time:.2f} seconds\n")
            f.write("\n")
            
            f.write("=== Evaluation Results ===\n")
            f.write(f"Final Accuracy (from best epoch): {accuracy * 100:.2f}%\n")
            f.write("\n")
            
            f.write("=== Confusion Matrix ===\n")
            f.write(cm_df.to_string())
            f.write("\n\n(Rows: True Activity, Columns: Predicted Activity)\n")
            
        print(f"  - Saved: {txt_path}")
    except Exception as e:
        print(f"  - Failed to save results summary: {e}")

# --- End new function ---


# --- (Core functions from LSTM3.py, translated) ---

def load_data(train_path, test_path):
    """
    Loads training and test data from CSV files.
    Keeps the 'subject' column, which is crucial for building sequences.
    """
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

def create_lstm_sequences(X, y, subjects, time_steps=40):
    """
    Creates sliding window sequences for the LSTM. (Same as LSTM1.py)
    """
    print(f"Creating sequences with time_steps = {time_steps}...")
    X_seq, y_seq = [], []
    
    for subject_id in np.unique(subjects):
        mask = (subjects == subject_id)
        X_subject = X[mask]
        y_subject = y[mask]
        
        for i in range(len(X_subject) - time_steps):
            window = X_subject[i:(i + time_steps)]
            label = y_subject[i + time_steps] 
            X_seq.append(window)
            y_seq.append(label)
            
    print(f"Sequence creation complete. Total sequences: {len(X_seq)}")
    return np.array(X_seq), np.array(y_seq)
    
# --- (This is the modified core from LSTM3.py, translated) ---
# --- *** MODIFICATION: Added variables for hyperparameters *** ---
def build_cnn_lstm_model(input_shape, n_classes, cnn_filters=64, cnn_kernel_size=5, lstm_units=128):
    """
    Builds a hybrid CNN-LSTM model
    """
    model = Sequential()
    
    model.add(Input(shape=input_shape))
    
    # 1. Convolutional Layer (Feature Extractor)
    model.add(Conv1D(filters=cnn_filters, kernel_size=cnn_kernel_size, activation='relu'))
    
    # 2. Pooling Layer (Downsampling)
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.3))

    # 3. LSTM Layer (Sequence Processor)
    model.add(LSTM(units=lstm_units, return_sequences=False)) 
    model.add(Dropout(0.5)) 
    
    # 4. Fully Connected Layers (Classifier)
    model.add(Dense(units=64, activation='relu'))
    model.add(Dense(units=n_classes, activation='softmax'))
    
    return model

def main():
    # --- User Configuration ---
    TRAIN_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/train.csv"
    TEST_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/test.csv"
    
    # --- *** MODIFICATION: Updated Image/Data save path *** ---
    SAVE_DIR = "C:/Users/admin/Desktop/临时文件/ML project new/pic final/pic9"
    
    # Ensure the save directory exists
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Plots and results will be saved to: {SAVE_DIR}")
    
    # --- Model Hyperparameters ---
    PCA_COMPONENTS = 60 
    N_CLASSES = 6       
    
    # LSTM Hyperparameters
    TIME_STEPS = 40     
    BATCH_SIZE = 64     
    EPOCHS = 30         # Kept at 30
    
    # --- *** NEW: Define CNN/LSTM HParams explicitly *** ---
    CNN_FILTERS = 64
    CNN_KERNEL_SIZE = 5
    LSTM_UNITS = 128
    
    # 1. Load data
    X_train, y_train_str, subject_train, X_test, y_test_str, subject_test = load_data(
        TRAIN_CSV_PATH, TEST_CSV_PATH
    )
    if X_train is None: return

    # 2. Encode labels
    le = LabelEncoder()
    y_train_int = le.fit_transform(y_train_str)
    y_test_int = le.transform(y_test_str)
    print(f"\nActivity labels encoded (0-5). 0 = {le.inverse_transform([0])[0]}")
    
    # --- NEW: Plot calls (after data loading) ---
    plot_activity_distribution(y_train_int, y_test_int, le, SAVE_DIR)
    plot_subject_distribution(subject_train, subject_test, SAVE_DIR)

    # 3. Preprocessing (PCA)
    X_train_pca, X_test_pca = preprocess(X_train, X_test, n_components_pca=PCA_COMPONENTS)
    
    # --- NEW: Plot calls (after preprocessing) ---
    # --- *** MODIFICATION: Highlight correct PCA components *** ---
    plot_pca_explained_variance(X_train, SAVE_DIR, max_components=100, pca_highlight=PCA_COMPONENTS)
    plot_pca_2d(X_train_pca, y_train_str, le, SAVE_DIR)
    
    # 4. Create LSTM sequences
    X_train_seq, y_train_seq = create_lstm_sequences(
        X_train_pca, y_train_int, subject_train, TIME_STEPS
    )
    X_test_seq, y_test_seq = create_lstm_sequences(
        X_test_pca, y_test_int, subject_test, TIME_STEPS
    )

    # 5. One-hot encode labels
    y_train_hot = to_categorical(y_train_seq, num_classes=N_CLASSES)
    y_test_hot = to_categorical(y_test_seq, num_classes=N_CLASSES)
    
    # 6. Build the model
    input_shape = (TIME_STEPS, PCA_COMPONENTS)
    # *** Use the new CNN-LSTM model builder function ***
    model = build_cnn_lstm_model(
        input_shape, 
        N_CLASSES,
        cnn_filters=CNN_FILTERS,
        cnn_kernel_size=CNN_KERNEL_SIZE,
        lstm_units=LSTM_UNITS
    ) 
    
    model.compile(
        loss='categorical_crossentropy', 
        optimizer='adam',                
        metrics=['accuracy']
    )
    
    model.summary() # Print the new model structure
    
    # 7. Train the model
    print("\n--- Starting Hybrid (CNN-LSTM) Model Training ---")
    
    # (Patience kept at 7)
    early_stop = EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True)

    start_time = time.time()
    history = model.fit(
        X_train_seq, 
        y_train_hot,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test_seq, y_test_hot),
        callbacks=[early_stop],
        verbose=1 
    )
    end_time = time.time()
    # --- *** MODIFICATION: Capture training time *** ---
    training_time = end_time - start_time
    print(f"Training complete. Time taken: {training_time:.2f} seconds.")
    
    # --- NEW: Plot call (after training) ---
    plot_training_history(history, SAVE_DIR)

    # 8. Evaluation
    print("\n--- Evaluation Results ---")
    loss, accuracy = model.evaluate(X_test_seq, y_test_hot, verbose=0)
    print(f"Hybrid (CNN-LSTM) Sequential Classifier Accuracy: {accuracy * 100:.2f}%")
    
    # 9. Generate Confusion Matrix
    # --- *** MODIFICATION: Capture prediction time *** ---
    predict_start_time = time.time()
    y_pred_probs = model.predict(X_test_seq)
    predict_end_time = time.time()
    prediction_time = predict_end_time - predict_start_time
    print(f"Prediction (model.predict) complete. Time taken: {prediction_time:.2f} seconds.")

    y_pred = np.argmax(y_pred_probs, axis=1)
    
    print("\nConfusion Matrix:")
    labels_sorted_int = np.arange(N_CLASSES)
    labels_sorted_str = le.inverse_transform(labels_sorted_int)
    
    cm = confusion_matrix(y_test_seq, y_pred, labels=labels_sorted_int)
    cm_df = pd.DataFrame(cm, index=labels_sorted_str, columns=labels_sorted_str)
    print(cm_df)
    print("\n(Rows: True Activity, Columns: Predicted Activity)")
    
    # --- NEW: Plot call (after evaluation) ---
    plot_confusion_matrix(cm_df, SAVE_DIR)
    
    # --- *** MODIFICATION: Save results to TXT file *** ---
    save_results_to_txt(
        SAVE_DIR,
        PCA_COMPONENTS,
        TIME_STEPS,
        BATCH_SIZE,
        EPOCHS,
        CNN_FILTERS,
        CNN_KERNEL_SIZE,
        LSTM_UNITS,
        training_time,
        prediction_time,
        accuracy, 
        cm_df,
        history,
        model_type="Hybrid CNN-LSTM" # Specify model type
    )
    
    print(f"\nAll plots and results summary saved successfully to: {SAVE_DIR}")

if __name__ == "__main__":
    main()