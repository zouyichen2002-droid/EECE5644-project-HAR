# GMMHMM_Fully_Independent.py
# (已移除 hmmlearn 和 sklearn.mixture)

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
# from sklearn.mixture import GaussianMixture # <--- 已移除
from sklearn.metrics import accuracy_score, confusion_matrix
# from hmmlearn import hmm # <--- 已移除
import warnings
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns

# 忽略警告 (包括 numpy 在计算 log(0) 时发出的 RuntimeWarning)
warnings.filterwarnings("ignore")

# --- (所有 7 个绘图函数保持不变) ---
def plot_activity_distribution(y_train, y_test, le, save_path):
    print(f"Saving plot: Activity Distribution...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    train_labels = le.inverse_transform(y_train)
    test_labels = le.inverse_transform(y_test)
    sns.countplot(y=train_labels, ax=ax1, order=le.classes_, palette="viridis")
    ax1.set_title('Training Set Activity Distribution')
    sns.countplot(y=test_labels, ax=ax2, order=le.classes_, palette="viridis")
    ax2.set_title('Test Set Activity Distribution')
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "1_activity_distribution.png"))
    plt.close(fig)

def plot_subject_distribution(subject_train, subject_test, save_path):
    print(f"Saving plot: Subject Data Distribution...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    sns.countplot(y=subject_train, ax=ax1, palette="plasma")
    ax1.set_title('Training Set (by Subject)')
    sns.countplot(y=subject_test, ax=ax2, palette="plasma")
    ax2.set_title('Test Set (by Subject)')
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "2_subject_distribution.png"))
    plt.close(fig)

def plot_pca_explained_variance(X_train, save_path, max_components=100):
    print(f"Saving plot: PCA Cumulative Explained Variance...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    pca = PCA(n_components=max_components, random_state=42)
    pca.fit(X_train_scaled)
    explained_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, max_components + 1), explained_variance_ratio, marker='.', markersize=5)
    ax.set_title('PCA Cumulative Explained Variance')
    var_at_60 = explained_variance_ratio[59] 
    ax.axvline(x=60, color='red', linestyle='--', label=f'60 Components (Explains {var_at_60*100:.2f}%)')
    ax.axhline(y=var_at_60, color='red', linestyle='--')
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "3_pca_explained_variance.png"))
    plt.close(fig)

def plot_pca_2d(X_pca, y_str, le, save_path):
    print(f"Saving plot: PCA 2D Scatter Plot...")
    df = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'Activity': y_str})
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.scatterplot(
        x='PC1', y='PC2', hue='Activity', palette='tab10', 
        data=df, ax=ax, alpha=0.6, s=20 
    )
    ax.set_title('PCA Dimensionality Reduction (PC1 vs PC2)')
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "4_pca_2d_scatter.png"))
    plt.close(fig)

def plot_start_probabilities(probs, le, save_path):
    print(f"Saving plot: HMM Start Probabilities (Pi)...")
    labels = le.classes_
    df = pd.Series(probs, index=labels)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=df.index, y=df.values, ax=ax, palette="coolwarm")
    ax.set_title('HMM Initial State Probabilities (Pi)')
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "5_hmm_start_probabilities.png"))
    plt.close(fig)

def plot_transition_matrix(transmat, le, save_path):
    print(f"Saving plot: HMM Transition Matrix (A)...")
    labels = le.classes_
    df = pd.DataFrame(transmat, index=labels, columns=labels)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        df, annot=True, fmt=".2f", cmap="viridis", ax=ax, linewidths=.5
    )
    ax.set_title('HMM State Transition Matrix (A)')
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "6_hmm_transition_matrix.png"))
    plt.close(fig)

def plot_confusion_matrix(cm_df, save_path):
    print(f"Saving plot: Prediction Confusion Matrix...")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_df, annot=True, fmt="d", cmap="Blues", ax=ax, linewidths=.5
    )
    ax.set_title('GMM-HMM Prediction Confusion Matrix')
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "7_prediction_confusion_matrix.png"))
    plt.close(fig)

# --- (数据加载和预处理函数保持不变) ---
def load_data(train_path, test_path):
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
        return X_train, y_train_str, subject_train, X_test, y_test_str, subject_test
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None, None, None, None

def preprocess(X_train, X_test, n_components_pca=60):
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

# --- (HMM 参数计算函数保持不变) ---
def calculate_startprob(y_flat, lengths, n_states):
    start_probs = np.zeros(n_states)
    start_indices = np.cumsum(lengths)[:-1] 
    start_labels = np.concatenate(([y_flat[0]], y_flat[start_indices]))
    for i in range(n_states):
        start_probs[i] = np.sum(start_labels == i)
    start_probs[start_probs == 0] = 1e-10 
    return start_probs / np.sum(start_probs)

def calculate_transmat(y_flat, lengths, n_states):
    trans_mat = np.zeros((n_states, n_states))
    current_idx = 0
    for length in lengths:
        y_seq = y_flat[current_idx : current_idx + length]
        for i in range(length - 1):
            trans_mat[y_seq[i], y_seq[i+1]] += 1
        current_idx += length
    for i in range(n_states):
        row_sum = np.sum(trans_mat[i, :])
        if row_sum > 0:
            trans_mat[i, :] /= row_sum
        else:
            trans_mat[i, :] = 1.0 / n_states
    return trans_mat

# --- <--- 新增: GMM/EM 算法的辅助函数 --->

def my_logsumexp(x, axis=None):
    """
    独立实现 log-sum-exp 技巧，用于数值稳定性。
    log(sum(exp(x))) = max(x) + log(sum(exp(x - max(x))))
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    if not np.isfinite(x_max).all():
        x_max = np.nan_to_num(x_max)
    return (x_max + np.log(np.sum(np.exp(x - x_max), axis=axis, keepdims=True))).squeeze(axis=axis)

def log_diag_gaussian_pdf(X, mean, var):
    """
    计算对角协方差高斯分布的对数概率密度。
    var 是一个 (D,) 维向量, 代表协方差矩阵的对角线。
    
    log(PDF) = -0.5 * [ D*log(2pi) + log(det(Sigma)) + (x-m)T * Sigma_inv * (x-m) ]
    对于对角矩阵:
    log(det(Sigma)) = sum(log(var))
    (x-m)T * Sigma_inv * (x-m) = sum( (x_d - m_d)^2 / var_d )
    """
    n_features = X.shape[1]
    # 为 var 添加一个小的正则项（地板值）防止除以零
    var_floored = np.maximum(var, 1e-7)
    
    log_det = np.sum(np.log(var_floored))
    diff = X - mean
    mahalanobis = np.sum((diff ** 2) / var_floored, axis=1)
    
    return -0.5 * (n_features * np.log(2 * np.pi) + log_det + mahalanobis)

# --- <--- 新增: 独立构建的 GMM (EM 算法) --->
def independent_gmm_fit(X, n_components, max_iter=100, tol=1e-4):
    """
    使用 EM 算法独立实现 GMM 拟合 (仅限 'diag' 协方差)。
    
    返回:
    - weights (K,)
    - means (K, D)
    - covars (K, D) - (对角线元素)
    """
    n_points, n_features = X.shape
    
    # --- 1. 初始化参数 ---
    # K-Means 初始化通常更好，但为了简单，我们从数据中随机选择
    indices = np.random.choice(n_points, n_components, replace=False)
    means = X[indices]
    covars = np.tile(np.var(X, axis=0), (n_components, 1)) # (K, D)
    weights = np.full(n_components, 1.0 / n_components)
    
    log_likelihood = -np.inf
    
    for i in range(max_iter):
        # --- 2. E-Step (期望步) ---
        # 计算每个点属于每个分量的对数似然
        # log_probs 形状 (N, K)
        log_probs_unweighted = np.zeros((n_points, n_components))
        for k in range(n_components):
            log_probs_unweighted[:, k] = log_diag_gaussian_pdf(X, means[k], covars[k])
            
        # 加上权重的对数
        log_probs_weighted = log_probs_unweighted + np.log(weights)
        
        # 计算新的总对数似然
        new_log_likelihood = np.sum(my_logsumexp(log_probs_weighted, axis=1))

        # 计算“责任”(responsibilities), gamma (N, K)
        # log_gamma = log_probs_weighted - log_sum_exp(log_probs_weighted, axis=1)
        log_gamma = log_probs_weighted - my_logsumexp(log_probs_weighted, axis=1)[:, np.newaxis]
        gamma = np.exp(log_gamma)
        
        # --- 3. M-Step (最大化步) ---
        # 计算每个分量的有效点数
        N_k = np.sum(gamma, axis=0) # (K,)
        
        # 更新权重
        weights = N_k / n_points
        
        # 更新均值
        means = (gamma.T @ X) / N_k[:, np.newaxis]
        
        # 更新协方差 (对角)
        diff = X[:, np.newaxis, :] - means[np.newaxis, :, :] # (N, K, D)
        covars = np.sum(gamma[..., np.newaxis] * (diff ** 2), axis=0) / N_k[:, np.newaxis]
        
        # --- 4. 检查收敛 ---
        if np.abs(new_log_likelihood - log_likelihood) < tol:
            break
        log_likelihood = new_log_likelihood
        
    return weights, means, covars

# --- <--- 新增: 独立构建的 GMM 预测器 --->
def independent_gmm_score_samples(X, weights, means, covars):
    """
    计算 GMM 的总对数似然 P(X)。
    P(X) = sum_k [ P(k) * P(X|k) ]
    log(P(X)) = logsumexp_k [ log(P(k)) + log(P(X|k)) ]
    """
    n_points, n_features = X.shape
    n_components = len(weights)
    
    log_probs_weighted = np.zeros((n_points, n_components))
    for k in range(n_components):
        log_pdf_k = log_diag_gaussian_pdf(X, means[k], covars[k])
        log_probs_weighted[:, k] = log_pdf_k + np.log(weights[k])
        
    # 计算总对数似然
    total_log_likelihood = my_logsumexp(log_probs_weighted, axis=1)
    return total_log_likelihood

# --- <--- 修改: GMM 训练函数 --->
# 现在它调用我们自己写的 'independent_gmm_fit'
def train_gmm_components(X_flat, y_flat, n_states, n_mix, cov_type):
    """
    为每个隐状态（活动）训练一个GMM。
    返回: GMM 参数 (weights, means, covars)
    """
    print("\nTraining GMM emission models (fully independent EM)...")
    
    n_features = X_flat.shape[1]
    
    # 初始化存储参数的容器
    all_weights = np.zeros((n_states, n_mix))
    all_means = np.zeros((n_states, n_mix, n_features))
    all_covars = np.zeros((n_states, n_mix, n_features)) # 仅限 'diag'
    
    if cov_type != 'diag':
        raise ValueError("Independent GMM builder only supports 'diag' covariance.")
    
    for i in range(n_states):
        print(f"  - GMM EM training for state {i} (of {n_states-1})...")
        X_state = X_flat[y_flat == i]
        
        if len(X_state) < n_mix:
            print(f"  - Warning: Not enough data for state {i}! Using fallback GMM.")
            # 备用：使用 1 个分量
            weights, means, covars = independent_gmm_fit(X_state, 1)
            all_weights[i, :1] = weights
            all_means[i, :1, :] = means
            all_covars[i, :1, :] = covars
            all_weights[i, 1:] = 0 # 其他分量权重为0
            continue
            
        # <--- 核心: 调用我们自己写的 GMM-EM 算法 --->
        weights, means, covars = independent_gmm_fit(X_state, n_mix)
        
        all_weights[i, :] = weights
        all_means[i, :, :] = means
        all_covars[i, :, :] = covars
        
    print("GMM component training complete.")
    return all_weights, all_means, all_covars

# --- <--- 修改: Viterbi 算法 --->
# 现在它接收 GMM 参数，而不是 GMM 列表
def viterbi_predict(startprob, transmat, all_weights, all_means, all_covars, X_sequence):
    """
    使用 Viterbi 算法独立实现 HMM 预测。
    """
    
    n_states = len(startprob)
    T = len(X_sequence) 
    
    log_startprob = np.log(startprob)
    log_transmat = np.log(transmat)
    
    # --- 计算发射矩阵 (B) ---
    log_emission_probs = np.zeros((T, n_states))
    for k in range(n_states):
        # <--- 核心: 调用我们自己写的 GMM 预测器 --->
        log_emission_probs[:, k] = independent_gmm_score_samples(
            X_sequence, all_weights[k], all_means[k], all_covars[k]
        )

    # --- (Viterbi 动态规划的其余部分保持不变) ---
    T1 = np.zeros((T, n_states))
    T2 = np.zeros((T, n_states), dtype=int)
    
    T1[0, :] = log_startprob + log_emission_probs[0, :]
    T2[0, :] = 0 

    for t in range(1, T):
        for k in range(n_states):
            scores = T1[t-1, :] + log_transmat[:, k]
            best_score = np.max(scores)
            best_prev_state = np.argmax(scores)
            T1[t, k] = best_score + log_emission_probs[t, k]
            T2[t, k] = best_prev_state

    best_path = np.zeros(T, dtype=int)
    best_last_state = np.argmax(T1[T-1, :])
    best_path[T-1] = best_last_state
    
    for t in range(T-2, -1, -1):
        best_path[t] = T2[t + 1, best_path[t + 1]]
        
    return best_path

# --- <--- 修改: Main 函数 --->
def main():
    # --- (配置部分保持不变) ---
    TRAIN_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/train.csv"
    TEST_CSV_PATH = "C:/Users/admin/Desktop/临时文件/ML project new/archive/test.csv"
    SAVE_DIR = "C:/Users/admin/Desktop/临时文件/ML project new/pic1_fully_independent" # 新路径
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Plots will be saved to: {SAVE_DIR}")

    PCA_COMPONENTS = 60 
    N_STATES = 6 
    N_MIX = 6    
    COV_TYPE = 'diag' 

    # 1. 加载数据
    X_train, y_train_str, subject_train, X_test, y_test_str, subject_test = load_data(
        TRAIN_CSV_PATH, TEST_CSV_PATH
    )
    if X_train is None: return

    # 2. 编码标签
    le = LabelEncoder()
    y_train_int = le.fit_transform(y_train_str)
    y_test_int = le.transform(y_test_str)
    print(f"\nActivity labels encoded (0-5). 0 = {le.inverse_transform([0])[0]}")

    # --- (绘图调用保持不变) ---
    plot_activity_distribution(y_train_int, y_test_int, le, SAVE_DIR)
    plot_subject_distribution(subject_train, subject_test, SAVE_DIR)

    # 3. 预处理 (PCA)
    X_train_pca, X_test_pca = preprocess(X_train, X_test, n_components_pca=PCA_COMPONENTS)
    
    plot_pca_explained_variance(X_train, SAVE_DIR, max_components=100)
    plot_pca_2d(X_train_pca, y_train_str, le, SAVE_DIR)

    # 4. 创建训练序列
    print("\nCreating training sequences...")
    X_train_flat, y_train_flat, lengths_train = create_sequences(
        X_train_pca, y_train_int, subject_train
    )
    
    # 5. 手动"训练"HMM (有监督学习)
    
    # (A) 初始概率 (pi)
    startprob = calculate_startprob(y_train_flat, lengths_train, N_STATES)
    plot_start_probabilities(startprob, le, SAVE_DIR)
    
    # (B) 转移矩阵 (A)
    transmat = calculate_transmat(y_train_flat, lengths_train, N_STATES)
    plot_transition_matrix(transmat, le, SAVE_DIR)
    
    # (C) <--- 修改: 训练 GMM 专家们 --->
    # 我们现在获取的是 GMM 的参数
    all_weights, all_means, all_covars = train_gmm_components(
        X_train_flat, y_train_flat, N_STATES, N_MIX, COV_TYPE
    )
    
    # 6. <--- 删除: 移除 HMM 组装步骤 --->
    print("\nModel parameters (Pi, A, GMMs) are trained and ready.")
    
    # 7. <--- 修改: 使用我们独立构建的 Viterbi 算法进行预测 --->
    print("\nCreating test sequences and predicting (fully independent)...")
    X_test_flat, y_test_flat, lengths_test = create_sequences(
        X_test_pca, y_test_int, subject_test
    )
    
    y_pred_list = []
    current_idx = 0
    
    start_time = time.time()
    for length in lengths_test:
        X_sequence = X_test_flat[current_idx : current_idx + length]
        
        # <--- 核心: 调用我们自己写的 Viterbi 函数 --->
        y_pred_seq = viterbi_predict(
            startprob, transmat, 
            all_weights, all_means, all_covars, 
            X_sequence
        )
        
        y_pred_list.append(y_pred_seq)
        current_idx += length
        
    y_pred = np.concatenate(y_pred_list)
    end_time = time.time()
    
    print(f"Prediction complete. Time taken: {end_time - start_time:.2f} seconds.")
    
    # 8. (评估部分保持不变)
    accuracy = accuracy_score(y_test_flat, y_pred)
    print("\n--- Evaluation Results ---")
    print(f"Fully Independent GMM-HMM Classifier Accuracy: {accuracy * 100:.2f}%")
    
    print("\nConfusion Matrix:")
    labels_sorted_int = np.arange(N_STATES)
    labels_sorted_str = le.inverse_transform(labels_sorted_int)
    
    cm = confusion_matrix(y_test_flat, y_pred, labels=labels_sorted_int)
    cm_df = pd.DataFrame(cm, index=labels_sorted_str, columns=labels_sorted_str)
    print(cm_df)
    print("\n(Rows: True Activity, Columns: Predicted Activity)")
    
    plot_confusion_matrix(cm_df, SAVE_DIR)
    
    print(f"\nAll {len(os.listdir(SAVE_DIR))} plots saved successfully to: {SAVE_DIR}")

if __name__ == "__main__":
    main()