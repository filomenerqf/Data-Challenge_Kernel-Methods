"""
Kernel Methods Data Challenge - start.py
"""

import numpy as np
import pandas as pd
from scipy.linalg import solve


def load_data(xtr_path="Xtr.csv", xte_path="Xte.csv", ytr_path="Ytr.csv"):
    print("Loading data...")
    Xtr = np.array(pd.read_csv(xtr_path, header=None, sep=",", usecols=range(3072)))
    Xte = np.array(pd.read_csv(xte_path, header=None, sep=",", usecols=range(3072)))
    Ytr = np.array(pd.read_csv(ytr_path, sep=",", usecols=[1])).squeeze()
    return Xtr, Xte, Ytr


def augment_data_flip(X, Y):
    """Augment data by flipping images horizontally."""
    X_flipped = []
    for row in X:
        R = row[:1024].reshape(32, 32)
        G = row[1024:2048].reshape(32, 32)
        B = row[2048:].reshape(32, 32)

        R_f = np.fliplr(R).ravel()
        G_f = np.fliplr(G).ravel()
        B_f = np.fliplr(B).ravel()

        X_flipped.append(np.concatenate([R_f, G_f, B_f]))

    X_aug = np.vstack([X, np.array(X_flipped)])
    Y_aug = np.concatenate([Y, Y])
    return X_aug, Y_aug


def extract_hog(img_flat, pixels_per_cell=4, cells_per_block=2, n_bins=9):
    """HOG features for a single 32×32 RGB image."""
    H, W = 32, 32
    R = img_flat[:1024].reshape(H, W)
    G = img_flat[1024:2048].reshape(H, W)
    B = img_flat[2048:].reshape(H, W)
    gray = 0.2989 * R + 0.5870 * G + 0.1140 * B

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = (np.arctan2(gy, gx) * 180 / np.pi) % 180

    bin_width = 180 / n_bins
    n_cells_x = W // pixels_per_cell
    n_cells_y = H // pixels_per_cell

    cell_hists = np.zeros((n_cells_y, n_cells_x, n_bins))
    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            pm = magnitude[
                cy * pixels_per_cell : (cy + 1) * pixels_per_cell,
                cx * pixels_per_cell : (cx + 1) * pixels_per_cell,
            ]
            po = orientation[
                cy * pixels_per_cell : (cy + 1) * pixels_per_cell,
                cx * pixels_per_cell : (cx + 1) * pixels_per_cell,
            ]
            for b in range(n_bins):
                mask = (po >= b * bin_width) & (po < (b + 1) * bin_width)
                cell_hists[cy, cx, b] = pm[mask].sum()

    blocks = []
    for by in range(n_cells_y - cells_per_block + 1):
        for bx in range(n_cells_x - cells_per_block + 1):
            block = cell_hists[by : by + cells_per_block, bx : bx + cells_per_block].ravel()
            norm = np.linalg.norm(block) + 1e-6
            block = np.clip(block / norm, 0, 0.2)
            block = block / (np.linalg.norm(block) + 1e-6)
            blocks.append(block)
    return np.concatenate(blocks)


def extract_colour_moments(img_flat):
    """Mean, std, skewness per channel."""
    moments = []
    for ch in [img_flat[:1024], img_flat[1024:2048], img_flat[2048:]]:
        mu = ch.mean()
        sigma = ch.std() + 1e-8
        skew = np.mean(((ch - mu) / sigma) ** 3)
        moments.extend([mu, sigma, skew])
    return np.array(moments)


def extract_features_separated(X):
    """
    Extracts HOG, colour histograms, and colour moments separately.
    Returns three independently L2-normalised feature matrices.
    """
    hogs, hists, moments = [], [], []
    for i, row in enumerate(X):
        hogs.append(extract_hog(row))
        hists.append(extract_spatial_histograms(row))
        moments.append(extract_colour_moments(row))

    F_hog = np.array(hogs)
    F_hist = np.array(hists)
    F_mom = np.array(moments)

    # Independant L2-normalization
    F_hog = F_hog / (np.linalg.norm(F_hog, axis=1, keepdims=True) + 1e-10)
    F_hist = F_hist / (np.linalg.norm(F_hist, axis=1, keepdims=True) + 1e-10)
    F_mom = F_mom / (np.linalg.norm(F_mom, axis=1, keepdims=True) + 1e-10)

    return F_hog, F_hist, F_mom


def extract_spatial_histograms(img_flat, n_bins=16):
    """
    Computes a colour histogram for the whole image AND 4 quadrants.
    Returns concatenated L1-normalised histograms.
    """
    H, W = 32, 32
    R = img_flat[:1024].reshape(H, W)
    G = img_flat[1024:2048].reshape(H, W)
    B = img_flat[2048:].reshape(H, W)

    def get_hist(r_patch, g_patch, b_patch):
        hists = []
        for ch in [r_patch, g_patch, b_patch]:
            lo, hi = ch.min(), ch.max()
            if hi == lo:
                hists.append(np.zeros(n_bins))
            else:
                h, _ = np.histogram(ch, bins=n_bins, range=(lo, hi))
                hists.append(h.astype(float) / (h.sum() + 1e-8))
        return np.concatenate(hists)

    # Global Hist
    features = [get_hist(R, G, B)]

    # 4 Quadrants
    h_mid, w_mid = H // 2, W // 2
    for r_slice in [slice(0, h_mid), slice(h_mid, H)]:
        for c_slice in [slice(0, w_mid), slice(w_mid, W)]:
            features.append(get_hist(R[r_slice, c_slice], G[r_slice, c_slice], B[r_slice, c_slice]))

    return np.concatenate(features)


def gaussian_kernel(A, B, sigma):
    """Gaussian kernel."""
    D2 = np.sum(A**2, axis=1, keepdims=True) + np.sum(B**2, axis=1) - 2 * A @ B.T
    return np.exp(-np.maximum(D2, 0) / (2 * sigma**2))


def chi2_kernel(A, B, gamma=1.0):
    """
    Chi-squared kernel.
    """
    A = np.clip(A, 0, None)
    B = np.clip(B, 0, None)
    eps = 1e-10
    K = np.zeros((len(A), len(B)))
    for i in range(len(A)):
        diff = A[i] - B
        sumv = A[i] + B + eps
        K[i] = np.exp(-gamma * np.clip(np.sum(diff**2 / sumv, axis=1), 0, 500))
    return K


class KernelRidgeClassifier:
    """
    Multi-class kernel ridge regression with one-hot encoding.
    """

    def __init__(self, kernel_fn, lam=1e-6):
        self.kernel_fn = kernel_fn
        self.lam = lam

    def fit(self, X, y):
        self.X_train = X
        self.classes_ = np.unique(y)
        n = X.shape[0]
        K = self.kernel_fn(X, X)
        Y = np.zeros((n, len(self.classes_)))
        for j, c in enumerate(self.classes_):
            Y[y == c, j] = 1.0
        self.alpha_ = solve(K + self.lam * n * np.eye(n), Y, assume_a="pos")

    def predict(self, X):
        scores = self.kernel_fn(X, self.X_train) @ self.alpha_
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X, y):
        return np.mean(self.predict(X) == y)


def save_predictions(Yte, path="Yte_pred.csv"):
    df = pd.DataFrame({"Prediction": Yte})
    df.index += 1
    df.index.name = "Id"
    df.to_csv(path)
    print(f"Predictions saved to {path}  (shape: {df.shape})")


if __name__ == "__main__":

    # Hyperparameters
    SIGMA_HOG = 0.5
    GAMMA_HIST = 0.5
    SIGMA_MOM = 1.0
    LAM = 1e-5

    # Kernel weights
    W_HOG = 0.7
    W_HIST = 0.1
    W_MOM = 0.2

    Xtr, Xte, Ytr = load_data()
    Xtr, Ytr = augment_data_flip(Xtr, Ytr)

    Ftr_hog, Ftr_hist, Ftr_mom = extract_features_separated(Xtr)

    Fte_hog, Fte_hist, Fte_mom = extract_features_separated(Xte)

    print("\nPrecomputing base kernels for training data...")
    K_tr_hog = gaussian_kernel(Ftr_hog, Ftr_hog, SIGMA_HOG)
    K_tr_hist = chi2_kernel(Ftr_hist, Ftr_hist, GAMMA_HIST)
    K_tr_mom = gaussian_kernel(Ftr_mom, Ftr_mom, SIGMA_MOM)

    K_tr_combined = (W_HOG * K_tr_hog) + (W_HIST * K_tr_hist) + (W_MOM * K_tr_mom)

    n = len(Ftr_hog)
    classes = np.unique(Ytr)
    Y_onehot = np.zeros((n, len(classes)))
    for j, c in enumerate(classes):
        Y_onehot[Ytr == c, j] = 1.0

    alpha_final = solve(K_tr_combined + LAM * n * np.eye(n), Y_onehot, assume_a="pos")

    print("Building combined kernel (test vs train)...")
    K_te_hog = gaussian_kernel(Fte_hog, Ftr_hog, SIGMA_HOG)
    K_te_hist = chi2_kernel(Fte_hist, Ftr_hist, GAMMA_HIST)
    K_te_mom = gaussian_kernel(Fte_mom, Ftr_mom, SIGMA_MOM)

    K_te_combined = (W_HOG * K_te_hog) + (W_HIST * K_te_hist) + (W_MOM * K_te_mom)

    print("Predicting on test set...")
    Yte = classes[np.argmax(K_te_combined @ alpha_final, axis=1)]
    save_predictions(Yte, "Yte_pred.csv")
