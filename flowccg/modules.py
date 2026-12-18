"""Jia et al. (2022) functional module clustering, ported from upstream code/functional_clustering.py
and code/pca_basic.py (Fig1_clustering_method.ipynb): each source unit's directed weights to every
target are its features; StandardScaler over sources; PCA keeping the components that explain 80 %
of the variance (their pca_basic: features scaled per sample, covariance, SVD); k-means (k = 3,
minit='points', iter=1000, thresh=5e-6) run 100 times; co-clustering probability matrix; Ward
linkage on that matrix; fcluster to k clusters. Clusters are then named by their mean outgoing
weight: driver (most positive), driven (most negative), weak (in between), as in the paper.
"""
import numpy as np
from scipy.cluster.vq import kmeans2
import scipy.cluster.hierarchy as sch
from sklearn.preprocessing import StandardScaler, scale


def pca_basic(data, threshold=0.8):
    X = data.T                                         # features x samples
    Xs = scale(X, axis=0)
    U, s, _ = np.linalg.svd(np.cov(Xs))
    cum = np.cumsum(s) / s.sum()
    k = int(np.searchsorted(cum, threshold)) + 1       # first k with cum >= threshold
    return U[:, :k].T @ Xs, k                          # (k x samples)


def jia_clusters(W, k=3, n_boot=100, seed=0):
    """Labels (1..k), names {'driver','weak','driven'} per label, mean outgoing weight per label,
    number of PCs kept."""
    X = np.nan_to_num(np.asarray(W, float))
    Xn = StandardScaler().fit_transform(X)
    Z, n_pc = pca_basic(Xn, 0.8)
    data = np.nan_to_num(Z.T)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    co = np.zeros((n, n))
    for _ in range(n_boot):
        lab = kmeans2(data, k, iter=1000, thresh=5e-6, minit="points", seed=rng)[1]
        co += lab[:, None] == lab[None, :]
    co /= n_boot
    labels = sch.fcluster(sch.linkage(co, "ward"), k, criterion="maxclust")
    out_w = {c: float(np.nanmean(np.asarray(W, float)[labels == c])) for c in np.unique(labels)}
    order = sorted(out_w, key=out_w.get)               # most negative first
    names = {order[0]: "driven", order[-1]: "driver"}
    for c in order[1:-1]:
        names[c] = "weak"
    return labels, names, out_w, n_pc
