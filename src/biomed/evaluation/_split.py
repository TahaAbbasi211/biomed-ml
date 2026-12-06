"""Internal split-feature helpers for leakage-free evaluation."""


def prepare_split_features(feature_factory, X, y, groups, tr, te):
    """Fit features on the training indices only and transform train/test splits."""
    if feature_factory is None:
        return X[tr], X[te]
    fe = feature_factory()
    g_tr = None if groups is None else groups[tr]
    g_te = None if groups is None else groups[te]
    return fe.fit_transform(X[tr], y[tr], g_tr), fe.transform(X[te], g_te)
