"""Surrogate-guided network optimization with constrained random-key decoding."""

import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.svm import SVR


def decode(points, sizes):
    width = points.shape[1]//2
    bits = np.zeros_like(points, dtype=np.int64)
    for index, size in enumerate(sizes):
        left = index*width
        chosen = np.argsort(-points[:, left:left+width], axis=1, kind='stable')[:,:size]
        np.put_along_axis(bits, left+chosen, 1, axis=1)
    return bits


def optimize(score, initial, random, budget):
    batch = 32
    assert budget % batch == 0
    cycles = budget//batch-1
    sizes = [int(group.sum()) for group in np.split(initial[0],2)]
    dimensions = initial.shape[1]
    points = random.random((batch,dimensions))
    points[:len(initial)] = initial*.8+.1
    observed = score(decode(points,sizes))
    for cycle in range(1,cycles+1):
        targets = (observed-observed.mean())/max(observed.std(),1e-10)
        models = [SVR(),RandomForestRegressor(n_estimators=32,random_state=cycle,n_jobs=1)]
        folds = KFold(5, shuffle=True, random_state=cycle)
        performance = [cross_val_score(model, points, targets, cv=folds, scoring='neg_mean_absolute_error').mean()
                       for model in models]
        model = models[np.argmax(performance)].fit(points,targets)
        centers = points[np.argsort(observed,kind='stable')[:batch],None,:]
        sigma = .5*(1-np.log1p(cycle/cycles)**2)**4
        lower, upper = ndtr(-centers/sigma), ndtr((1-centers)/sigma)
        proposals = centers+sigma*ndtri(lower+(upper-lower)*random.random((batch,64+cycle*32,dimensions)))
        estimates = model.predict(proposals.reshape(-1,dimensions)).reshape(batch,-1)
        selected = proposals[np.arange(batch),estimates.argmin(axis=1)]
        points = np.vstack((points,selected))
        observed = np.r_[observed, score(decode(selected,sizes))]
    assert len(observed)==budget
    return decode(points[observed.argmin():observed.argmin()+1],sizes)[0]
