import time, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0); x = rng.normal(size=(960, 10)); y = x[:, 0] + rng.normal(size=960)
t = time.time()
for _ in range(5): HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, random_state=0, early_stopping=False).fit(x, y)
print((time.time() - t) / 5)
