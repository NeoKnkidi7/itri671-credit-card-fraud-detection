import numpy as np
import pandas as pd
from pathlib import Path
rng = np.random.default_rng(42)
n = 5000
fraud_rate = 0.01
classes = (rng.random(n) < fraud_rate).astype(int)
df = pd.DataFrame({'Time': rng.integers(0, 172800, n)})
for i in range(1, 29):
    df[f'V{i}'] = rng.normal(0, 1, n) + classes * rng.normal(0.25, 0.15, n)
df['Amount'] = np.where(classes == 1, rng.gamma(3, 45, n), rng.gamma(2, 30, n))
df['Class'] = classes
Path('data/raw').mkdir(parents=True, exist_ok=True)
df.to_csv('data/raw/creditcard_demo.csv', index=False)
print('Created data/raw/creditcard_demo.csv')
