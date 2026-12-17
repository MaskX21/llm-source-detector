import os
import pandas as pd
import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, '..', 'data', 'train.csv')
OUT = os.path.join(BASE, 'model.joblib')

df = pd.read_csv(DATA)
texts = df['text'].fillna('').astype(str)
labels = df['model'].astype(str)
features = FeatureUnion([
    ('char', HashingVectorizer(analyzer='char', ngram_range=(2, 5), n_features=2**18,
        alternate_sign=False, norm='l2', dtype=np.float32)),
    ('word', HashingVectorizer(analyzer='word', ngram_range=(1, 2), n_features=2**17,
        alternate_sign=False, norm='l2', token_pattern=r'(?u)\b\w+\b', dtype=np.float32))
], transformer_weights={'char': 1.0, 'word': 0.85})
X = features.transform(texts)
model = LinearSVC(C=0.5, class_weight='balanced', max_iter=5000)
model.fit(X, labels)
joblib.dump({'features': features, 'model': model, 'classes': list(model.classes_),
             'model_name': 'Character + word HashingVectorizer / LinearSVC',
             'training_rows': len(df)}, OUT, compress=3)
print('Saved:', OUT, '| rows:', len(df), '| classes:', len(model.classes_))
