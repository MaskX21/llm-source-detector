import os
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


# Get the project folder path
base_path = os.path.dirname(__file__)

# Load training data
data_path = os.path.join(base_path, '..', 'data', 'train.csv')
df = pd.read_csv(data_path)

# Separate text and model names
texts = df['text'].fillna('').astype(str)
labels = df['model'].astype(str)


# Convert text into numerical features
char_vector = HashingVectorizer(
    analyzer='char',
    ngram_range=(2, 5),
    n_features=2**18,
    alternate_sign=False,
    norm='l2',
    dtype=np.float32
)

word_vector = HashingVectorizer(
    analyzer='word',
    ngram_range=(1, 2),
    n_features=2**17,
    alternate_sign=False,
    norm='l2',
    token_pattern=r'(?u)\b\w+\b',
    dtype=np.float32
)

# Combine both feature extractors
text_features = FeatureUnion([
    ('char', char_vector),
    ('word', word_vector)
], transformer_weights={
    'char': 1.0,
    'word': 0.85
})


# Prepare training features
X = text_features.transform(texts)


# Create and train the classifier
classifier = LinearSVC(
    C=0.5,
    class_weight='balanced',
    max_iter=5000
)

classifier.fit(X, labels)


# Save the trained model
model_data = {
    'features': text_features,
    'model': classifier,
    'classes': classifier.classes_.tolist(),
    'model_name': 'HashingVectorizer + LinearSVC',
    'training_rows': len(df)
}

output_path = os.path.join(base_path, 'model.joblib')

joblib.dump(model_data, output_path, compress=3)

print("Model training completed!")
print("Total training samples:", len(df))
print("Number of models:", len(classifier.classes_))
print("Saved model at:", output_path)
