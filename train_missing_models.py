"""
train_missing_models.py

Recreates the missing machine-learning models using the already
preprocessed training data.

Models created:
1. Random Forest
2. Voting Classifier
3. Stacking Classifier
"""

import os
import time
import joblib

from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier,
)

from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier


# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PREPROC_DIR = os.path.join(BASE_DIR, "preprocessed_ouput")

MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# LOAD TRAINING DATA
# ─────────────────────────────────────────────────────────────

print("\nLoading training data...")

X_train = joblib.load(
    os.path.join(PREPROC_DIR, "X_train.pkl")
)

y_train = joblib.load(
    os.path.join(PREPROC_DIR, "y_train.pkl")
)

print("Training data loaded successfully.")

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# ─────────────────────────────────────────────────────────────
# RANDOM FOREST
# ─────────────────────────────────────────────────────────────

print("\nTraining Random Forest...")

start = time.time()

random_forest = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

random_forest.fit(X_train, y_train)

print(
    f"Random Forest trained in "
    f"{time.time() - start:.2f} seconds."
)

joblib.dump(
    random_forest,
    os.path.join(MODELS_DIR, "random_forest.pkl"),
)

print("Saved: random_forest.pkl")


# ─────────────────────────────────────────────────────────────
# LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────────
# We create a fresh version for the ensemble pipeline.

print("\nPreparing Logistic Regression...")

logistic_regression = LogisticRegression(
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
)

logistic_regression.fit(X_train, y_train)


# ─────────────────────────────────────────────────────────────
# XGBOOST
# ─────────────────────────────────────────────────────────────

print("\nPreparing XGBoost...")

xgboost_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

xgboost_model.fit(X_train, y_train)


# ─────────────────────────────────────────────────────────────
# VOTING CLASSIFIER
# ─────────────────────────────────────────────────────────────

print("\nTraining Voting Classifier...")

start = time.time()

voting_classifier = VotingClassifier(
    estimators=[
        ("lr", logistic_regression),
        ("rf", random_forest),
        ("xgb", xgboost_model),
    ],
    voting="soft",
)

voting_classifier.fit(X_train, y_train)

print(
    f"Voting Classifier trained in "
    f"{time.time() - start:.2f} seconds."
)

joblib.dump(
    voting_classifier,
    os.path.join(MODELS_DIR, "voting_classifier.pkl"),
)

print("Saved: voting_classifier.pkl")


# ─────────────────────────────────────────────────────────────
# STACKING CLASSIFIER
# ─────────────────────────────────────────────────────────────

print("\nTraining Stacking Classifier...")
print("This may take several minutes...")

start = time.time()

stacking_classifier = StackingClassifier(
    estimators=[
        (
            "lr",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "xgb",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ],

    final_estimator=LogisticRegression(
        max_iter=1000,
        random_state=42,
    ),

    cv=5,
    n_jobs=-1,
)

stacking_classifier.fit(X_train, y_train)

print(
    f"Stacking Classifier trained in "
    f"{time.time() - start:.2f} seconds."
)

joblib.dump(
    stacking_classifier,
    os.path.join(MODELS_DIR, "stacking_classifier.pkl"),
)

print("Saved: stacking_classifier.pkl")


# ─────────────────────────────────────────────────────────────
# FINISHED
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("ALL MISSING MODELS CREATED SUCCESSFULLY!")
print("=" * 55)

print("\nSaved models:")

for filename in sorted(os.listdir(MODELS_DIR)):
    path = os.path.join(MODELS_DIR, filename)

    size = os.path.getsize(path)

    print(f"{filename} — {size / (1024 * 1024):.2f} MB")