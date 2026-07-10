

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

# ------------------------------------------------
# Step 1 - Load Data
# ------------------------------------------------
print("Loading data...")
data = fetch_california_housing(as_frame=True)
df   = data.frame

df_dev, df_test = train_test_split(
    df, test_size=0.2, random_state=42
)

X_dev  = df_dev.drop('MedHouseVal', axis=1).copy()
X_test = df_test.drop('MedHouseVal', axis=1).copy()

# Log transform target for all 3 models
y_dev  = np.log(df_dev['MedHouseVal'].values)
y_test = np.log(df_test['MedHouseVal'].values)

# ------------------------------------------------
# Step 2 - Preprocessing (same for all 3 models)
# ------------------------------------------------

# Clip outliers using 99th percentile from dev only
for col in ['Population', 'AveOccup',
            'AveBedrms', 'AveRooms']:
    upper       = X_dev[col].quantile(0.99)      #99% of data is below this value
    X_dev[col]  = X_dev[col].clip(upper=upper)
    X_test[col] = X_test[col].clip(upper=upper)

# Log transform MedInc for all 3 models
X_dev['MedInc']  = np.log(X_dev['MedInc'])
X_test['MedInc'] = np.log(X_test['MedInc'])

X_dev  = X_dev.values.astype(np.float64)
X_test = X_test.values.astype(np.float64)

print(f"Dev set  : {X_dev.shape}")
print(f"Test set : {X_test.shape}")
print()

# ------------------------------------------------
# Step 3 - Metrics 
# ------------------------------------------------
def rmse_score(y_true, y_pred):
    return np.sqrt(
        np.mean((y_true - y_pred) ** 2)
    )

def mae_score(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def r2_score_fn(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )
    return 1 - (ss_res / ss_tot)

# ------------------------------------------------
# Step 4 - Standard Scaler 
# Only used for Ridge Regression
# ------------------------------------------------
def standard_scale(X_train, X_apply):
    mean          = X_train.mean(axis=0)
    std           = X_train.std(axis=0)
    std[std == 0] = 1
    X_train_s     = (X_train - mean) / std
    X_apply_s     = (X_apply - mean) / std
    return X_train_s, X_apply_s

# ------------------------------------------------
# Step 5 - K Fold Split 
# ------------------------------------------------
def make_folds(n_samples, k=5, random_state=42):  #Split dataset into k equal (or near equal) parts after shuffling.
    np.random.seed(random_state)                  #Make sure the random split is the same every time you run the code.
    indices = np.random.permutation(n_samples)    #creates list of numbers: 0 to n_samples-1 and shuffle them randomly
    folds   = []
    size    = n_samples // k                      #Each fold will have approximately equal number of samples
    for i in range(k):
        if i < k - 1:
            folds.append(
                indices[i*size : (i+1)*size]
            )
        else:
            folds.append(indices[i*size:])
    return folds

# ------------------------------------------------
# Step 6 - Ridge Regression 
# ------------------------------------------------
class RidgeRegression:

    def __init__(self, alpha=1.0):
        self.alpha   = alpha
        self.weights = None

    def fit(self, X, y):
        n_samples = X.shape[0]

        # Add bias column of ones
        X_b     = np.column_stack(
            [np.ones(n_samples), X]
        )

        # Identity matrix
        # Do not regularise bias term
        I       = np.eye(X_b.shape[1])
        I[0, 0] = 0

        # Closed form solution
        # w = (X'X + alphaI)^-1 X'y
        self.weights = (
            np.linalg.inv(
                X_b.T @ X_b + self.alpha * I
            ) @ X_b.T @ y
        )

    def predict(self, X):
        n_samples = X.shape[0]
        X_b       = np.column_stack(
            [np.ones(n_samples), X]
        )
        return X_b @ self.weights

# ------------------------------------------------
# Step 7 - Decision Tree Node
# ------------------------------------------------
class Node:
    def __init__(self,
                 feature=None,                               #which feature (column) the node will split on.
                 threshold=None,                             #split value.
                 left=None,                                  
                 right=None,  
                 value=None):                                #prediction value for a leaf node. e.g. house pricevalue=2.3. For internal decision nodes, value stays None.
        self.feature   = feature                             #Save the feature value inside this node object.
        self.threshold = threshold
        self.left      = left                                #Stores pointers/references to left and right child nodes.
        self.right     = right
        self.value     = value

    def is_leaf(self):
        return self.value is not None                        #True - if node has a prediction value. means if value exists this is leaf stop.

# ------------------------------------------------
# Step 8 - Decision Tree 
# ------------------------------------------------
class DecisionTree:

    def __init__(self,
                 max_depth=12,                           
                 min_samples_split=5,                  
                 min_samples_leaf=2,                     
                 n_features=None):  
                                    
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf  = min_samples_leaf
        self.n_features        = n_features
        self.root              = None

    def fit(self, X, y):                         #trains the decision tree.
        self.root = self._grow(X, y, depth=0)    #creates the tree step-by-step.

    def _grow(self, X, y, depth):
        n_samples, n_cols = X.shape              #tuple of rows(houses) , col(features)

        # Stopping conditions
        if (depth >= self.max_depth or
                n_samples < self.min_samples_split):
            return Node(value=np.mean(y))  

        # Random feature selection
        n_feat   = self.n_features or n_cols  
        n_feat   = min(n_feat, n_cols)        
        feat_ids = np.random.choice(
            n_cols, n_feat, replace=False  
        )

        # Find best split - Which feature and threshold should I use to split the data here?
        best_feat   = None     
        best_thresh = None     
        best_gain   = -np.inf  
        parent_var  = np.var(y) * n_samples  

        for fid in feat_ids:
            col        = X[:, fid]    
            thresholds = np.percentile(
                col, np.linspace(10, 90, 20)   
            ) 
            thresholds = np.unique(thresholds)

            for thresh in thresholds:
                left_mask  = col <= thresh
                right_mask = ~left_mask
                n_left     = left_mask.sum()
                n_right    = right_mask.sum()

                if (n_left  < self.min_samples_leaf or
                        n_right < self.min_samples_leaf):
                    continue                                #Skip the rest of the code for this threshold and move to the next threshold in the loop.

                left_var  = (
                    np.var(y[left_mask]) * n_left           #total error on left group by computng variance
                )
                right_var = (
                    np.var(y[right_mask]) * n_right
                )
                gain = parent_var - (
                    left_var + right_var                    #How much error did we reduce by splitting?
                )

                if gain > best_gain:
                    best_gain   = gain
                    best_feat   = fid
                    best_thresh = thresh

        if best_feat is None:        
            return Node(value=np.mean(y))                  #Final prediction = average of target values here

        left_mask  = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        return Node(
            feature=best_feat,
            threshold=best_thresh,
            left=self._grow(   
                X[left_mask],
                y[left_mask],
                depth + 1
            ),
            right=self._grow(
                X[right_mask],
                y[right_mask],
                depth + 1
            )
        )

    def _predict_one(self, x, node):   
        if node.is_leaf():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        return np.array(
            [self._predict_one(x, self.root)
             for x in X]
        )

# ------------------------------------------------
# Step 9 - Random Forest 
# ------------------------------------------------
class RandomForest:

    def __init__(self,  
                 n_estimators=100,                #How many decision trees do we build?
                 max_depth=12,
                 min_samples_split=5,
                 min_samples_leaf=2,
                 max_features='sqrt',  
                 random_state=42):
        self.n_estimators      = n_estimators
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf  = min_samples_leaf
        self.max_features      = max_features
        self.random_state      = random_state
        self.trees             = []

    def fit(self, X, y):      
        np.random.seed(self.random_state)  
        self.trees        = []
        n_samples, n_cols = X.shape

        if self.max_features == 'sqrt':
            n_feat = max(1, int(np.sqrt(n_cols)))  

        for i in range(self.n_estimators):  

            # Bootstrap sample
            idx    = np.random.choice(
                n_samples, n_samples, replace=True
            )
            X_boot = X[idx]
            y_boot = y[idx]

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                n_features=n_feat
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

            if (i + 1) % 10 == 0:
                print(
                    f"  Tree {i+1}/"
                    f"{self.n_estimators} built"
                )

    def predict(self, X):
        all_preds = np.array(
            [tree.predict(X) for tree in self.trees]
        )
        return all_preds.mean(axis=0)   

# ================================================
# MODEL 1 - RIDGE REGRESSION 
# ================================================
print("=" * 55)
print("MODEL 1 - RIDGE REGRESSION FROM SCRATCH")
print("=" * 55)
print()

folds        = make_folds(len(X_dev), k=5)
r_rmse_cv    = []
r_mae_cv     = []
r_r2_cv      = []

for i in range(5):
    val_idx   = folds[i]
    train_idx = np.concatenate(
        [folds[j] for j in range(5) if j != i]
    )

    X_tr  = X_dev[train_idx]
    y_tr  = y_dev[train_idx]
    X_val = X_dev[val_idx]
    y_val = y_dev[val_idx]

    X_tr_s, X_val_s = standard_scale(X_tr, X_val)

    ridge = RidgeRegression(alpha=1.0)
    ridge.fit(X_tr_s, y_tr)
    y_pred = ridge.predict(X_val_s)

    fold_rmse = rmse_score(y_val, y_pred)
    fold_mae  = mae_score(y_val, y_pred)
    fold_r2   = r2_score_fn(y_val, y_pred)

    r_rmse_cv.append(fold_rmse)
    r_mae_cv.append(fold_mae)
    r_r2_cv.append(fold_r2)

    print(
        f"  Fold {i+1} — "
        f"RMSE {fold_rmse:.4f}  "
        f"MAE {fold_mae:.4f}  "
        f"R2 {fold_r2:.4f}"
    )

print()
print(
    f"CV RMSE : "
    f"{np.mean(r_rmse_cv):.4f} +/- "
    f"{np.std(r_rmse_cv):.4f}"
)
print(
    f"CV MAE  : "
    f"{np.mean(r_mae_cv):.4f}  +/- "
    f"{np.std(r_mae_cv):.4f}"
)
print(
    f"CV R2   : "
    f"{np.mean(r_r2_cv):.4f}  +/- "
    f"{np.std(r_r2_cv):.4f}"
)

print()
print("Training final Ridge on full dev set...")
X_dev_s, X_test_s = standard_scale(X_dev, X_test)
ridge_final        = RidgeRegression(alpha=1.0)
ridge_final.fit(X_dev_s, y_dev)
y_pred_ridge       = ridge_final.predict(X_test_s)

print()
print("--- Ridge Final Test Set Results ---")
ridge_test_rmse = rmse_score(y_test, y_pred_ridge)
ridge_test_mae  = mae_score(y_test, y_pred_ridge)
ridge_test_r2   = r2_score_fn(y_test, y_pred_ridge)
print(f"RMSE : {ridge_test_rmse:.4f}")
print(f"MAE  : {ridge_test_mae:.4f}")
print(f"R2   : {ridge_test_r2:.4f}")

# ================================================
# MODEL 2 - RANDOM FOREST 
# 50 trees for CV folds
# 100 trees for final training and test
# ================================================
print()
print("=" * 55)
print("MODEL 2 - RANDOM FOREST FROM SCRATCH")
print("=" * 55)
print()

folds     = make_folds(len(X_dev), k=5)
rf_rmse_cv = []
rf_mae_cv  = []
rf_r2_cv   = []

for i in range(5):
    print(f"--- Fold {i+1} of 5 (50 trees) ---")

    val_idx   = folds[i]
    train_idx = np.concatenate(
        [folds[j] for j in range(5) if j != i]
    )

    X_tr  = X_dev[train_idx]
    y_tr  = y_dev[train_idx]
    X_val = X_dev[val_idx]
    y_val = y_dev[val_idx]

    # 50 trees for cross validation
    rf_cv = RandomForest(
        n_estimators=50,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42
    )
    rf_cv.fit(X_tr, y_tr)
    y_pred = rf_cv.predict(X_val)

    fold_rmse = rmse_score(y_val, y_pred)
    fold_mae  = mae_score(y_val, y_pred)
    fold_r2   = r2_score_fn(y_val, y_pred)

    rf_rmse_cv.append(fold_rmse)
    rf_mae_cv.append(fold_mae)
    rf_r2_cv.append(fold_r2)

    print(f"Fold {i+1} Result:")
    print(f"  RMSE : {fold_rmse:.4f}")
    print(f"  MAE  : {fold_mae:.4f}")
    print(f"  R2   : {fold_r2:.4f}")
    print()

print(
    f"CV RMSE : "
    f"{np.mean(rf_rmse_cv):.4f} +/- "
    f"{np.std(rf_rmse_cv):.4f}"
)
print(
    f"CV MAE  : "
    f"{np.mean(rf_mae_cv):.4f}  +/- "
    f"{np.std(rf_mae_cv):.4f}"
)
print(
    f"CV R2   : "
    f"{np.mean(rf_r2_cv):.4f}  +/- "
    f"{np.std(rf_r2_cv):.4f}"
)

# Random Forest - Final training with 100 trees
print()
print("Training final Random Forest with 100 trees...")
print()

rf_final = RandomForest(
    n_estimators=100,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42
)
rf_final.fit(X_dev, y_dev)

print()
print("Predicting on test set...")
y_pred_rf = rf_final.predict(X_test)

print()
print("--- Random Forest Final Test Set Results ---")
rf_test_rmse = rmse_score(y_test, y_pred_rf)
rf_test_mae  = mae_score(y_test, y_pred_rf)
rf_test_r2   = r2_score_fn(y_test, y_pred_rf)
print(f"RMSE : {rf_test_rmse:.4f}")
print(f"MAE  : {rf_test_mae:.4f}")
print(f"R2   : {rf_test_r2:.4f}")

# ================================================
# MODEL 3 - GRADIENT BOOSTING (scikit-learn)
# 100 estimators for both CV and final training
# ================================================
print()
print("=" * 55)
print("MODEL 3 - GRADIENT BOOSTING (scikit-learn)")
print("=" * 55)
print()

folds     = make_folds(len(X_dev), k=5)
gb_rmse_cv = []
gb_mae_cv  = []
gb_r2_cv   = []

for i in range(5):
    print(f"Fold {i+1} of 5 running...")

    val_idx   = folds[i]
    train_idx = np.concatenate(
        [folds[j] for j in range(5) if j != i]
    )

    X_tr  = X_dev[train_idx]
    y_tr  = y_dev[train_idx]
    X_val = X_dev[val_idx]
    y_val = y_dev[val_idx]

    gb_fold = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=5,
        random_state=42
    )
    gb_fold.fit(X_tr, y_tr)
    y_pred = gb_fold.predict(X_val)

    fold_rmse = rmse_score(y_val, y_pred)
    fold_mae  = mae_score(y_val, y_pred)
    fold_r2   = r2_score_fn(y_val, y_pred)

    gb_rmse_cv.append(fold_rmse)
    gb_mae_cv.append(fold_mae)
    gb_r2_cv.append(fold_r2)

    print(
        f"  RMSE : {fold_rmse:.4f}  "
        f"MAE : {fold_mae:.4f}  "
        f"R2 : {fold_r2:.4f}"
    )

print()
print(
    f"CV RMSE : "
    f"{np.mean(gb_rmse_cv):.4f} +/- "
    f"{np.std(gb_rmse_cv):.4f}"
)
print(
    f"CV MAE  : "
    f"{np.mean(gb_mae_cv):.4f}  +/- "
    f"{np.std(gb_mae_cv):.4f}"
)
print(
    f"CV R2   : "
    f"{np.mean(gb_r2_cv):.4f}  +/- "
    f"{np.std(gb_r2_cv):.4f}"
)

# Gradient Boosting - Final training with 100 trees
print()
print("Training final Gradient Boosting model...")
gb_final = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=5,
    random_state=42
)
gb_final.fit(X_dev, y_dev)
y_pred_gb = gb_final.predict(X_test)

print()
print("--- Gradient Boosting Final Test Set Results ---")
gb_test_rmse = rmse_score(y_test, y_pred_gb)
gb_test_mae  = mae_score(y_test, y_pred_gb)
gb_test_r2   = r2_score_fn(y_test, y_pred_gb)
print(f"RMSE : {gb_test_rmse:.4f}")
print(f"MAE  : {gb_test_mae:.4f}")
print(f"R2   : {gb_test_r2:.4f}")

# ================================================
# FINAL SUMMARY TABLE
# ================================================
print()
print("=" * 55)
print("COMPLETE RESULTS SUMMARY")
print("=" * 55)
print()
print(
    f"{'Model':<25}"
    f"{'CV RMSE':>9}"
    f"{'CV R2':>8}"
    f"{'Test RMSE':>11}"
    f"{'Test R2':>9}"
)
print("-" * 55)
print(
    f"{'Ridge Regression':<25}"
    f"{np.mean(r_rmse_cv):>9.4f}"
    f"{np.mean(r_r2_cv):>8.4f}"
    f"{ridge_test_rmse:>11.4f}"
    f"{ridge_test_r2:>9.4f}"
)
print(
    f"{'Random Forest':<25}"
    f"{np.mean(rf_rmse_cv):>9.4f}"
    f"{np.mean(rf_r2_cv):>8.4f}"
    f"{rf_test_rmse:>11.4f}"
    f"{rf_test_r2:>9.4f}"
)
print(
    f"{'Gradient Boosting':<25}"
    f"{np.mean(gb_rmse_cv):>9.4f}"
    f"{np.mean(gb_r2_cv):>8.4f}"
    f"{gb_test_rmse:>11.4f}"
    f"{gb_test_r2:>9.4f}"
)
