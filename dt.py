import numpy as np
import pandas as pd
from scipy.io import arff

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn import tree 
from collections import Counter
import os
import math

class Discretizer:
    def __init__(self, method='quartile', k_bins=4, max_bins=6, min_purity=0.9):
        
        """
        Initializes the Discretizer with the selected method and its parameters
        """
        self.method = method
        self.k_bins = k_bins
        self.max_bins = max_bins
        self.min_purity = min_purity
    def adaptive_binning(self, X, y, feature_index, max_bins=8, min_purity=0.9):
        """
        Adaptive binning based on class label purity, splitting recursively until conditions are met
        """
        feature = X[:, feature_index]
        sorted_indices = np.argsort(feature)
        feature_sorted = feature[sorted_indices]
        y_sorted = y[sorted_indices]

        bins = []
        queue = [(0, len(feature_sorted))]

        while queue and len(bins) < max_bins - 1:
            start, end = queue.pop(0)
            if end - start <= 1:
                continue
            y_segment = y_sorted[start:end]
            counts = np.bincount(pd.factorize(y_segment)[0])
            purity = np.max(counts) / np.sum(counts)
            if purity >= min_purity:
                continue
            mid = (start + end) // 2
            threshold = (feature_sorted[mid - 1] + feature_sorted[mid]) / 2
            bins.append(threshold)
            queue.append((start, mid))
            queue.append((mid, end))

        bins = sorted(list(set(bins)))
        return bins
            

    def discretize_features(self, X, y=None):
        """
        Discretizes features using the selected method:
        - 'quartile': splits features into quartiles based on 25th, 50th, 75th percentiles.
        - 'equal_width': splits the range of the feature into k equal-width bins.
        - 'equal_frequency': splits the feature into bins with equal frequency of samples.
        - 'adaptive': adaptive binning based on label purity.
        """
        X_discretized = np.zeros_like(X)
        for j in range(X.shape[1]):
            feature = X[:, j]
            
            if self.method == 'quartile':
                q = np.percentile(feature, [25, 50, 75])
                X_discretized[:, j] = np.digitize(feature, bins=q)
            
            elif self.method == 'equal_width':
                min_val = feature.min()
                max_val = feature.max()
                bins = np.linspace(min_val, max_val, self.k_bins + 1)[1:-1]
                X_discretized[:, j] = np.digitize(feature, bins=bins)

            
            elif self.method == 'equal_frequency':
                percentiles = np.linspace(0, 100, self.k_bins + 1)[1:-1]
                bins = np.percentile(feature, percentiles)
                X_discretized[:, j] = np.digitize(feature, bins=bins)
            
            elif self.method == 'adaptive':
                if y is None:
                    raise ValueError("y is needed")
                bins = self.adaptive_binning(X, y, j, max_bins=6, min_purity=0.9)
                X_discretized[:, j] = np.digitize(feature, bins=bins)    

            else:
                raise ValueError("روش نامعتبر است. از 'quartile' یا 'equal_width' استفاده کن.")
        
        return X_discretized



#  Load ARFF dataset and convert to pandas DataFrame
data, meta = arff.loadarff('dataset_6_letter.arff.txt')  
df = pd.DataFrame(data)

#  Separate features (X) and labels (y)
X = df.iloc[:, :-1].values  # 16 ویژگی عددی
y = df['class'].str.decode('utf-8').values  # برچسب‌ها (A تا Z)
feature_names = df.iloc[:, :-1].columns

#Apply discretization to reduce complexity and improve model performance
discretizer = Discretizer(method='adaptive', max_bins=8, min_purity=0.9)
X_discretized = discretizer.discretize_features(X,y)

# convert to dataframe
df_discretized = pd.DataFrame(X_discretized, columns=feature_names)
df_discretized['class'] = y

# Discretization using selected method
# method = 'quartile'  
# method = 'equal_width'
# method = 'equal_frequency'
method = 'adaptive'
file_name = f'letter_discretized_{method}.csv'
df_discretized.to_csv(file_name, index=False)
print(f"✅ دیتاست گسسته‌سازی شده با روش {method} ذخیره شد: {file_name}")


#new
# Prepare data for discretization comparison
discretizer_quartile = Discretizer(method='quartile')
X_quartile = discretizer_quartile.discretize_features(X, y)

discretizer_equal_width = Discretizer(method='equal_width')
X_equal_width = discretizer_equal_width.discretize_features(X, y)

discretizer_equal_frequency = Discretizer(method='equal_frequency')
X_equal_frequency = discretizer_equal_frequency.discretize_features(X, y)

discretizer_adaptive = Discretizer(method='adaptive', max_bins=6, min_purity=0.9)
X_adaptive = discretizer_adaptive.discretize_features(X, y)





# Display a few samples of the original and discretized data
print("چند نمونه از داده‌های اصلی:")
print(df.iloc[:, :-1].head())
print("\nچند نمونه از داده‌های گسسته‌شده:")
print(df_discretized.head())

# save the discretized dataset
df_discretized.to_csv('letter_discretized.csv', index=False)
print("دیتاست گسسته‌شده ذخیره شد: letter_discretized.csv")




# Generate .npy files if they do not already exist
if not all(os.path.exists(f) for f in ['X_train.npy', 'y_train.npy', 'X_test.npy', 'y_test.npy']):
    print("فایل‌های .npy پیدا نشدند. تولید فایل‌ها از letter_discretized.csv...")
    try:
        df = pd.read_csv('letter_discretized_adaptive.csv')
        X = df.drop('class', axis=1).values
        y = df['class'].values
        # تبدیل داده‌ها به نوع عددی (برای جلوگیری از Object Arrays)
        X = X.astype(float)  
        y = y.astype(str)    # keep labels as strings
        
        # Split data into 64% Train, 16% Validation, 20% Test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )
        # ذخیره به‌صورت .npy
        np.save('X_train.npy', X_train)
        np.save('y_train.npy', y_train)
        np.save('X_val.npy', X_val)
        np.save('y_val.npy', y_val)
        np.save('X_test.npy', X_test)
        np.save('y_test.npy', y_test)
        print("فایل‌های .npy با موفقیت تولید شدند.")
    except FileNotFoundError:
        print("خطا: فایل letter_discretized.csv پیدا نشد.")
        exit(1)



#Class Node
class Node():
    def __init__(self, feature_index=None, thresholds=None, children=None, info_gain=None, value=None):
        """
        Represents a single node in the Decision Tree.
        """
        self.feature_index = feature_index
        self.thresholds = thresholds if thresholds is not None else []
        self.children = children if children is not None else []
        self.info_gain = info_gain
        self.value = value

# کلاس DecisionTreeClassifier
class DecisionTreeClassifier():
    def __init__(self, min_sample_split=2, max_depth=2, num_splits=3, criterion="entropy"):
        """
        Initializes the custom Decision Tree Classifier.
        """
        self.root = None
        self.min_sample_split = min_sample_split
        self.max_depth = max_depth
        self.num_splits = num_splits  
        self.criterion = criterion

    
    def build_tree(self, dataset, curr_depth=0):
        """
        Recursively builds the decision tree by finding the best split at each node.
        """
        X, Y = dataset[:, :-1], dataset[:, -1]
        num_samples, num_features = X.shape
        if num_samples >= self.min_sample_split and curr_depth <= self.max_depth:
            best_split = self.get_best_split(dataset, num_samples, num_features)
            if best_split["info_gain"] > 0:
                children = [self.build_tree(subset, curr_depth + 1) for subset in best_split["datasets"]]
                return Node(feature_index=best_split["feature_index"], thresholds=best_split["thresholds"],
                            children=children, info_gain=best_split["info_gain"])
        return Node(value=self.majority_class(Y))

    def get_best_split(self, dataset, num_samples, num_features):
        """
        Finds the best feature and thresholds to split the dataset to maximize information gain or minimize Gini.
        """
        best_split = {"info_gain": -float("inf"), "feature_index": None, "thresholds": [], "datasets": []}
        
        for feature_index in range(num_features):
            X = dataset[:, :-1]
            unique_values = np.unique(X[:, feature_index])
            if len(unique_values) > 1:
                unique_values = np.unique(X[:, feature_index]).astype(float)

                thresholds = unique_values[:-1]  # آستانه‌ها رو از مقادیر میانی می‌گیریم
                subsets = self.split(dataset, feature_index, thresholds)
                if len(subsets) > 1:
                    info_gain = self.information_gain(dataset[:, -1], [subset[:, -1] for subset in subsets])
                    if info_gain > best_split["info_gain"]:
                        best_split = {"info_gain": info_gain, "feature_index": feature_index, 
                                      "thresholds": thresholds, "datasets": subsets}

        return best_split

    
    def split(self, dataset, feature_index, thresholds):
        """
        Splits the dataset into subsets based on the given feature and thresholds.
        """
        subsets = []
        data = dataset[dataset[:, feature_index].argsort()]  # sort for efficiency
        start = 0
        for t in thresholds:
            end = np.searchsorted(data[:, feature_index], t, side='right')
            if end > start:
                subsets.append(data[start:end])
            start = end
        if start < len(data):
            subsets.append(data[start:])
        return subsets
        

    def information_gain(self, parent, children):
        """
        Calculates the information gain after splitting parent into children.
        """
        if self.criterion == "gini":
            parent_impurity = self.gini_index(parent)
            weighted_impurity = 0
            for child in children:
                weight = len(child) / len(parent)
                weighted_impurity += weight * self.gini_index(child)
            return parent_impurity - weighted_impurity
        else:
            parent_entropy = self.entropy(parent)
            weighted_entropy = 0
            for child in children:
                weight = len(child) / len(parent)
                weighted_entropy += weight * self.entropy(child)
            return parent_entropy - weighted_entropy
        
    def entropy(self, y):
        """
        Computes the entropy of the label distribution y.
        """
        if len(y) == 0:
            return 0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        return entropy

    def gini_index(self, y):
        """
        Computes the Gini impurity of the label distribution y.
        """
        if len(y) == 0:
            return 0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        gini = 1 - np.sum(probabilities ** 2)
        return gini

    def calculate_leaf_value(self, Y):
        """
        Determine the majority class label in a leaf node
        """
        return max(set(Y), key=list(Y).count)

    def print_tree(self, node=None, indent="", depth=0):
        """
        Recursively prints the structure of the tree, showing features, thresholds, and leaf predictions for interpretability.
        """
        if node is None:
            node = self.root

        if node.value is not None:
            print(indent + f"🌿 Leaf: Predict = {node.value}")
        else:
            # محاسبه معیار impurity گره
            criterion_value = node.info_gain if self.criterion == "entropy" else 1 - node.info_gain
            criterion_name = "Info Gain" if self.criterion == "entropy" else "Gini Reduction"

            print(indent + f"🌳 Node: Feature {node.feature_index} | {criterion_name}: {node.info_gain:.4f}")

            for i, child in enumerate(node.children):
                threshold = node.thresholds[i] if i < len(node.thresholds) else "max"
                print(indent + f"  └── Branch {i}: <= {threshold}")
                self.print_tree(child, indent + "      ", depth + 1)

    def fit(self, X, Y):
        """
    Builds the decision tree from the training data.
    - X: Training features
    - Y: Training labels
    """
        dataset = np.column_stack((X, Y))
        self.root = self.build_tree(dataset)

    def predict(self, X):
        """
        Predicts labels for a set of samples X using the trained decision tree.
        """
        predictions = []
        for x in X:
            prediction = self.make_prediction(x, self.root)
            predictions.append(prediction)
        return np.array(predictions)

    def make_prediction(self, x, tree):
        """
        Predicts the label for a single sample x by traversing the tree.
        """
        if tree.value is not None:
            return tree.value

        feature_val = float(x[tree.feature_index])
        for i, threshold in enumerate(tree.thresholds):
            if feature_val <= threshold:
                return self.make_prediction(x, tree.children[i])
        
        # اگه هیچ آستانه‌ای صدق نکرد، به آخرین گره برو
        if tree.children and len(tree.children) > 0:
            return self.make_prediction(x, tree.children[-1])
        else:
            return tree.value  # برگشت به مقدار پیش‌فرض اگه گره‌ای وجود نداشته باشه

    def accuracy(self, y_true, y_pred):
        """
        Calculates the accuracy between true labels and predicted labels.
        """
        return np.mean(y_true == y_pred) 

    def post_prune(self, node, X_val, y_val):
        """
        Recursively performs post-pruning on the tree by checking if replacing a subtree with a leaf improves validation accuracy.
        """
        if node is None or node.value is not None:
            return node

        for i in range(len(node.children)):
            node.children[i] = self.post_prune(node.children[i], X_val, y_val)

        # اگر گره داخلی هست، ببین حذفش بهتره یا نه
        y_pred_before = self.predict(X_val)
        acc_before = self.accuracy(y_val, y_pred_before)

        backup = node.children
        backup_thresholds = node.thresholds
        node.children = []
        node.thresholds = []
        node.value = self.majority_class(y_val)  

        y_pred_after = self.predict(X_val)
        acc_after = self.accuracy(y_val, y_pred_after)

        # print(f"pruning node with feature{node.feature_index}: acc before={acc_before: .4f}, acc after={acc_after: .4f}")
        
        if acc_after < acc_before:
            
            node.children = backup
            node.thresholds = backup_thresholds
            node.value = None

        return node   
    def prune(self, X_val, y_val):
        """
        Starts the pruning process from the root of the tree.
        """
        self.root = self.post_prune(self.root, X_val, y_val)    

    def majority_class(self, y):
        """
        Finds the most common class in the label list y
        """
        return Counter(y).most_common(1)[0][0]
    
    def count_nodes(self, node=None):
        """
        Counts the total number of nodes in the tree.
        """
        if node is None:
            node = self.root
        if node.value is not None:
            return 1
        count = 1
        for child in node.children:
            count += self.count_nodes(child)
            return count
    
       
    def extract_features(self, node=None, feature_list=None):
        """
        Collects feature indices used in tree splits
        """
        if feature_list is None:
            feature_list = []
        if node is None:
            node = self.root
        if node.value is not None:
            return
        feature_list.append(node.feature_index)
        for child in node.children:
            self.extract_features(child, feature_list)
        return feature_list    

#loading files
try:
    X_train = np.load('X_train.npy', allow_pickle=True)
    y_train = np.load('y_train.npy', allow_pickle=True)
    X_val = np.load('X_val.npy', allow_pickle=True)
    y_val = np.load('y_val.npy',allow_pickle=True)
    X_test = np.load('X_test.npy', allow_pickle=True)
    y_test = np.load('y_test.npy', allow_pickle=True)
except FileNotFoundError:
    print("خطا: یکی از فایل‌های .npy پیدا نشد. لطفاً فایل‌ها رو تولید کنید.")
    exit(1)
except ValueError as e:
    print(f"خطا در بارگذاری داده‌ها: {e}. مطمئن شو داده‌ها درست ذخیره شده‌اند.")
    exit(1)

#check the shape of the data
if X_train.shape[0] != len(y_train) or X_test.shape[0] != len(y_test):
    print("خطا: ابعاد X و y همخوانی ندارند.")
    exit(1)


# ✅ مقایسه با Cross Validation روی sklearn DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier as SklearnDT

# اجرای Cross Validation روی کل داده X و y
clf_sklearn = SklearnDT(criterion='entropy', max_depth=15, random_state=42)

scores = cross_val_score(clf_sklearn, X, y, cv=5)

print(f"\n====== نتیجه Cross Validation با مدل sklearn ======")
print(f"نتایج Foldها: {scores}")
print(f"میانگین دقت Cross Validation: {scores.mean():.4f}\n")


# Setup parameters and lists to track results during model evaluation
criteria = ["entropy", "gini"]
depths = [3, 5, 7, 10, 15, 20]#, 25, 30]
best_accuracy = 0
best_config = {}

#list for df
criteria_list = []
depths_list = []
accs_list = []
nodes_before_list = []
nodes_after_list = []


#  Initialize custom DecisionTreeClassifier with entropy or gini
for criterion in criteria:
    print(f"\n---- معیار {criterion} ----")
    accs = []
    for depth in depths:
        clf = DecisionTreeClassifier(min_sample_split=6, max_depth=depth, num_splits=2, criterion=criterion)
        clf.fit(X_train, y_train)
        nodes_before = clf.count_nodes()
        print(f"nodes before pruning:{nodes_before}")
        #  Perform post-pruning using validation data 
        clf.prune(X_val, y_val)
        nodes_after = clf.count_nodes()
        print(f"nodes after pruning:{nodes_after}")

        print("Structure of Tree") 
        clf.print_tree()

        y_pred = clf.predict(X_test)
        accuracy = np.mean(y_pred == y_test)
        print(f"عمق={depth} → دقت: {accuracy:.4f}")

    
        #  Extract and count features used in the tree 
        feature_list = clf.extract_features()
        feature_counts = Counter(feature_list)
        print("\n✨ Feature Importance (Top Features):")
        for feature_idx, count in feature_counts.most_common(10):
            print(f"Feature {feature_idx}: used {count} times")
        
        #confusion matrix and classification report
        print("\n✨ Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        print("\n✨ Classification Report:")
        print(classification_report(y_test, y_pred))

        #list save to df
        criteria_list.append(criterion)
        depths_list.append(depth)
        accs_list.append(accuracy)
        nodes_before_list.append(nodes_before)
        nodes_after_list.append(nodes_after)

        accs.append(accuracy)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_config = {"criterion": criterion, "max_depth": depth}
    plt.plot(depths, accs, marker='o', label=f"{criterion}")


print(f"\n🏆 بهترین نتیجه: دقت {best_accuracy:.4f} با معیار {best_config['criterion']} و عمق {best_config['max_depth']}")




#  Track accuracy for different max_depth values for train and validation
train_accs = []
val_accs = []

for depth in depths:
    clf = DecisionTreeClassifier(min_sample_split=2, max_depth=depth, num_splits=2, criterion='entropy')
    clf.fit(X_train, y_train)
    train_accs.append(clf.accuracy(y_train, clf.predict(X_train)))
    val_accs.append(clf.accuracy(y_val, clf.predict(X_val)))

#  Plot and save the accuracy comparison
plt.figure(figsize=(8,5))
plt.plot(depths, train_accs, marker='o', label='Train Accuracy')
plt.plot(depths, val_accs, marker='s', label='Validation Accuracy')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.title('Train vs Validation Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('train_vs_val_accuracy.png', dpi=300)
plt.show()


#save to dataframe
results_df = pd.DataFrame({
    'Criterion': criteria_list,
    'Max Depth': depths_list,
    'Accuracy': accs_list,
    'Nodes Before Prune': nodes_before_list,
    'Nodes After Prune': nodes_after_list
})

results_df.to_csv('tree_results_summary.csv', index=False)
print("✅ نتایج در tree_results_summary.csv ذخیره شد.")


#  Perform 5-Fold Cross Validation on sklearn DecisionTree for different discretization methods
print("\n🔹 اجرای Cross Validation برای هر روش گسسته‌سازی...")

clf_quartile = SklearnDT(criterion='entropy', max_depth=15, random_state=42)
scores_quartile = cross_val_score(clf_quartile, X_quartile, y, cv=5)

clf_equal_width = SklearnDT(criterion='entropy', max_depth=15, random_state=42)
scores_equal_width = cross_val_score(clf_equal_width, X_equal_width, y, cv=5)

clf_equal_frequency = SklearnDT(criterion='entropy', max_depth=15, random_state=42)
scores_equal_frequency = cross_val_score(clf_equal_frequency, X_equal_frequency, y, cv=5)

clf_adaptive = SklearnDT(criterion='entropy', max_depth=15, random_state=42)
scores_adaptive = cross_val_score(clf_adaptive, X_adaptive, y, cv=5)

print(f"\n📊 Quartile CV Scores: {scores_quartile}, Mean: {scores_quartile.mean():.4f}")
print(f"📊 Equal Width CV Scores: {scores_equal_width}, Mean: {scores_equal_width.mean():.4f}")
print(f"📊 Equal Frequency CV Scores: {scores_equal_frequency}, Mean: {scores_equal_frequency.mean():.4f}")
print(f"📊 Adaptive CV Scores: {scores_adaptive}, Mean: {scores_adaptive.mean():.4f}")


#  Paired T-Test and ANOVA to compare 
from scipy.stats import ttest_rel, f_oneway

t_stat, p_value = ttest_rel(scores_quartile, scores_equal_width)
print(f"\n🔹 T-test بین Quartile و Equal Width: t-stat={t_stat:.4f}, p-value={p_value:.4f}")

f_stat, p_value = f_oneway(scores_quartile, scores_equal_width, scores_equal_frequency, scores_adaptive)
print(f"🔹 ANOVA بین Quartile, Equal Width, Equel_frequency, Adaptive: f-stat={f_stat:.4f}, p-value={p_value:.4f}")


# Add a decision tree plot using the Iris dataset
iris = load_iris()
X_iris = iris.data
y_iris = iris.target



#  Decision Tree with Gini (default)
clf_gini = tree.DecisionTreeClassifier(criterion='gini', random_state=42)
clf_gini = clf_gini.fit(X_iris, y_iris)

fig_gini, ax_gini = plt.subplots(figsize=(12, 12))
tree.plot_tree(clf_gini, feature_names=iris.feature_names, class_names=iris.target_names,
               filled=True, rounded=True, ax=ax_gini)
plt.title('Decision Tree for Iris Dataset (Gini)', fontsize=14)
plt.savefig('iris_decision_tree_gini.png', dpi=300, bbox_inches='tight')
plt.show()

#  Decision Tree with Entropy
clf_entropy = tree.DecisionTreeClassifier(criterion='entropy', random_state=42)
clf_entropy = clf_entropy.fit(X_iris, y_iris)

fig_entropy, ax_entropy = plt.subplots(figsize=(12, 12))
tree.plot_tree(clf_entropy, feature_names=iris.feature_names, class_names=iris.target_names,
               filled=True, rounded=True, ax=ax_entropy)
plt.title('Decision Tree for Iris Dataset (Entropy)', fontsize=14)
plt.savefig('iris_decision_tree_entropy.png', dpi=300, bbox_inches='tight')
plt.show()