import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import shap
from lime.lime_tabular import LimeTabularExplainer
def load_data(filename):
    data = np.genfromtxt(filename, delimiter=',', skip_header=1)
    data = data[~np.isnan(data).any(axis=1)]
    return data[:, :-1], data[:, -1]

X, y = load_data(r"C:\Users\chevu\Downloads\ML_FINAL_PROJECT\combined_eeg_dataset.csv")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(Xtr, ytr)
explainer_lime = LimeTabularExplainer(
    training_data=Xtr,
    mode='classification'
)

exp = explainer_lime.explain_instance(
    Xte[0],
    model.predict_proba
)

print("\nLIME Explanation:")
print(exp.as_list())
explainer_shap = shap.TreeExplainer(model)
shap_values = explainer_shap.shap_values(Xtr)

print("\nGenerating SHAP summary plot...")
shap.summary_plot(shap_values, Xtr)