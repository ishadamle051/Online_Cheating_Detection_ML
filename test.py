import joblib
m = joblib.load("cheating_model.pkl")
s = joblib.load("scaler.pkl")
print("classes_:", getattr(m, "classes_", None))
print("n_features_in_:", getattr(s, "n_features_in_", None))
print("feature_names_in_:", getattr(s, "feature_names_in_", None))