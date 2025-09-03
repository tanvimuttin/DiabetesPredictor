import tkinter as tk
import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ------------------------------
# Load and preprocess dataset
# ------------------------------
diabetes_dataset = pd.read_csv("diabetes.csv")
X = diabetes_dataset.drop(columns='Outcome', axis=1)
Y = diabetes_dataset['Outcome']

scaler = StandardScaler()
scaler.fit(X)
standardized_data = scaler.transform(X)
X = standardized_data

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)


# ------------------------------
# Prediction Function
# ------------------------------
def make_prediction():
    input_data = (
        float(entry_pregnancies.get()),
        float(entry_glucose.get()),
        float(entry_bp.get()),
        float(entry_skin_thickness.get()),
        float(entry_insulin.get()),
        float(entry_bmi.get()),
        float(entry_dpf.get()),
        float(entry_age.get())
    )
    input_data_as_np_array = np.asarray(input_data)
    input_data_reshaped = input_data_as_np_array.reshape(1, -1)
    std_data = scaler.transform(input_data_reshaped)

    prediction = classifier.predict(std_data)
    if prediction[0] == 0:
        result = 'THE PERSON IS NOT DIABETIC'
        color = 'green'
    else:
        result = 'THE PERSON IS DIABETIC'
        color = 'red'

    # Create popup window with result
    top = tk.Toplevel(root)
    top.title("Prediction Result")
    top.geometry("400x200")

    label = tk.Label(top, text=result, fg=color, font=("Arial", 16, "bold"))
    label.pack(pady=40)


# ------------------------------
# Tkinter GUI
# ------------------------------
root = tk.Tk()
root.title("Diabetes Prediction")

# Labels
labels = [
    ("Number of Pregnancies:", 0),
    ("Glucose Level:", 1),
    ("Blood Pressure:", 2),
    ("Skin Thickness:", 3),
    ("Insulin Level:", 4),
    ("BMI:", 5),
    ("Diabetes Pedigree Function:", 6),
    ("Age:", 7)
]

for text, row in labels:
    label = tk.Label(root, text=text, relief="groove", width=25, anchor="e")
    label.grid(row=row, column=0, padx=10, pady=5)

# Entries
entries = [
    ("entry_pregnancies", 0),
    ("entry_glucose", 1),
    ("entry_bp", 2),
    ("entry_skin_thickness", 3),
    ("entry_insulin", 4),
    ("entry_bmi", 5),
    ("entry_dpf", 6),
    ("entry_age", 7)
]

for entry_name, row in entries:
    entry = tk.Entry(root, width=30, relief="sunken")
    entry.grid(row=row, column=1, padx=10, pady=5)
    globals()[entry_name] = entry  # store for later use

# Button
check_result_btn = tk.Button(root, text="Check Result", command=make_prediction, bg="lightblue")
check_result_btn.grid(row=8, columnspan=2, pady=20)

root.mainloop()
