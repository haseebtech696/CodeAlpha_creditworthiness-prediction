# -----------------------------
# Student Performance Predictor - Colorful Console Version
# -----------------------------
# Install colorama if not already installed:
# pip install colorama

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from colorama import Fore, Back, Style, init

# Initialize colorama
init(autoreset=True)

# -----------------------------
# Load dataset
# -----------------------------
print(Fore.CYAN + Style.BRIGHT + "\n--- Student Performance Predictor ---\n")

df = pd.read_csv("project1.csv")
print(Fore.YELLOW + "Initial data preview:")
print(df.head(5))

print(Fore.YELLOW + "\nMissing values per column:")
print(df.isnull().sum())

# -----------------------------
# Fill missing values
# -----------------------------
df.fillna(df.mean(), inplace=True)
print(Fore.GREEN + "\nAfter filling missing values:")
print(df.isnull().sum())

# -----------------------------
# Replace negative values with 0
# -----------------------------
for col in ["Hours_Studied", "Attendance_Percentage", "Final_Marks"]:
    df[col] = df[col].apply(lambda x: 0 if x < 0 else x)

print(Fore.GREEN + "\nData after replacing negative values:")
print(df.head(5))

# -----------------------------
# Detecting Outliers using IQR
# -----------------------------
# Attendance
q1_att = df["Attendance_Percentage"].quantile(0.25)
q3_att = df["Attendance_Percentage"].quantile(0.75)
iqr_att = q3_att - q1_att
min_att = q1_att - 1.5 * iqr_att
max_att = q3_att + 1.5 * iqr_att

# Final Marks
q1_marks = df["Final_Marks"].quantile(0.25)
q3_marks = df["Final_Marks"].quantile(0.75)
iqr_marks = q3_marks - q1_marks
min_marks = q1_marks - 1.5 * iqr_marks
max_marks = q3_marks + 1.5 * iqr_marks

# Filter out outliers
newdataset = df[
    (df["Attendance_Percentage"] > min_att) &
    (df["Attendance_Percentage"] < max_att) &
    (df["Final_Marks"] > min_marks) &
    (df["Final_Marks"] < max_marks)
    ]

print(Fore.MAGENTA + f"\nOriginal dataset size: {df.shape}")
print(Fore.MAGENTA + f"Dataset size after outlier removal: {newdataset.shape}")

# -----------------------------
# Visualizations
# -----------------------------
print(Fore.CYAN + "\nGenerating visualizations...")

# Hours vs Final Marks
sns.scatterplot(x=newdataset["Hours_Studied"], y=newdataset["Final_Marks"])
plt.xlabel("Hours Studied")
plt.ylabel("Final Marks")
plt.title("Hours Studied vs Final Marks")
plt.show()

# Attendance vs Final Marks
sns.scatterplot(x=newdataset["Attendance_Percentage"], y=newdataset["Final_Marks"])
plt.xlabel("Attendance Percentage")
plt.ylabel("Final Marks")
plt.title("Attendance vs Final Marks")
plt.show()

# Correlation Heatmap
corr = newdataset.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# Train Linear Regression Model
# -----------------------------
lr = LinearRegression()

X = newdataset[["Hours_Studied", "Attendance_Percentage"]]
y = newdataset["Final_Marks"]

lr.fit(X, y)

print(Fore.GREEN + "\nModel trained successfully!")
print(Fore.CYAN + f"Intercept: {lr.intercept_:.2f}")
print(Fore.CYAN + f"Coefficients (Hours, Attendance): {lr.coef_}")

# -----------------------------
# Predict on same dataset
# -----------------------------
y_pred = lr.predict(X)
print(Fore.YELLOW + "\nSample predictions vs actual (first 10 rows):")
for actual, pred in zip(y[:10], y_pred[:10]):
    print(Fore.WHITE + f"Actual: {Fore.GREEN}{actual}   Predicted: {Fore.BLUE}{pred:.2f}")

# -----------------------------
# Predict for new student (user input)
# -----------------------------
try:
    print(Fore.LIGHTMAGENTA_EX + "\n--- Predict for a New Student ---")

    # Loop for multiple predictions
    while True:
        hours = float(input(Fore.LIGHTCYAN_EX + "Enter hours studied by the student: "))
        attendance = float(input(Fore.LIGHTCYAN_EX + "Enter attendance percentage of the student: "))

        # Create DataFrame with proper column names
        new_student = pd.DataFrame([[hours, attendance]], columns=["Hours_Studied", "Attendance_Percentage"])

        # Predict
        predicted_marks = lr.predict(new_student)
        print(
            Fore.LIGHTGREEN_EX + f"\nPredicted Final Marks for student who studied {hours} hours and had {attendance}% attendance: {predicted_marks[0]:.2f}\n")

        # Ask user if they want to predict another student
        cont = input(Fore.LIGHTYELLOW_EX + "Do you want to predict another student? (y/n): ").strip().lower()
        if cont != 'y':
            print(Fore.CYAN + "\nThank you for using Student Performance Predictor! Goodbye!\n")
            break

except ValueError:
    print(Fore.RED + "Invalid input! Please enter numeric values for hours and attendance.")
