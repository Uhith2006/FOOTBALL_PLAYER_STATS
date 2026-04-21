# ================================
# FOOTBALL PLAYER PERFORMANCE ANALYSIS (FINAL ML + GRAPHS)
# ================================

import pandas as pd
import numpy as np
from flask import Flask, render_template_string, request
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# ================================
# LOAD DATA
# ================================
df = pd.read_csv("players.csv")

# ================================
# FEATURE ENGINEERING
# ================================

df['pace'] = (df['acceleration'] + df['sprint_speed']) / 2

df['shooting'] = (
    df['finishing'] + df['shot_power'] + df['long_shots'] + df['volleys'] + df['penalties']
) / 5

df['passing'] = (
    df['short_passing'] + df['long_passing'] + df['vision'] + df['crossing']
) / 4

df['dribbling_skill'] = (
    df['dribbling'] + df['agility'] + df['balance'] + df['ball_control']
) / 4

df['defending'] = (
    df['interceptions'] + df['standing_tackle'] + df['sliding_tackle'] + df['marking']
) / 4

df['physical'] = (
    df['strength'] + df['stamina'] + df['jumping'] + df['aggression']
) / 4

features = ['age','pace','shooting','passing','dribbling_skill','defending','physical']

df = df.dropna(subset=features + ['overall_rating','positions'])

# ================================
# RATING MODEL
# ================================
X = df[features]
y = df['overall_rating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)
reg_acc = reg_model.score(X_test, y_test)

# ================================
# POSITION MODEL (ML)
# ================================

def simplify_position(pos):
    pos = str(pos)
    if any(p in pos for p in ['ST','CF','LW','RW']):
        return 'Forward'
    elif any(p in pos for p in ['CB','LB','RB']):
        return 'Defender'
    elif any(p in pos for p in ['CM','CAM','CDM','LM','RM']):
        return 'Midfielder'
    else:
        return 'Other'


df['main_position'] = df['positions'].apply(simplify_position)

le = LabelEncoder()
df['pos_encoded'] = le.fit_transform(df['main_position'])

X_pos = df[features]
y_pos = df['pos_encoded']

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_pos, y_pos, test_size=0.2, random_state=42)

pos_model = RandomForestClassifier(n_estimators=100, random_state=42)
pos_model.fit(X_train_p, y_train_p)
pos_acc = pos_model.score(X_test_p, y_test_p)

# ================================
# PCA
# ================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=3)
pca.fit(X_scaled)

# ================================
# HYPOTHESIS TESTING (NEW ADDITION)
# ================================

from scipy.stats import pearsonr

# Example: Does passing affect overall rating?
corr_coef, p_value = pearsonr(df['passing'], df['overall_rating'])

if p_value < 0.05:
    hypothesis_result = "Reject H0 (Passing influences rating)"
else:
    hypothesis_result = "Fail to Reject H0 (No strong evidence)"

# ================================
# STATISTICS
# ================================
mean_rating = np.mean(y)
std_rating = np.std(y)
prob_above_85 = 1 - stats.norm.cdf(85, mean_rating, std_rating)

sample = y.sample(100)
conf_int = stats.t.interval(0.95, len(sample)-1, loc=np.mean(sample), scale=stats.sem(sample))

# ================================
# GRAPHS (SAVE IMAGES)
# ================================

# Distribution plot
plt.figure()
sns.histplot(y, kde=True)
plt.title("Rating Distribution")
plt.savefig("static/dist.png")
plt.close()

# Correlation heatmap
plt.figure()
sns.heatmap(df[features + ['overall_rating']].corr(), annot=True)
plt.title("Correlation Matrix")
plt.savefig("static/corr.png")
plt.close()

# ================================
# ADVANCED GRAPHS (NEW ADDITION)
# ================================

# Feature Importance (Regression Coefficients)
plt.figure()
importance = reg_model.coef_
plt.bar(features, importance)
plt.title("Feature Importance (Regression)")
plt.xticks(rotation=45)
plt.savefig("static/importance.png")
plt.close()

# Actual vs Predicted
y_pred = reg_model.predict(X_test)

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs Predicted")
plt.savefig("static/pred_vs_actual.png")
plt.close()

# PCA Visualization
pca_data = pca.transform(X_scaled)

plt.figure()
plt.scatter(pca_data[:,0], pca_data[:,1])
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Visualization")
plt.savefig("static/pca.png")
plt.close()

# Position Distribution
plt.figure()
df['main_position'].value_counts().plot(kind='bar')
plt.title("Position Distribution")
plt.savefig("static/position.png")
plt.close()

# Shooting vs Rating
plt.figure()
plt.scatter(df['shooting'], df['overall_rating'])
plt.xlabel("Shooting")
plt.ylabel("Overall Rating")
plt.title("Shooting vs Rating")
plt.savefig("static/shooting.png")
plt.close()

# ================================
# LINE GRAPH (NEW ADDITION)
# ================================

# Sort data for smooth line
sorted_df = df.sort_values(by='shooting')

plt.figure()
plt.plot(sorted_df['shooting'], sorted_df['overall_rating'])
plt.xlabel("Shooting")
plt.ylabel("Overall Rating")
plt.title("Shooting vs Rating (Line Graph)")
plt.savefig("static/line_shooting.png")
plt.close()

# ================================
# FUNCTIONS
# ================================

def predict_position_ml(values):
    pred = pos_model.predict([values])[0]
    return le.inverse_transform([pred])[0]

# ================================
# FLASK APP
# ================================
app = Flask(__name__)

HTML = """
<html>
<head>
<title>Football AI</title>
<style>
body {font-family: Arial; background:#0f172a; color:white; text-align:center;}
.card {background:#1e293b; padding:20px; margin:20px; border-radius:10px;}
input {padding:10px; margin:5px;}
button {padding:10px; background:green; color:white;}
img {width:400px;}
</style>
</head>
<body>

<h1>⚽ Football AI Analyzer</h1>

<div class="card">
<h2>📊 Stats</h2>
<p>Mean: {{mean}}</p>
<p>Std: {{std}}</p>
<p>Prob >85: {{prob}}</p>
<p>CI: {{ci}}</p>
</div>

<div class="card">
<h2>🤖 Model Accuracy</h2>
<p>Rating Model: {{reg_acc}}</p>
<p>Position Model: {{pos_acc}}</p>
</div>

<div class="card">
<h2>📘 How Rating Works</h2>
<p>The model combines Pace, Shooting, Passing, Dribbling, Defending, and Physical to predict overall rating.</p>

<h3>⚡ Example 1 (Forward)</h3>
<p>Age: 28 | Pace: 90 | Shooting: 92 | Passing: 80 | Dribbling: 88 | Defending: 40 | Physical: 85</p>
<p><b>Expected: High Rating (~90+) & Position: Forward</b></p>

<h3>🛡️ Example 2 (Defender)</h3>
<p>Age: 30 | Pace: 70 | Shooting: 50 | Passing: 65 | Dribbling: 60 | Defending: 90 | Physical: 88</p>
<p><b>Expected: Good Rating (~85) & Position: Defender</b></p>

<h3>🎯 Example 3 (Midfielder)</h3>
<p>Age: 24 | Pace: 80 | Shooting: 78 | Passing: 88 | Dribbling: 90 | Defending: 65 | Physical: 75</p>
<p><b>Expected: Balanced Rating (~87) & Position: Midfielder</b></p>
</div>

<div class="card">
<h2>📈 Graphs</h2>
<img src="/static/dist.png">
<img src="/static/corr.png">
</div>

<div class="card">
<h2>🎯 Predict</h2>
<form method="post">
<input name="age" placeholder="Age" required>
<input name="pace" placeholder="Pace" required>
<input name="shooting" placeholder="Shooting" required>
<input name="passing" placeholder="Passing" required>
<input name="dribbling_skill" placeholder="Dribbling" required>
<input name="defending" placeholder="Defending" required>
<input name="physical" placeholder="Physical" required>
<br>
<button type="submit">Predict</button>
</form>

{% if prediction %}
<h3>Rating: {{prediction}}</h3>
<h3>Position: {{position}}</h3>
{% endif %}
</div>

<div class="card">
<h2>📘 Mathematical Concepts Explained</h2>

<h3>📊 Probability & Distribution</h3>
<p><b>Concept:</b> Normal Distribution</p>
<p><b>Use:</b> To calculate probability of player ratings</p>
<p><b>Output:</b> Probability of rating > 85 = {{prob}}</p>

<h3>📈 Regression</h3>
<p><b>Concept:</b> Linear Regression</p>
<p><b>Use:</b> Predict overall rating from player skills</p>
<p><b>Output:</b> Predicted Rating based on inputs</p>

<h3>📊 Correlation</h3>
<p><b>Concept:</b> Correlation Matrix</p>
<p><b>Use:</b> Understand relationship between features</p>
<p><b>Output:</b> Heatmap showing feature importance</p>

<h3>📦 Sampling & Confidence Interval</h3>
<p><b>Concept:</b> Sampling Distribution</p>
<p><b>Use:</b> Estimate population mean rating</p>
<p><b>Output:</b> Confidence Interval = {{ci}}</p>

<h3>🧪 Hypothesis Testing</h3>
<p><b>Concept:</b> Hypothesis Testing</p>
<p><b>Use:</b> Check if Passing skill affects overall rating</p>
<p><b>H₀:</b> Passing does NOT influence rating</p>
<p><b>H₁:</b> Passing DOES influence rating</p>
<p><b>p-value:</b> {{p_value}}</p>
<p><b>Decision:</b> {{hypothesis_result}}</p>

<h3>🧠 PCA</h3>
<p><b>Concept:</b> Principal Component Analysis</p>
<p><b>Use:</b> Reduce dimensions and find key skill factors</p>
<p><b>Output:</b> Component Importance = {{pca1}}, {{pca2}}, {{pca3}}</p>

<h3>🤖 Machine Learning</h3>
<p><b>Concept:</b> Regression + Classification</p>
<p><b>Use:</b> Predict rating & position</p>
<p><b>Output:</b> Rating + Position prediction</p>

</div>

</body>
</html>
"""

@app.route('/', methods=['GET','POST'])
def home():
    prediction = None
    position = None

    if request.method == 'POST':
        values = [float(request.form[f]) for f in features]
        prediction = round(reg_model.predict([values])[0],2)
        position = predict_position_ml(values)

    return render_template_string(
        HTML,
        mean=round(mean_rating,2),
        std=round(std_rating,2),
        prob=round(prob_above_85,4),
        ci=f"({round(conf_int[0],2)}, {round(conf_int[1],2)})",
        prediction=prediction,
        position=position,
        reg_acc=round(reg_acc,2),
        pos_acc=round(pos_acc,2),
        p_value=round(p_value,5),
        hypothesis_result=hypothesis_result
    )

# ================================
# RUN
# ================================

if __name__ == '__main__':
    app.run(debug=True)
