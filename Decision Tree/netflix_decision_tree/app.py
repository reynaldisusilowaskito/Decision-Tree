from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# ==========================
#  DATA & MODEL TRAINING
# ==========================
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "data", "netflix_titles.csv")

df = pd.read_csv(data_path)

# Ambil kolom yang dibutuhkan
df = df[['type', 'release_year', 'duration', 'rating']].dropna()

# Ubah duration jadi angka
def convert_duration(val):
    num = ''.join([c for c in val if c.isdigit()])
    return int(num) if num else 0

df['duration_num'] = df['duration'].apply(convert_duration)

# One-hot encode kolom type
df = pd.get_dummies(df, columns=['type'], drop_first=True)

X = df[['release_year', 'duration_num', 'type_TV Show']]
y = df['rating']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# Simpan visualisasi pohon
plt.figure(figsize=(18,8))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True,
    rounded=True
)
static_dir = os.path.join(base_dir, "static")
os.makedirs(static_dir, exist_ok=True)
tree_img = os.path.join(static_dir, "tree_plot.png")
plt.savefig(tree_img, dpi=150, bbox_inches="tight")
plt.close()

# ==========================
#  ROUTES
# ==========================
@app.route('/')
def index():
    sample_data = df.head(10).to_html(classes="table table-striped", index=False)
    return render_template(
        'index.html',
        accuracy=round(accuracy*100, 2),
        table=sample_data,
        tree_img='tree_plot.png'
    )

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        release_year = int(request.form['release_year'])
        duration = int(request.form['duration_num'])
        is_tvshow = 1 if request.form['type'] == 'TV Show' else 0

        user_df = pd.DataFrame([{
            'release_year': release_year,
            'duration_num': duration,
            'type_TV Show': is_tvshow
        }])
        prediction = model.predict(user_df)[0]

    return render_template('predict.html', prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
