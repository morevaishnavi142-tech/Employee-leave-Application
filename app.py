import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
with open(Path(__file__).parent / "knn.pkl", "rb") as f:
    model = pickle.load(f)

# The original knn.pkl also asks for LeaveOrNot (the answer itself).
# If that file is loaded, rebuild the model from its stored data without it.
if "LeaveOrNot" in getattr(model, "feature_names_in_", []):
    names = list(model.feature_names_in_)
    keep = [n for n in names if n != "LeaveOrNot"]
    X = pd.DataFrame(model._fit_X, columns=names)[keep]
    y = model.classes_[model._y]
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(7)).fit(X, y)

# name: (label, options as {value: text}) or (label, (min, max))
FIELDS = {
    "Education": ("Education", {0: "Bachelors", 1: "Masters", 2: "PhD"}),
    "JoiningYear": ("Joining year", (2012, 2018)),
    "City": ("City", {0: "Bangalore", 1: "New Delhi", 2: "Pune"}),
    "PaymentTier": ("Payment tier", {1: "Tier 1", 2: "Tier 2", 3: "Tier 3"}),
    "Age": ("Age", (22, 41)),
    "Gender": ("Gender", {0: "Female", 1: "Male"}),
    "EverBenched": ("Ever benched", {0: "No", 1: "Yes"}),
    "ExperienceInCurrentDomain": ("Years in current domain", (0, 7)),
}

PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Employee attrition predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Manrope,system-ui,sans-serif;background:#eef4f3;color:#12302f}
header{background:#0f4c4a;color:#fff;padding:48px 20px 96px}
header div,main{max-width:760px;margin:auto}
h1{margin:0 0 8px;font-size:clamp(1.8rem,5vw,2.6rem);font-weight:800}
header p{margin:0;color:#bfe0dc}
main{margin-top:-60px;padding:0 16px 40px}
form,.result{background:#fff;border-radius:14px;padding:28px;box-shadow:0 12px 32px #0f4c4a22}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}
label{font-weight:600;font-size:.9rem}
input,select{display:block;width:100%;margin-top:6px;padding:11px;font:inherit;border:1.5px solid #c5d9d7;border-radius:8px;background:#fff;color:inherit}
input:focus,select:focus,button:focus-visible{outline:3px solid #f4a63b;outline-offset:1px}
button{grid-column:1/-1;padding:14px;border:0;border-radius:8px;background:#f4a63b;color:#2b1a00;font:800 1rem Manrope,sans-serif;cursor:pointer}
button:hover{background:#e8941f}
.result{margin-bottom:20px;border-left:10px solid #2e9e6b}
.result.leave{border-color:#d64550}
.result h2{margin:0 0 6px}
</style></head><body>
<header><div><h1>Employee attrition predictor</h1><p>Enter an employee's details to estimate whether they are likely to leave.</p></div></header>
<main>
{% if error %}<div class="result leave">{{ error }}</div>{% endif %}
{% if prob is not none %}
<div class="result {{ 'leave' if leaves }}">
<h2>{{ 'Likely to leave' if leaves else 'Likely to stay' }}</h2>
{{ prob }}% of the most similar employees left.
</div>
{% endif %}
<form method="post">
{% for name, (label, spec) in fields.items() %}
<label>{{ label }}
{% if spec is mapping %}
<select name="{{ name }}">{% for v, t in spec.items() %}<option value="{{ v }}" {{ 'selected' if form.get(name) == v|string }}>{{ t }}</option>{% endfor %}</select>
{% else %}
<input type="number" name="{{ name }}" min="{{ spec[0] }}" max="{{ spec[1] }}" value="{{ form.get(name, '') }}" placeholder="{{ spec[0] }} to {{ spec[1] }}" required>
{% endif %}
</label>
{% endfor %}
<button>Predict</button>
</form></main></body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    prob = error = None
    leaves = False
    if request.method == "POST":
        try:
            row = {}
            for name, (label, spec) in FIELDS.items():
                value = int(request.form[name])
                ok = value in spec if isinstance(spec, dict) else spec[0] <= value <= spec[1]
                if not ok:
                    raise ValueError
                row[name] = value
        except (KeyError, ValueError):
            error = "Check that every field is filled in and within its range."
        else:
            data = pd.DataFrame([row])
            leaves = model.predict(data)[0] == 1
            prob = round(model.predict_proba(data)[0][1] * 100)
    return render_template_string(PAGE, fields=FIELDS, form=request.form,
                                  prob=prob, leaves=leaves, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))