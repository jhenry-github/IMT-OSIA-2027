# Lab 1: Linear regression from first principles to a tested model

**Scheduled lab slot:** 75 minutes. The section estimates total 90 minutes; continue during study time if needed.

**Dataset:** `unconv_MV_v5.csv`

**Deliverable:** one executed Jupyter notebook containing the requested code, figures, answers, and exported model files

## Learning objectives

By the end of this lab, you will be able to:

- inspect a regression dataset and identify its inputs and target;
- implement linear regression with gradient descent;
- explain how feature scaling and the learning rate affect optimization;
- train and evaluate a model with scikit-learn;
- use validation data to select a second feature without using the test set;
- export a model together with the information required to use it correctly.

The dataset is synthetic and represents unconventional gas-production measurements. Its [data dictionary and provenance](https://geostatsguy.github.io/MachineLearningDemos_Book/MachineLearning_datasets.html#dataset-unconventional-multivariate-v5) are published with the original dataset. In this lab:

- `Por` is effective porosity, stored on the dataset's 0 to 30 scale;
- `Prod` is gas production per day, in MCFPD;
- `Perm`, `AI`, `Brittle`, `TOC`, and `VR` are possible additional predictors.

The goal is to predict `Prod`. The model is a learning exercise, not a production model for a real well.

## Before the lab: prepare the environment

Run these commands in a terminal. On Ubuntu, install the virtual-environment package first if it is missing:

```shell
sudo apt install python3-venv
```

From a directory where you want to keep the course environment, run:

```shell
python3 -m venv imt-aiml
source imt-aiml/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyterlab numpy pandas matplotlib scikit-learn joblib
python -m jupyter lab
```

On Windows PowerShell, activate the environment with:

```powershell
.\imt-aiml\Scripts\Activate.ps1
```

If a package is missing from the active Jupyter kernel, install it from a notebook cell with `%pip`, for example:

```python
%pip install numpy
```

Create a Python notebook for this lab. Use **Shift + Enter** to execute a cell and move to the next one. Use Markdown cells to record your answers and decisions.

## 1. Reproduce the environment and load the data, 10 minutes

Start with a cell that records the library versions used for the experiment:

```python
from pathlib import Path
import json
import sys

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("scikit-learn:", sklearn.__version__)
```

Keep `unconv_MV_v5.csv` either beside the notebook or in a `TPs` directory below the directory where Jupyter was started. This cell supports both locations:

```python
candidates = [
    Path("unconv_MV_v5.csv"),
    Path("TPs/unconv_MV_v5.csv"),
]

data_path = next((path for path in candidates if path.exists()), None)
if data_path is None:
    raise FileNotFoundError(
        "Place unconv_MV_v5.csv beside this notebook or in the TPs directory."
    )

df = pd.read_csv(data_path)
print("Loaded:", data_path.resolve())
print("Shape:", df.shape)
df.head()
```

Inspect the schema, missing values, and summary statistics:

```python
df.info()
display(df.isna().sum().rename("missing_values"))
display(df.describe().round(2))
```

Create the first view of the prediction problem:

```python
plt.figure(figsize=(8, 5))
plt.scatter(df["Por"], df["Prod"], alpha=0.7)
plt.title("Gas production tends to increase with porosity")
plt.xlabel("Effective porosity, Por (dataset scale)")
plt.ylabel("Gas production, Prod (MCFPD)")
plt.grid(alpha=0.2)
plt.show()
```

In a Markdown cell, answer:

1. Does a straight line look like a reasonable first model?
2. What variation in `Prod` would the line fail to explain?
3. Are there missing values that require treatment?

## 2. Create train, validation, and test sets, 10 minutes

The training set is used to fit parameters. The validation set is used for model and feature choices. The test set is reserved for one final evaluation.

```python
from sklearn.model_selection import train_test_split

train_df, remaining_df = train_test_split(
    df,
    test_size=0.40,
    random_state=42,
)

validation_df, test_df = train_test_split(
    remaining_df,
    test_size=0.50,
    random_state=42,
)

print("Training rows:", len(train_df))
print("Validation rows:", len(validation_df))
print("Test rows:", len(test_df))
```

Expected proportions are 60% training, 20% validation, and 20% test. Do not inspect test performance until Section 6.

## 3. Implement gradient descent, 25 minutes

For one input feature, linear regression predicts:

$$
\hat{y} = \theta_0 + \theta_1 x
$$

We will minimize mean squared error:

$$
J(\theta_0, \theta_1) = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

Its gradients are:

$$
\frac{\partial J}{\partial \theta_0}=2\,\mathrm{mean}(\hat{y}-y)
$$

$$
\frac{\partial J}{\partial \theta_1}=2\,\mathrm{mean}((\hat{y}-y)x)
$$

### 3.1 Scale the input using training data

`Por` and `Prod` have very different numerical scales. Standardizing `Por` gives gradient descent a more useful learning-rate range. Compute the mean and standard deviation from the training set only:

```python
x_train = train_df["Por"].to_numpy(dtype=float)
y_train = train_df["Prod"].to_numpy(dtype=float)

x_mean = x_train.mean()
x_std = x_train.std()
x_train_scaled = (x_train - x_mean) / x_std

print("Training mean for Por:", x_mean)
print("Training standard deviation for Por:", x_std)
```

### 3.2 Write the optimizer

Complete the two update lines marked `TODO`, then execute the function.

```python
def fit_gradient_descent(x, y, learning_rate=0.05, iterations=300):
    theta0 = 0.0
    theta1 = 0.0
    history = []

    for _ in range(iterations):
        prediction = theta0 + theta1 * x
        error = prediction - y

        gradient0 = 2 * np.mean(error)
        gradient1 = 2 * np.mean(error * x)

        # TODO: update theta0 using gradient0 and learning_rate
        # TODO: update theta1 using gradient1 and learning_rate

        updated_prediction = theta0 + theta1 * x
        history.append(np.mean((updated_prediction - y) ** 2))

    return theta0, theta1, np.asarray(history)
```

If you need a hint, each update has the form:

```python
parameter = parameter - learning_rate * gradient
```

Fit the model and visualize convergence:

```python
theta0_scaled, theta1_scaled, loss_history = fit_gradient_descent(
    x_train_scaled,
    y_train,
    learning_rate=0.05,
    iterations=300,
)

plt.figure(figsize=(8, 4))
plt.semilogy(loss_history)
plt.title("Gradient descent convergence")
plt.xlabel("Iteration")
plt.ylabel("Training MSE, logarithmic scale")
plt.grid(alpha=0.2)
plt.show()
```

Convert the parameters back to the original `Por` units:

```python
slope = theta1_scaled / x_std
intercept = theta0_scaled - theta1_scaled * x_mean / x_std

print(f"Prod = {intercept:.2f} + {slope:.2f} × Por")
```

Plot the line over the training data:

```python
x_line = np.linspace(train_df["Por"].min(), train_df["Por"].max(), 100)
y_line = intercept + slope * x_line

plt.figure(figsize=(8, 5))
plt.scatter(train_df["Por"], train_df["Prod"], alpha=0.65, label="Training data")
plt.plot(x_line, y_line, color="tab:red", linewidth=2.5, label="Manual model")
plt.title("Manual linear regression model")
plt.xlabel("Effective porosity, Por (dataset scale)")
plt.ylabel("Gas production, Prod (MCFPD)")
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```

### 3.3 Explore the learning rate

Compare three learning rates. Reuse the same scaled training data so that only the learning rate changes.

```python
plt.figure(figsize=(8, 5))

for learning_rate in [0.005, 0.05, 1.05]:
    _, _, history = fit_gradient_descent(
        x_train_scaled,
        y_train,
        learning_rate=learning_rate,
        iterations=60,
    )
    plt.semilogy(history, label=f"learning rate = {learning_rate}")

plt.title("The learning rate controls convergence")
plt.xlabel("Iteration")
plt.ylabel("Training MSE, logarithmic scale")
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```

In a Markdown cell, explain which learning rate is slow, which converges well, and which is unstable. Refer to evidence in the curves.

## 4. Evaluate the manual model, 10 minutes

Use RMSE to express a typical error in the target unit and $R^2$ to measure improvement over a constant prediction.

```python
from sklearn.metrics import mean_squared_error, r2_score

def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }
```

Evaluate the manual model on the validation set and compare it with a baseline that always predicts the training-set mean:

```python
x_validation_scaled = (
    validation_df["Por"].to_numpy(dtype=float) - x_mean
) / x_std
y_validation = validation_df["Prod"].to_numpy(dtype=float)

manual_validation_prediction = (
    theta0_scaled + theta1_scaled * x_validation_scaled
)
baseline_validation_prediction = np.full(
    shape=len(validation_df),
    fill_value=y_train.mean(),
)

comparison = pd.DataFrame(
    {
        "Baseline": regression_metrics(
            y_validation,
            baseline_validation_prediction,
        ),
        "Manual gradient descent": regression_metrics(
            y_validation,
            manual_validation_prediction,
        ),
    }
).T

comparison.round(2)
```

In a Markdown cell, explain whether the learned model improves meaningfully over the baseline.

## 5. Train with scikit-learn and select a second feature, 20 minutes

### 5.1 Fit the one-feature model

`LinearRegression` computes an ordinary least-squares solution. It does not ask you to choose a learning rate or number of iterations.

```python
from sklearn.linear_model import LinearRegression

single_feature_model = LinearRegression()
single_feature_model.fit(train_df[["Por"]], train_df["Prod"])

sklearn_validation_prediction = single_feature_model.predict(
    validation_df[["Por"]]
)

print("Intercept:", single_feature_model.intercept_)
print("Por coefficient:", single_feature_model.coef_[0])
display(
    pd.DataFrame(
        {
            "Manual gradient descent": regression_metrics(
                y_validation,
                manual_validation_prediction,
            ),
            "scikit-learn OLS": regression_metrics(
                y_validation,
                sklearn_validation_prediction,
            ),
        }
    ).T.round(2)
)
```

The coefficients and validation metrics should be close. If they are not, inspect the gradient-descent updates and confirm that validation inputs use the training mean and standard deviation.

### 5.2 Select a second feature with validation data

Test each candidate as the second feature beside `Por`. Choose the model with the lowest validation RMSE.

```python
candidate_features = ["Perm", "AI", "Brittle", "TOC", "VR"]
selection_results = []

for candidate in candidate_features:
    features = ["Por", candidate]
    candidate_model = LinearRegression()
    candidate_model.fit(train_df[features], train_df["Prod"])
    validation_prediction = candidate_model.predict(validation_df[features])
    metrics = regression_metrics(validation_df["Prod"], validation_prediction)

    selection_results.append(
        {
            "second_feature": candidate,
            "validation_RMSE": metrics["RMSE"],
            "validation_R2": metrics["R2"],
        }
    )

selection_table = (
    pd.DataFrame(selection_results)
    .sort_values("validation_RMSE")
    .reset_index(drop=True)
)

display(selection_table.round(3))
best_second_feature = selection_table.loc[0, "second_feature"]
selected_features = ["Por", best_second_feature]
print("Selected features:", selected_features)
```

In a Markdown cell, record:

1. the selected second feature;
2. its validation RMSE;
3. the one-feature model's validation RMSE;
4. whether the improvement is large enough to justify another input at inference time.

## 6. Refit and evaluate once on the test set, 10 minutes

After selecting the features, combine the training and validation rows, refit the model, and use the test set once.

```python
development_df = pd.concat([train_df, validation_df])

final_model = LinearRegression()
final_model.fit(
    development_df[selected_features],
    development_df["Prod"],
)

test_prediction = final_model.predict(test_df[selected_features])
test_metrics = regression_metrics(test_df["Prod"], test_prediction)

pd.Series(test_metrics, name="final_test").round(3)
```

Plot predicted against observed values. Predictions from a perfect model would lie on the diagonal.

```python
observed = test_df["Prod"].to_numpy()
lower = min(observed.min(), test_prediction.min())
upper = max(observed.max(), test_prediction.max())

plt.figure(figsize=(6, 6))
plt.scatter(observed, test_prediction, alpha=0.75)
plt.plot([lower, upper], [lower, upper], color="tab:red", linestyle="--")
plt.title("Final test: predicted and observed production")
plt.xlabel("Observed Prod (MCFPD)")
plt.ylabel("Predicted Prod (MCFPD)")
plt.grid(alpha=0.2)
plt.show()
```

In a Markdown cell, report the final test RMSE and $R^2$. Describe any pattern you see in the residual errors.

## 7. Export the model and its AI contract, 5 minutes

A model file alone does not tell another program which inputs it expects, in what order, or in which units. Export the fitted estimator with an explicit feature list:

```python
artifact = {
    "model": final_model,
    "features": selected_features,
    "target": "Prod",
    "sklearn_version": sklearn.__version__,
}

joblib.dump(artifact, "lab1_linear_model.joblib")
```

Create a small contract that documents the inference interface:

```python
contract = {
    "model_file": "lab1_linear_model.joblib",
    "model_type": "scikit-learn LinearRegression",
    "features_in_order": selected_features,
    "feature_units": {
        "Por": "dataset porosity scale",
        "Perm": "mD",
        "AI": "kg/(m^2*s) x 10^3",
        "Brittle": "unitless index",
        "TOC": "%",
        "VR": "%",
    },
    "target": "Prod",
    "target_unit": "MCFPD",
    "preprocessing": "No runtime scaling. Supply raw values in the documented order.",
    "training_library": f"scikit-learn {sklearn.__version__}",
}

with open("lab1_model_contract.json", "w", encoding="utf-8") as file:
    json.dump(contract, file, indent=2)
```

Reload the artifact and verify that it reproduces a known prediction:

```python
loaded_artifact = joblib.load("lab1_linear_model.joblib")
loaded_model = loaded_artifact["model"]
loaded_features = loaded_artifact["features"]

golden_input = test_df.iloc[[0]][loaded_features]
expected_prediction = final_model.predict(golden_input)
loaded_prediction = loaded_model.predict(golden_input)

np.testing.assert_allclose(loaded_prediction, expected_prediction)
print("Reloaded model prediction:", loaded_prediction[0])
print("Export verification passed.")
```

Only load `joblib` or pickle-based model files from trusted sources. Keep the environment and library-version information with the artifact.

## LLM verification record

You may use an LLM to explain an error, propose a check, or help interpret a result. For at least one interaction, add a Markdown cell with this table:

| Item | Your record |
| --- | --- |
| Suggestion received | What did the LLM propose? |
| Test performed | What code, documentation, or experiment did you use to check it? |
| Evidence | What result supported or contradicted the suggestion? |
| Decision | What did you keep, change, or reject? |

If you did not use an LLM, state that explicitly instead of inventing an interaction.

## Submission checklist

Your submitted notebook should contain:

- [ ] environment versions and a reproducible dataset path;
- [ ] initial data checks and the porosity-versus-production plot;
- [ ] completed gradient-descent updates and a convergence plot;
- [ ] a learning-rate comparison with your interpretation;
- [ ] validation metrics for the baseline, manual model, and scikit-learn model;
- [ ] a validation-based second-feature decision;
- [ ] one final test evaluation and predicted-versus-observed plot;
- [ ] `lab1_linear_model.joblib` and `lab1_model_contract.json`;
- [ ] verification that the reloaded model reproduces a known prediction;
- [ ] the LLM verification record or a statement that no LLM was used.
