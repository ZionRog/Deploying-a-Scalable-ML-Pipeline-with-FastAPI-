# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model is a binary classifier built with scikit-learn (version 1.5.1) that
predicts whether an individual's annual income exceeds $50,000 based on
demographic and employment attributes from U.S. Census data. The underlying
estimator is a `RandomForestClassifier` trained with 100 trees and a fixed
random state of 42 for reproducibility. The model was developed by the project
author as part of the "Deploying a Scalable ML Pipeline with FastAPI" project.

Categorical features are encoded with a one-hot encoder
(`OneHotEncoder(handle_unknown="ignore")`) and the target column is transformed
with a `LabelBinarizer`. Both the trained model and the fitted encoder are
serialized as pickle files (`model/model.pkl` and `model/encoder.pkl`) so they
can be reloaded for inference by the FastAPI application.

## Intended Use

The model is intended for educational and demonstration purposes, specifically
to illustrate how a machine learning pipeline can be trained, evaluated on data
slices, and deployed behind a REST API. Given a record describing a person's
work class, education, marital status, occupation, relationship, race, sex,
native country, age, capital gain/loss, and hours worked per week, the API
returns a predicted income category of either `>50K` or `<=50K`. It is not
intended to be used for real-world decisions about individuals, such as lending,
hiring, or eligibility determinations.

## Training Data

The data comes from the publicly available 1994 U.S. Census Bureau "Adult" data
set (https://archive.ics.uci.edu/dataset/20/census+income). The provided
`census.csv` file contains 32,561 rows and 15 columns, including eight
categorical features, six continuous features, and the binary `salary` label.
The data was split using a stratified 80/20 train-test split on the `salary`
label, leaving roughly 26,048 records for training. The training portion was
processed with `process_data` in training mode to fit the one-hot encoder and
label binarizer.

## Evaluation Data

The held-out 20% test split (roughly 6,513 records) was used for evaluation.
This split was processed with the same `process_data` function in inference
mode, reusing the encoder and label binarizer that were fit on the training
data so that the evaluation features are encoded consistently with training.

## Metrics

The model is evaluated using precision, recall, and F1 score (F-beta with
beta = 1), computed with scikit-learn. On the held-out test set the model
achieved the following overall performance:

- **Precision: 0.7353**
- **Recall: 0.6378**
- **F1: 0.6831**

In addition to overall performance, the pipeline computes these metrics on
slices of the data by holding each categorical feature fixed at every one of its
unique values. The full slice-by-slice results are written to
`slice_output.txt`. Performance varies across slices; for example, smaller or
less common categories (such as the `Never-worked` work class) can show extreme
values simply because they contain very few records, while large categories such
as `Private` track closely with the overall metrics.

## Ethical Considerations

The data set contains sensitive demographic attributes including race, sex, and
native country, and the historical 1994 Census data reflects social and economic
biases of that period. Because the model learns from this data, its predictions
may encode and reproduce those biases, and per-slice evaluation shows that
performance is not uniform across demographic groups. The model should therefore
not be used to make consequential decisions about real individuals. Reviewing
the slice metrics is important for understanding where the model performs worse
for particular subpopulations.

## Caveats and Recommendations

The model is trained on data that is now several decades old and does not reflect
current income distributions or economic conditions, so it should not be treated
as accurate for present-day populations. The slice metrics for rare feature
values are based on very small samples and are not statistically reliable. No
hyperparameter tuning beyond reasonable defaults was performed, so predictive
performance could likely be improved with cross-validated tuning, additional
feature engineering, or scaling of continuous features. For any production use,
the model should be retrained on current, representative data and audited for
fairness across protected groups.
