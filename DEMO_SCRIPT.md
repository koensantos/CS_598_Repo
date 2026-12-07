# Live demo walkthrough (about 4 minutes)

Start the app with `python -m streamlit run app.py` and keep the browser at its local URL. The two panels use separate datasets; explain that they are independent.

## 0:00–0:45 — Healthy AI4I example

**Click:** Open **Machine failure · AI4I**. In **Load example**, choose **Healthy**, then click **Predict failure**.

**Say:** “This first panel estimates failure probability from six operating readings in the AI4I dataset. I selected a repeatable healthy preset; the model reports the probability itself as well as an OK badge. The Maintain cutoff is the validation-tuned threshold saved with our model. This is a risk score, not a prediction of exactly when a failure will occur.”

## 0:45–1:30 — Failure example and Maintain alert

**Click:** In **Load example**, choose **Likely failure**, then click **Predict failure**.

**Say:** “Changing to a high-risk example drives the probability above the Maintain cutoff. The red alert recommends a maintenance inspection. On the held-out test, this cutoff caught 48 failures, missed 20, and raised 18 false alarms, so the alert is useful as a demo but not a replacement for expert judgment.”

## 1:30–2:15 — NASA bundled example

**Click:** Open **Tool wear · NASA**. Leave **Case 1, Run 1** selected and click **Run NASA example**.

**Say:** “The second panel is a separate NASA milling dataset. This button uses an actual bundled run. Its six raw signals go through the same seven-statistic feature extraction used during training. We show the predicted flank wear next to measured VB when that measurement is available, plus the resulting tool-condition status.”

## 2:15–3:00 — Wear progression chart

**Click:** Keep **Case 1** selected. Change **Run** from 1 to 8, click **Run NASA example**, then change to **Run 11** and click again. Point to both charts.

**Say:** “The left chart shows the selected run’s raw sensor signal. The right chart compares measured and predicted wear across runs from this case; the horizontal line is the configurable 0.30 millimeter Replace boundary. Run 1 measured 0.00 mm, run 8 measured 0.29 mm, and run 11 measured 0.38 mm. The regressor can underpredict high wear, so the plotted estimate should be interpreted with that limitation in mind.”

## 3:00–3:45 — Limitations and model trust

**Click:** Open **About these predictions** at the bottom of the page. Point out the metrics and limitations.

**Say:** “The NASA held-out-case result is R-squared 0.44 and mean absolute error 0.13 millimeters. The model tends to underpredict high wear. AI4I is synthetic data, and its held-out F1 is 0.716 with PR-AUC 0.777. The thresholds are illustrative and need expert validation. These are two independent class-project models, not a connected monitoring system.”

## 3:45–4:00 — Close

**Say:** “The demo reuses the saved models and existing preprocessing, runs locally, and makes the model outputs and their limitations visible. Thank you.”
