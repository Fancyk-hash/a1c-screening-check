# Blood Sugar Screening Check

A web app that estimates an adult's chance of having prediabetes or undiagnosed diabetes (A1C of 5.7% or higher)
from survey questions only, and recommends whether to ask for an A1C blood test.

DA 591 Group 4, The Catholic University of America: Fancy Kiruok, Izuchukwu Mac-Anthony and Edwin Mutwo.

## How the model works
- Trained on CDC NHANES 2011-2018: adults 18+ without diagnosed diabetes, with an A1C blood test.
- Logistic regression on survey answers: age, sex, BMI, race/ethnicity, family history, gestational diabetes,
  high blood pressure, high cholesterol, smoking, stroke, heart disease, physical activity, general health,
  insurance, education and income.
- Validated by training on 2011-2016 and testing on 2017-2018: ROC-AUC about 0.78, ahead of the CDC/ADA
  Prediabetes Risk Test (0.741) and the USPSTF screening rule (0.617) in our analysis.
- Risk tiers: low (under 25%), moderate (25-50%), high (50% or more).

## Files
- `app.py`: the Streamlit app
- `train_model.py`: downloads NHANES from CDC, trains and validates the model, writes `model.json`
- `requirements.txt`: Python packages

## Step 1: Train the model (once, about 2 minutes)
In Google Colab or on your laptop:
```
pip install -r requirements.txt
python train_model.py
```
This creates `model.json` and prints the validation ROC-AUC. (If you skip this step, the app trains itself the
first time it starts, which makes the first load slow.)

## Step 2: Try it on your computer
```
streamlit run app.py
```

## Step 3: Put it online (free)
1. Create a new public GitHub repository under your account, for example `a1c-screening-check`.
2. Upload `app.py`, `train_model.py`, `requirements.txt`, `README.md` and `model.json`.
3. Go to https://share.streamlit.io, sign in with your GitHub account, click **Create app**, choose the repository,
   branch `main` and main file `app.py`, then **Deploy**.
4. Share the link it gives you.

Not medical advice: a screening estimate only. Only a blood test can diagnose prediabetes or diabetes.
