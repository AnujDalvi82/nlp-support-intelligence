# Training report

Local run, 1 January 2027. Model: TF-IDF (unigrams + bigrams) + Logistic Regression.
Split: stratified 21,497 train / 5,375 test, random_state=42.
Dataset is synthetic, so these scores are inflated. See README.

```
              precision    recall  f1-score   support

     ACCOUNT       0.99      1.00      1.00      1197
      CANCEL       1.00      1.00      1.00       190
     CONTACT       1.00      1.00      1.00       400
    DELIVERY       0.98      1.00      0.99       399
    FEEDBACK       0.99      1.00      1.00       399
     INVOICE       1.00      0.99      0.99       400
       ORDER       0.99      0.98      0.99       798
     PAYMENT       1.00      0.98      0.99       400
      REFUND       0.99      1.00      1.00       598
    SHIPPING       1.00      0.99      0.99       394
SUBSCRIPTION       0.99      0.99      0.99       200

    accuracy                           0.99      5375
   macro avg       0.99      0.99      0.99      5375
weighted avg       0.99      0.99      0.99      5375

macro F1 0.994
```

Unit tests: 5 passed (`tests/test_text_cleaning.py`).

## Intent model

TF-IDF (unigrams + bigrams) + Logistic Regression, 27 intents,
same stratified split (test 5,375): macro F1 0.9902, accuracy 0.990,
53 wrong. Weakest: delivery_options F1 0.950, track_order 0.969,
change_order 0.972.
