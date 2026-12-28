# FraudShield Phase 1 - EDA Report

Rows analyzed: 555,719 (fraud: 2,145, legitimate: 553,574, fraud rate: 0.3860%).

## Class imbalance

- Fraud-to-legitimate ratio: 1 : 258
- Accuracy of a trivial all-legitimate model: 99.6140% (why accuracy is excluded as a target metric).

## Cardholder profiles & cold start

- Unique cards: 924
- Transactions per card: median 634, max 1,474
- Cold-start rows (first transaction of a card, is_first_tx=1): 924 (0.166% of rows).

## Fraud concentration

- Peak fraud-rate hour of day: 22:00 UTC (1.94% of that hour's transactions).
- Highest-risk weekday (0=Mon): 3 (0.52%).

Top categories by fraud rate:

| Category | Fraud rows | Rows | Fraud rate |
| --- | ---: | ---: | ---: |
| shopping_net | 506 | 41,779 | 1.21% |
| misc_net | 267 | 27,367 | 0.98% |
| grocery_pos | 485 | 52,553 | 0.92% |
| shopping_pos | 213 | 49,791 | 0.43% |
| gas_transport | 154 | 56,370 | 0.27% |
| travel | 40 | 17,449 | 0.23% |
| grocery_net | 41 | 19,426 | 0.21% |
| misc_pos | 72 | 34,574 | 0.21% |

## Amount distribution by class

```
             count    mean     std   min     25%     50%     75%       max
is_fraud                                                                  
0         553574.0   67.61  152.47  1.00    9.60   47.15   82.62  22768.11
1           2145.0  528.36  392.75  1.78  214.51  371.94  907.77   1320.92
```

- Median fraudulent amount: 371.94; median legitimate: 47.15.
- Rows with amount_to_card_avg >= 5: 10,538 (fraud share within them: 9.91%).
- Rows with tx_count_1h >= 3: 2,493.
- Median card-to-merchant distance (fraud vs legit): 78.6 km vs 78.2 km.

## Figures

- figures/fraud_rate_by_hour.png
- figures/fraud_rate_by_dow.png
- figures/fraud_rate_by_category.png
- figures/amount_dist_by_class.png
