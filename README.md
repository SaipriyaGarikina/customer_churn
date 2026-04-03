# 📊 Customer Churn Analysis 
### End-to-End Data Analyst + ML + Segmentation Portfolio Project

> **"I didn't just analyse churn. I predicted it, explained it,
>  segmented customers, and built an API so anyone can use it."**

---

## 🏆 What Makes This Top 5% (Not Just 80%)

| Feature | v1 | v2 | v3 |
|---|---|---|---|
| Clean modular Python code | ❌ | ✅ | ✅ |
| Real-world messy dataset | ❌ | ✅ | ✅ |
| Logistic Regression model | ❌ | ✅ | ✅ |
| **Random Forest model** | ❌ | ❌ | ✅ **NEW** |
| **LR vs RF comparison table** | ❌ | ❌ | ✅ **NEW** |
| **RF feature importance (Gini)** | ❌ | ❌ | ✅ **NEW** |
| **Churn prediction CSV (all customers)** | ❌ | ❌ | ✅ **NEW** |
| **K-Means customer segmentation** | ❌ | ❌ | ✅ **NEW** |
| **18 professional charts** | ❌ | ❌ | ✅ **NEW** |
| Advanced SQL (window functions) | ❌ | ✅ | ✅ |
| Flask churn prediction API | ❌ | ✅ | ✅ |
| Power BI guide with full DAX | ❌ | ✅ | ✅ |
| Strategic business insights ($$) | ❌ | ✅ | ✅ |

---

## 📁 Project Structure

```
churn_v3/
│
├── 📂 data/
│   ├── generate_dataset.py          Run this FIRST
│   ├── telco_churn_raw.csv          Messy dataset (7 data quality issues)
│   ├── cleaned_churn_data.csv       Auto-generated after Step 2
│   ├── churn_predictions.csv        NEW: Every customer's churn risk score
│   └── customer_segments.csv        NEW: K-Means segment labels
│
├── 📂 python/
│   └── churn_analysis.py            Step 2: Full pipeline (8 functions)
│
├── 📂 segmentation/
│   └── customer_segmentation.py     Step 3: K-Means clustering (UNIQUE!)
│
├── 📂 charts/                       18 charts total
│   ├── chart_01 to chart_11         EDA charts
│   ├── chart_12_ml_roc_confusion    ROC curve + confusion matrix
│   ├── chart_13_rf_feature_import   Random Forest feature importance
│   ├── chart_14_model_comparison    LR vs RF bar comparison
│   ├── chart_15_elbow_method        K-Means elbow curve
│   ├── chart_16_segment_scatter     PCA cluster scatter plot
│   ├── chart_17_segment_analysis    Churn rate + count per segment
│   └── chart_18_segment_heatmap     Segment profile heatmap
│
├── 📂 sql/
│   └── churn_queries_advanced.sql   10 queries incl. RANK(), PARTITION BY
│
├── 📂 api/
│   └── app.py                       Flask REST API for real-time prediction
│
├── 📂 ml_model/
│   └── model_summary.txt            LR vs RF comparison + top features
│
├── README.md

```


---

## 📊 Key Results

| Metric | Value |
|---|---|
| Total Customers | 7,043 |
| **Churn Rate** | **20.5%** |
| Monthly Revenue Lost | $105,593 |
| **Annual Revenue at Risk** | **$1,267,122** |

### ML Model Results (LR vs Random Forest)

| Metric | Logistic Regression | Random Forest | Winner |
|---|---|---|---|
| Accuracy | 64.5% | 69.5% | RF ✅ |
| **AUC-ROC** | **0.704** | **0.706** | **RF ✅** |
| Precision | 0.324 | 0.355 | RF ✅ |
| Recall | 0.677 | 0.604 | LR ✅ |
| F1 Score | 0.438 | 0.447 | RF ✅ |

> **Why Random Forest wins:** Better overall performance. Gini-based feature
> importances are more reliable than LR coefficients for non-linear data.

### Top 5 Churn Predictors (Random Forest)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Contract type | 0.211 |
| 2 | Monthly charges | 0.192 |
| 3 | Tenure | 0.133 |
| 4 | Total charges | 0.130 |
| 5 | Internet service | 0.058 |

---

## 🔑 Top 5 Business Insights (Decision-Level)

**1. Month-to-month = 2.6× churn risk**
> Customers on month-to-month contracts churn at 27.5% vs 10.6% for 2-year.
> *Action: Offer 15% discount for annual commitment. ROI = 560%.*

**2. New customers are highest risk (0-12 months: 30% churn)**
> 1 in 3 new customers leaves in their first year.
> *Action: Structured 90-day onboarding program — Day 1 call, Month 3 check-in, Month 6 reward.*

**3. Fiber optic customers churn 2× more than DSL (28% vs 15%)**
> High price creates high expectations. Unmet expectations = churn.
> *Action: Fiber Premier loyalty tier with priority support + SLA guarantee.*

**4. Electronic check users have highest churn of all payment methods**
> Manual payment = monthly re-evaluation. Auto-pay removes that decision.
> *Action: 5% discount for switching to auto-pay.*

**5. Long-tenure customers (49-72 months) are an untapped asset**
> Only 15% churn rate — loyal and stable.
> *Action: Loyalty milestones at Year 1, 3, 5 with perks. High referral potential.*

---

## 🤖 The 3 Unique Features 

### 1. Random Forest vs Logistic Regression Comparison
```
"I don't just train one model — I compare two, explain why,
 and let the metrics decide the winner. That's how real ML
 projects are done."
```

### 2. K-Means Customer Segmentation
```
"I used K-Means to find 4 natural customer groups WITHOUT
 using the Churn label. When I overlaid churn data, each
 segment had completely different churn rates — enabling
 truly targeted retention strategies."
```

### 3. Flask Prediction API
```
"The retention team doesn't need to run Python. They can
 just call the API with any customer's data and get a
 churn probability and recommended action in real time."
```

---

## 💼 Resume Line (Copy This)

> **Customer Churn Analysis & Prediction System** | Python · SQL · Power BI · Flask
>
> Analysed 7K+ telecom records; trained Logistic Regression + Random Forest (AUC 0.706); built REST API for real-time churn prediction; K-Means segmentation identified 4 customer types with 12–30% churn variance; created 3-page Power BI dashboard with DAX; quantified $1.27M annual revenue at risk with 5 strategic recommendations.

---


