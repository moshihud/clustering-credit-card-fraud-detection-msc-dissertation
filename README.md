# Clustering Algorithms for Credit Card Fraud Detection
A research project comparing 6 clustering algorithms for credit card fraud detection using unsupervised learning. This project demonstrates the practical deployment advantages and theoretical benefits of unsupervised approaches for fraud detection in real-world financial systems.
## Project Overview
This research focuses on:
- **Practical Benefits**: No GPU/training time required, cost-effectiveness, real-time deployment
- **Theoretical Advantages**: Handling severe class imbalance, novelty detection, adaptability to evolving fraud patterns
- **Interpretability**: Clear visualization and explanation of fraud detection decisions for compliance
- **Dataset**: Credit Card Fraud Detection dataset with 284,807 transactions and severe class imbalance (<0.1% fraud)
- **Evaluation**: Comprehensive comparison using Adjusted Rand Index (ARI) across multiple k values
## Project Structure
```
Clustering Algorithms/
├── data/
│   └── creditcard.csv              # Credit Card Fraud Detection dataset
├── algorithms/
│   ├── __init__.py
│   ├── standard_kmeans.py          # Standard K-Means clustering
│   ├── batch_kmeans.py             # Parallel Batch K-Means
│   ├── intelligent_kmeans.py       # iK-Means with anomaly detection
│   ├── levy_kmeans.py              # LK-Means
│   ├── osil.py                     # OSil
│   └── fosil.py                    # FOSil
├── utils/
│   ├── __init__.py
│   ├── data_loader.py              # Data loading and validation
│   ├── preprocessing.py            # Standardization and SMOTE resampling
│   └── evaluation.py               # ARI (Adjusted Rand Index) calculation
├── experiments/
│   ├── __init__.py
│   └── compare_algorithms.py       # Main experiment runner for all algorithms
├── main.py                         # Main entry point for running experiments
```
This  master  script  will:
1. Load  the  creditcard.csv  dataset (284,807  transactions)
2. Apply  preprocessing
3. Run  all  6  algorithms  with  k=2,3,4,5
## Run  Experiments
```bash
python  main.py
```
This  will  run  all  algorithms  and  display  ARI  comparison  results  in  console.
## Experiment  Configuration
All  experiments  use  consistent, fixed  parameters  for  reproducibility:
- **k  values**: 2, 3, 4, 5 (not  configurable)
- **SMOTE**: 0.5 (resamples  fraud  class  to  50% of  normal  class  size)
- **Evaluation  metric**: Adjusted  Rand  Index (ARI) only
- **Number  of  runs**: 10  runs  per  algorithm/k  combination  for  statistical  significance
## Dataset
- **Name**: Credit  Card  Fraud  Detection
- **Size**: 284,807  transactions
- **Features**: 30 (PCA-transformed  V1-V28, plus  Time  and  Amount)
- **Classes**: Normal (0) and  Fraud (1)
- **Class  Imbalance**: <0.1% fraud  in  original  dataset (severe  imbalance)
- **Location**: `data/creditcard.csv`
- **Source**: [Kaggle  Credit  Card  Fraud  Detection  Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
## Requirements
### Python  Dependencies
```
numpy
pandas
scikit-learn
imbalanced-learn
scipy
matplotlib
seaborn
```
### Installation
Using  pip:
```bash
pip  install  numpy  pandas  scikit-learn  imbalanced-learn  scipy  matplotlib  seaborn
```
Using  conda:
```bash
conda  install  numpy  pandas  scikit-learn  imbalanced-learn  scipy  matplotlib  seaborn
```
## Research  Focus
This  project  emphasizes **six  compelling  reasons** for  choosing  unsupervised  learning  for  fraud  detection:
1. **Labeled  Data  Challenge**: Obtaining  accurately  labeled  fraud  data  is  costly  and  time-consuming
2. **Severe  Class  Imbalance**: <0.1% fraud  rate  causes  supervised  models  to  struggle
3. **Novelty  Detection**: Unsupervised  methods  can  identify  previously  unseen  fraud  patterns
4. **Practical  Deployment**: No  GPU  requirements, faster  deployment, lower  infrastructure  costs
5. **Interpretability**: Clear  explanations  for  regulatory  compliance
6. **Operational  Efficiency**: Real-time  processing  without  continuous  retraining  overhead
## Important  Notes
- **Large  Dataset**: The  full  dataset  after  SMOTE  is ~287k  rows
- **Computational  Efficiency**: OSil  and  FOSil  use  sampling  for  tractability  on  large  datasets
- **Parallel  Processing**: Parallel  Batch  K-Means  is  optimized  for  the  full  dataset
- **Reproducibility**: Sequential  random  seeds  ensure  reproducible  results  with  statistical  variance
- **Verbose  Output**: All  algorithms  include  progress  tracking
- **No  Version  Control**: This  is  not  a  git  repository
## License
This  is  a  research  project  for  academic  purposes.