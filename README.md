# Startup Exit Signals: Funding Patterns and Outcomes in Venture-Backed Companies

This project is a compact venture-style analysis of historical startup investment data. It examines which observable company and funding signals are associated with stronger outcomes, with a focus on acquisitions and IPOs.

The goal is not to build a predictive model, but to structure messy startup data into a clear, investor-relevant analysis.

## Project Question

What company- and funding-level signals are associated with stronger startup outcomes?

More specifically, this analysis looks at three questions:

1. Which sectors show the highest exit rates?
2. How does funding intensity differ across company outcomes?
3. Do exit rates increase with funding depth?

## Dataset

This project uses the **Startup Investments** dataset, a historical Crunchbase-style startup dataset containing company records, funding rounds, acquisitions, IPOs, and related metadata.

The main tables used in this analysis are:

- `objects.csv` — base company records
- `acquisitions.csv` — acquisition outcomes
- `ipos.csv` — IPO outcomes

The analysis is restricted to company entities and focuses on:

- company category
- company status
- funding rounds
- total funding
- acquisition / IPO labels

## Methodology

The workflow for the project was:

1. Filter the master object table to company entities only
2. Keep only variables relevant to startup outcomes
3. Merge acquisition and IPO tables onto the company-level dataset
4. Create outcome labels:
   - `is_acquired`
   - `is_ipo`
   - `is_exit`
5. Analyze sector-level exit rates
6. Compare funding intensity across company outcomes
7. Group funded firms by funding depth and compare exit rates

## Findings

### 1. Exit rates vary substantially across sectors

Sector-level results show that startup outcomes differ meaningfully by category. More technical and infrastructure-oriented sectors such as semiconductor, biotech, security, and enterprise show stronger observed exit rates than broader consumer/web sectors in this historical sample.

### 2. Stronger outcomes are associated with greater funding intensity

Among funded companies, IPO firms raise the most capital and go through the deepest financing histories. Acquired companies sit between IPOs and still-operating firms, while closed firms have the weakest funding profile.

### 3. Exit rates increase with funding depth

Companies with deeper financing histories tend to exhibit stronger exit outcomes overall. This suggests that funding depth is a useful descriptive signal of company progression, even if it is not a causal early-stage predictor on its own.

## Why This Project Matters

This project was built to demonstrate how startup and investment data can be transformed into a concise, investor-style analysis. Rather than treating the dataset as a generic EDA exercise, the project focuses on questions that are relevant to venture and diligence work:

- comparing outcomes across startup sectors
- understanding funding intensity by company outcome
- identifying patterns associated with exits

## Limitations

This analysis uses a historical Crunchbase-style dataset rather than a current live startup database. The data appears to cover startup activity only through roughly **2014**, which means the findings should be interpreted as historical patterns rather than direct reflections of the startup ecosystem in **2026**.

That matters because venture markets evolve over time. Sector dynamics, fundraising environments, capital intensity, and exit conditions in the 2000s and early 2010s may differ substantially from those in the current market.

In addition, the analysis is descriptive and associational rather than causal. Higher funding or stronger sector outcomes should not be interpreted as direct causes of exit, only as patterns present in this dataset.

## Tools Used

- Python
- Pandas
- NumPy
- Matplotlib
- Google Colab / Jupyter Notebook

