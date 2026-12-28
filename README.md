**English** · [Русский](README.ru.md)

# DataCon 2025 · Cheminformatics coursework

How well can molecular descriptors predict the activity of a compound against COX-2? I explored this question in four DataCon assignments. The repository includes the notebooks, the data behind the charts and the results of a comparison between four models.

![The saved Plotly charts compare row counts on the left and column counts on the right. Some tables have twice as many rows as the input.](docs/preview/tables.png)

**Why do some bars reach 7,322?** The [original chart](data/descriptors/visualizations/dataset_sizes.html) counts rows. Some intermediate tables contain twice the 3,661 rows of the input. The [training split](data/model_results/training_report.txt) still totals 3,661 examples. Counting rows in a feature table alone would overstate the sample size.

## What the models learned

I [compared four regression models](https://github.com/gulldan/datacon2025/commit/128d0e3ad254c43d52b4271f14bae71b5443c590) on the same 733 test examples and saved the metrics as CSV. The [training report](data/model_results/training_report.txt) lists 674 features and 2,928 training examples. Random Forest came closest to the baseline. All four test R² values were negative, so on this split even the best model had a higher squared error than simply predicting the test set mean for every example.

| Model | Test R² |
| --- | ---: |
| Random Forest | −0.0272 |
| XGBoost | −0.1387 |
| CNN | −0.3652 |
| MLP | −0.4212 |

## Explore the four assignments

| Assignment | Work | Saved result |
| --- | --- | --- |
| [1. Prepare the data](task1.md) | [Data preparation notebook](1_dataset_preparation.ipynb) | [3,661 records, 48 columns](data/cox2_final_report.txt) |
| [2. Describe the molecules](task2.md) | [Descriptor notebook](2_descriptor_calculation.ipynb) | [Feature report](data/descriptors/cox2_descriptors_report.txt) |
| [3. Compare the models](task3.md) | [Training notebook](3_model_training.ipynb) | [Test scores and cross-validation](data/model_results/training_report.txt) |
| [4. Review generated structures](task4.md) | [Assignment report](task4_report.md) | [QED and SA analysis](final_qed_sa_report.md) · [Distribution plot](data/generated_molecules/plots/qed_sa_distribution.png) |

The last assignment looks at two calculated scores, drug-likeness (QED) and synthetic accessibility (SA). The [saved table](selected_hits_sa_fixed.csv) contains 50 entries. Neither score measures biological activity.

## Check the saved data

From the repository root, this reads the [dataset](data/cox2_final_dataset.csv) with Python's standard library. It skips the project dependencies and prints `3661 rows, 48 columns`.

```bash
uv run --no-project python - <<'PY'
import csv

with open("data/cox2_final_dataset.csv", encoding="utf-8-sig", newline="") as file:
    rows = csv.reader(file)
    header = next(rows)
    print(f"{sum(1 for row in rows if row)} rows, {len(header)} columns")
PY
```

The notebooks use the [project environment](pyproject.toml) with Python 3.13 or later. Most assignment descriptions and reports are in Russian.


For the team hackathon project, see [datacon2025hack](https://github.com/gulldan/datacon2025hack).
