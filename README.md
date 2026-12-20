# LiteIoT IDS

A tiny attack detector for smart-home networks, small enough to run on a home router.
Course project for Information Security (Sir Nasir Ayub).
Group: Sehar Tariq (231196), Radeel Ayesha (231176).

A big **teacher** model (LightGBM) learns first. A **tiny student** network (about 2,000 to 3,000
numbers in total) then learns from the true labels *and* from the teacher's soft answers
(knowledge distillation). Rare attacks get more weight during training so the student doesn't
ignore them. Only the student goes on the router, as about 3 KB of plain C code.

Dataset: **CICIoT2023** (Canadian Institute for Cybersecurity): 33 attacks + normal traffic.
The per-attack CSV files have 46 features; the newer `MERGED_CSV` files (the ones we use) have 39
(they add `Time_To_Live` and `IGMP` and drop a few timing columns). The code works with either:
it uses whatever numeric columns the files have.

## What the code does, step by step

| Step | What happens | File |
|---|---|---|
| 1. Sample | Reads the CSVs in chunks and keeps up to 10,000 random rows per label (rare attacks kept, common ones cut down) | `liteiot/data.py` |
| 2. Features | A quick LightGBM ranks the 39 features, we keep the top 20. Values are log-squashed and scaled | `liteiot/features.py` |
| 3. Teacher | Big LightGBM model, trained on the 20 features | `liteiot/teacher.py` |
| 4. Student | Tiny network 20 → 32 → 32 → classes. Loss = 0.7 × teacher's soft answers + 0.3 × true labels with class-balanced weights | `liteiot/student.py` |
| 5. Compare | 9 models: Logistic Regression, Naive Bayes, KNN, Decision Tree, Random Forest, XGBoost, LightGBM, MLP, 1D-CNN | `liteiot/baselines.py` |
| 6. Router | Student weights stored as 8-bit integers, written out as C code with no libraries | `liteiot/export.py` |
| Tests | 10-fold cross-validation + Wilcoxon test, and an ablation (remove one part at a time) | `liteiot/pipeline.py` |

Everything runs at three levels: **2 classes** (attack or normal), **8 classes** (attack family)
and **34 classes** (exact attack).

## Already trained: use it without training

The zip comes with the models already trained on 5 MERGED_CSV files (236,125-row sample),
plus all results and figures in `outputs/`. You do **not** need to train again. After step 2
below (install the libraries), just run:

```powershell
python main.py demo                       # scores the saved models on the test rows, all 3 levels
python main.py demo --levels 8 --csv "..\CICIoT2023_MERGED_CSV\Merged05.csv" --rows 20000
```

The first checks the saved student and teacher on the held-out test rows (`data/sample.parquet`,
which is in the zip but not on GitHub). The second labels rows from any CICIoT2023 CSV.
Results tables are already in `outputs/results/RESULTS.md`. Train again only if you change
the settings or the data.

When you push to GitHub, `.gitignore` keeps out the dataset, `data/` and `outputs/models/`.
The results, figures and router C files in `outputs/` do get pushed.

## Demo for the instructors (web app)

```powershell
streamlit run app.py
```

A page opens in your browser (http://localhost:8501). It has three tabs:

1. **Try it.** Pick a kind of traffic (or *Surprise me*) and press **Check a connection**.
   The guard shows a big **SAFE** or **ATTACK!** answer, what kind of attack it is in plain
   words, how sure it is, how fast it decided, and the real answer. These connections were held
   back, so no model saw them in training.
2. **Results.** Model size, how many it gets right compared with the big teacher, and a button
   that scans 4,486 connections from `Merged06.csv`, a file we never trained on.
3. **How it works.** The idea in four steps.

The colours and look are set in `.streamlit/config.toml` and at the top of `app.py`.

## How to run it (VS Code)

1. Open this folder in VS Code. Open a terminal (Ctrl + `).
2. Make a virtual environment and install the libraries (once):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Put the data in place. Download a few files from CICIoT2023's `CSV/MERGED_CSV` folder
   (for example `Merged01.csv` … `Merged05.csv`, about 150 MB each). By default the code looks in
   the folder **above** this project (so `Downloads/IOT/` works), or pass `--data`.
4. Run everything:
   ```powershell
   python main.py all --data "..\CICIoT2023_MERGED_CSV"
   ```
   Or one step at a time:
   ```powershell
   python main.py prepare --data "..\CICIoT2023_MERGED_CSV"   # make data/sample.parquet
   python main.py train        # teacher + student + router export (about 5-15 min)
   python main.py baselines    # 9 comparison models
   python main.py ablation     # which parts of the method help
   python main.py cv           # 10-fold cross-validation (slowest: can take a few hours)
   python main.py report       # outputs/results/RESULTS.md
   ```
   Useful options: `--levels 8` (only one level), `--folds 5`, `--skip-knn` (KNN is slow),
   `--quick` (few trees and epochs, just to check it runs).

No data yet? Check the code runs with fake data:
```powershell
python tests\make_fake_data.py fake_data
python main.py all --data fake_data --quick --folds 3
```

## What you get

```
outputs/
  results/   RESULTS.md (all tables), teacher_student_level*.csv, baselines_level*.csv,
             ablation_level*.csv, cv_summary_level*.csv, student_per_class_level*.txt
  figures/   confusion matrices, feature importance, model size vs. macro F1
  router/    level2/ level8/ level34/ -> liteiot_model.c, liteiot_model.h, liteiot_model.json
  models/    saved teacher and student (not pushed to GitHub)
```

Measures: accuracy, **macro F1** (rare attacks count as much as common ones), model size in KB,
and time to check one connection in ms.

## Running the student in C

See `router_example/main.c`. Copy `outputs/router/level8/liteiot_model.*` next to it, then:
```
gcc -O2 main.c liteiot_model.c -lm -o liteiot
```
For a real router (OpenWrt on ARM or MIPS) use that platform's cross compiler.

## Settings

All numbers (rows per label, number of features, network size, temperature, alpha,
class-balance beta, epochs, folds) are in `liteiot/config.py`.

## Notes

* The dataset is **not** in this repository (`.gitignore` blocks CSV, zip and parquet files).
  Download it from the official site: https://www.unb.ca/cic/datasets/iotdataset-2023.html
* On Windows, `main.py` imports PyTorch first on purpose, to avoid a known DLL loading error.

## References

1. E. C. P. Neto et al., "CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment," *Sensors*, 23(13), 2023.
2. G. Hinton, O. Vinyals, J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015.
3. Y. Cui et al., "Class-balanced loss based on effective number of samples," CVPR 2019.
4. G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," NeurIPS 2017.

https://github.com/user-attachments/assets/aaa6863c-f71a-4c82-8be9-b2785427ba0b
