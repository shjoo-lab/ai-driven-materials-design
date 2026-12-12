# Syllabus

## Format

Two 75-minute sessions per week:

- **Session 1: Lecture.** Concepts, equations and case studies.
- **Session 2: Lab.** Guided Colab notebook (about 50 min) followed by an exercise (about 25 min). Unfinished exercises are submitted as the weekly lab.

## Schedule

| Week | Topic | Lab | Assignments |
|---|---|---|---|
| 1 | Orientation: Introduction to Materials Informatics | Set up Colab and a Materials Project API key | – |
| 2 | Python, NumPy and Pandas for Materials Data | Exploratory data analysis of an elemental-property and oxide dataset | Weekly labs start |
| 3 | Crystal Structures and Materials Databases | Build and modify structures with pymatgen and ASE; collect and clean data with mp-api | HW1 out |
| 4 | Featurization and Materials Space | Featurize compounds with matminer and draw a materials map | HW1 due |
| 5 | Machine Learning Landscape and Pipeline | Build a featurize-split-baseline-evaluate pipeline on a Matbench task | HW2 out |
| 6 | Regression | Predict band gap or formation energy from Magpie features | HW2 due |
| 7 | Tree Models, Classification and Explainability | Metal/non-metal classification and property regression with tree models, interpreted with SHAP | – |
| 8 | **Midterm exam** (Weeks 2–7) | – | – |
| 9 | Neural Network Fundamentals | Predict properties from composition with a PyTorch MLP | Project proposal; HW3 out |
| 10 | Graph Neural Networks for Crystals | Train a small crystal GNN or predict properties with a pretrained model | HW3 due |
| 11 | Machine-Learning Interatomic Potentials and Atomistic Simulation | Relax structures and run short MD with a pretrained MLIP as an ASE calculator | – |
| 12 | Uncertainty and Small Data | Estimate uncertainty with GPR and ensembles; compare fine-tuning on a small dataset | Project check-in |
| 13 | Generative Models and Inverse Design | Search for candidate materials with Bayesian optimization built on the Week 12 GPR | – |
| 14 | LLMs and Agents for Materials Science | Extract compositions and properties from text with an LLM; build a simple agent that calls pymatgen and mp-api | Project presentation prep |
| 15 | **Final exam** (Weeks 9–14) | – | Project presentations (Week 15 or 16) and final report |

## Assessment

| Component | Weight |
|---|---|
| Midterm exam (Weeks 2–7) | 25% |
| Final exam (Weeks 9–14) | 25% |
| Homework (HW1–HW3) | 15% |
| Weekly labs | 10% |
| Term project | 25% |

Grades are absolute: A ≥ 90, B ≥ 80, C ≥ 70, D ≥ 60. Finer grade boundaries follow university regulations.

## Submission

Download your completed notebook from Colab as `.ipynb` (File > Download) and upload it to the university LMS.

## Academic integrity

You may discuss ideas with classmates, but the code you submit must be your own.
