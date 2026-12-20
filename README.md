# Student Score Predictor

Estimates a student's average score (and per-subject scores) from daily habits,
finds the weak subjects, and suggests which routine changes help most.

## Files
| File | Purpose |
|---|---|
| `student_score_predictor.py` | The engine (data, model, advice, goal planner) + the terminal version |
| `student_gui.py` | The modern graphical interface (uses the engine) |
| `requirements.txt` | Libraries to install |

## Setup (once)
    pip install -r requirements.txt

## Run
    python student_gui.py                 # graphical interface
    python student_score_predictor.py     # terminal version

Keep both .py files in the same folder. On the first run the program creates
`students.csv` (200 generated students) and `student_model.joblib` (the trained model)
next to the scripts. Delete them to start from scratch.
