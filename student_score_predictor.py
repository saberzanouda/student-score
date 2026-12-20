"""
Student Score Predictor  (v2)
=============================
Estimates a student's average score (and per-subject scores) from daily habits,
finds the weak subjects, and shows which routine changes would help most.

New in v2:  goal mode, feature importance, saved model, charts, nicer terminal UI.

How to run:   python student_score_predictor.py
Needs:        pip install pandas numpy scikit-learn matplotlib
              (matplotlib is optional: without it everything works except the charts)
Creates:      students.csv (200 generated students on the first run)
              student_model.joblib (the saved trained model)
              report_chart.png (the last chart you displayed)
"""

import os                                                   # os: file checks and Windows colour support
import sys                                                  # sys: access to the terminal output settings
import hashlib                                              # hashlib: makes a short "fingerprint" of the CSV content
import numpy as np                                          # numpy: random numbers and math
import pandas as pd                                         # pandas: reads/writes the CSV and holds data as a table
import joblib                                               # joblib: saves/loads the trained model (installed with scikit-learn)
from sklearn.ensemble import RandomForestRegressor          # the ML model: many decision trees whose answers are averaged
from sklearn.model_selection import train_test_split        # splits the data into a training part and a testing part
from sklearn.metrics import mean_absolute_error, r2_score   # two scores that tell us how good the predictions are

try:                                                        # matplotlib is optional, so a missing install must not crash us
    import matplotlib.pyplot as plt                         # plt: draws the charts
    HAS_PLOT = True                                         # remember that charts are available
except ImportError:
    HAS_PLOT = False                                        # remember that charts are NOT available

# =====================================================================
# 1. SETTINGS - the only place you edit to customise the program
# =====================================================================

CSV_FILE = "students.csv"             # file the model learns from; created automatically if it is missing
MODEL_FILE = "student_model.joblib"   # file where the trained model is stored between runs
CHART_FILE = "report_chart.png"       # picture saved every time charts are displayed
N_STUDENTS = 200                      # how many fake students are generated the first time
WEAK_BELOW = 60                       # a subject with a predicted score under this value is called "weak"
MIN_GAIN = 0.5                        # a routine change only counts if it gains at least this many points
BAR_WIDTH = 24                        # length of the text bars in the terminal

# FEATURES = the habits the model uses as input.
# Format: column name -> (question shown to the user, minimum allowed, maximum allowed)
# The same dictionary builds the questions AND validates the answers, so adding a feature starts here.
FEATURES = {
    "sleep_hours":   ("Sleep hours per night", 0, 12),
    "study_hours":   ("Study hours per day", 0, 16),
    "attendance":    ("Class attendance (%)", 0, 100),
    "phone_hours":   ("Average phone time per day (hours)", 0, 16),
    "travel_hours":  ("Travel time per day to/from campus (hours)", 0, 6),
    "wake_up_hour":  ("Wake-up time (type 6:30 or 6.5)", 3, 14),
    "exercise_days": ("Exercise days per week", 0, 7),
    "stress_level":  ("Stress level (1 = calm, 10 = very stressed)", 1, 10),
}

# SUBJECTS = the targets the model predicts.
# "bias" = how hard the subject is (negative = harder), "study_weight" = how much study time helps it.
# These two numbers are only used when GENERATING fake data; real data in the CSV ignores them.
SUBJECTS = {
    "Math":        {"bias": -4, "study_weight": 1.3},
    "Physics":     {"bias": -6, "study_weight": 1.2},
    "Programming": {"bias": 0,  "study_weight": 1.1},
    "English":     {"bias": 4,  "study_weight": 0.7},
    "Databases":   {"bias": -1, "study_weight": 1.0},
}

# IDEAL = a healthy target value for each feature, used by the advice and by goal mode.
IDEAL = {
    "sleep_hours": 7.5, "study_hours": 4.0, "attendance": 90, "phone_hours": 2.0,
    "travel_hours": 0.5, "wake_up_hour": 6.5, "exercise_days": 4, "stress_level": 4,
}

# TIPS = a short, human explanation shown next to each suggested change.
TIPS = {
    "sleep_hours":   "Keep a fixed bedtime; memory is consolidated while you sleep.",
    "study_hours":   "Use short focused blocks (e.g. 50 min study / 10 min break).",
    "attendance":    "Lectures explain what exams focus on; missing them costs more than it seems.",
    "phone_hours":   "Use app timers and keep the phone out of reach while studying.",
    "travel_hours":  "Turn travel into study time (notes, audio lectures) or plan closer lodging.",
    "wake_up_hour":  "An earlier, consistent wake-up leaves a calm morning for study.",
    "exercise_days": "Even 20 minutes of exercise improves focus and lowers stress.",
    "stress_level":  "Plan the week in advance and take short breaks to reduce overload.",
}

# MENU = the main-menu entries (key, text). Add a line here AND a branch in main() to add a mode.
MENU = [
    ("1", "Estimate a student"),
    ("2", "Goal mode           (what must change to reach a target score?)"),
    ("3", "What affects scores most?"),
    ("4", "Add a real student to the CSV   (the model learns from it)"),
    ("5", "Quit"),
]


# =====================================================================
# 2. TERMINAL LOOK - colours, bars and headings
# =====================================================================

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"          # ANSI codes: reset style, bold text, faded text
RED, GREEN, YELLOW, CYAN = "\033[31m", "\033[32m", "\033[33m", "\033[36m"  # ANSI colour codes
COLOR_ON = False                                            # becomes True in setup_terminal() if colours are supported


def setup_terminal():
    """
    WHAT:    Prepares the console: UTF-8 output (for the bar symbols) and colour support.
    PURPOSE: Makes the same program look good on Windows 10, macOS and Linux, and stay plain when output is redirected.
    CALLED:  Once, at the very start of main().
    """
    global COLOR_ON                                         # we change the module-level switch defined above
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # never crash on special symbols
    except (AttributeError, ValueError):                    # very old Python versions have no reconfigure()
        pass
    if os.name == "nt":                                     # Windows only
        os.system("")                                       # known trick that switches on ANSI colours in the Windows 10 console
    COLOR_ON = sys.stdout.isatty() and "NO_COLOR" not in os.environ  # colours only in a real terminal


def paint(text, style):
    """
    WHAT:    Wraps text in colour codes (or returns it unchanged if colours are off).
    PURPOSE: One place that decides whether colours are used, so the rest of the code stays simple.
    CALLED:  Everywhere text should be coloured or bold.
    """
    return f"{style}{text}{RESET}" if COLOR_ON else text


def bar(value, maximum=100, width=BAR_WIDTH):
    """
    WHAT:    Builds a text bar such as '██████░░░░' proportional to value/maximum.
    PURPOSE: Lets you compare scores at a glance, without reading numbers.
    CALLED:  By show_report() and show_feature_importance().
    """
    filled = int(round(width * max(0, min(value, maximum)) / maximum))  # how many blocks are filled (kept inside 0..width)
    return "█" * filled + "░" * (width - filled)            # filled blocks followed by empty blocks


def score_color(score):
    """
    WHAT:    Chooses green / yellow / red for a score.
    PURPOSE: Colour tells the story: red = weak, yellow = borderline, green = good.
    CALLED:  By show_report() for every subject bar.
    """
    return GREEN if score >= 70 else YELLOW if score >= WEAK_BELOW else RED


def level_of(average):
    """
    WHAT:    Converts an average score into a label and its colour.
    PURPOSE: A word like 'Good' is easier to understand than 72.8.
    CALLED:  By show_report().
    """
    if average >= 85:
        return "Excellent", GREEN
    if average >= 70:
        return "Good", GREEN
    if average >= WEAK_BELOW:
        return "Pass", YELLOW
    return "At risk", RED


def short(name):
    """
    WHAT:    Turns a column name like 'sleep_hours' into a readable 'Sleep hours'.
    PURPOSE: Short, tidy labels for tables and charts.
    CALLED:  Wherever a habit name is displayed.
    """
    return name.replace("_", " ").capitalize()


def heading(text):
    """
    WHAT:    Prints a coloured section title with a line under it.
    PURPOSE: Divides the output into clear sections that are easy to scan.
    CALLED:  At the start of every screen section.
    """
    print("\n" + paint(f" {text}", BOLD + CYAN))            # bold cyan title
    print(paint("─" * 62, DIM))                             # faded separator line


def show_banner():
    """
    WHAT:    Prints the program title box.
    PURPOSE: Gives the program a clear start screen.
    CALLED:  Once, at the start of main().
    """
    line = "═" * 62                                         # decorative line
    print(paint(line, CYAN))
    print(paint("   STUDENT SCORE PREDICTOR", BOLD))
    print(paint("   Enter your habits, get your estimated scores and a plan", DIM))
    print(paint(line, CYAN))


def show_menu():
    """
    WHAT:    Prints the main menu from the MENU list.
    PURPOSE: Keeps the menu text in the settings, so adding a mode needs no change here.
    CALLED:  At the start of every pass of the main loop.
    """
    heading("MENU")
    for key, text in MENU:                                  # one line per entry
        print(f"  {paint(key, BOLD + YELLOW)}  {text}")


# =====================================================================
# 3. DATA - create, load and extend the CSV
# =====================================================================

def generate_students(n, seed=None):
    """
    WHAT:    Builds a table of n fake students with habits and subject scores.
    PURPOSE: Gives the model something to learn from when no real data exists yet.
    CALLED:  By load_or_create_data(), only when the CSV file is missing.
    """
    rng = np.random.default_rng(seed)  # random generator; the same seed gives the same students (reproducible)

    # Each habit is drawn from a bell curve (normal distribution) and clipped to realistic limits.
    df = pd.DataFrame({
        "sleep_hours":   rng.normal(6.8, 1.2, n).clip(3, 10).round(1),    # most students sleep around 7 hours
        "study_hours":   rng.normal(3.0, 1.8, n).clip(0, 10).round(1),    # around 3 hours of study per day
        "attendance":    rng.normal(82, 12, n).clip(40, 100).round(0),    # attendance percentage
        "phone_hours":   rng.normal(4.0, 2.0, n).clip(0, 12).round(1),    # around 4 hours on the phone
        "travel_hours":  rng.uniform(0, 3, n).round(1),                   # between 0 and 3 hours of travel
        "wake_up_hour":  rng.normal(7.5, 1.5, n).clip(4, 12).round(1),    # around 7:30 am
        "exercise_days": rng.integers(0, 8, n),                           # 0 to 7 days per week
        "stress_level":  rng.integers(1, 11, n),                          # 1 to 10
    })

    # "Hidden rules" of the fake world: how each habit pushes the score up (+) or down (-).
    # The model is NOT told these rules; it has to rediscover them from the data.
    habit_effect = (
        -2.0 * (df["sleep_hours"] - 7.5).abs()            # best sleep is ~7.5h; too little or too much hurts
        + 0.25 * (df["attendance"] - 75)                  # each attendance point above/below 75% matters
        - 2.0 * df["phone_hours"]                         # every phone hour costs points
        - 1.5 * df["travel_hours"]                        # long travel = tiredness and lost study time
        - 1.5 * (df["wake_up_hour"] - 7).clip(lower=0)    # waking up after 7:00 costs points
        + 0.8 * df["exercise_days"]                       # exercise helps focus
        - 1.0 * df["stress_level"]                        # stress lowers performance
    )

    for subject, info in SUBJECTS.items():                # create one score column per subject
        noise = rng.normal(0, 3, n)                       # random luck so the data is not perfectly predictable
        score = (74 + info["bias"]                        # base score adjusted by subject difficulty
                 + 3.0 * info["study_weight"] * df["study_hours"]   # study time helps, more in some subjects
                 + habit_effect                           # shared effect of all other habits
                 + noise)                                 # plus randomness
        df[subject] = score.clip(0, 100).round(1)         # keep scores between 0 and 100

    df["average_score"] = df[list(SUBJECTS)].mean(axis=1).round(1)  # average of all subjects (for easy reading)
    return df                                             # hand the finished table back to the caller


def load_or_create_data():
    """
    WHAT:    Returns the CSV as a table; creates the CSV with 200 students if it does not exist.
    PURPOSE: Makes the program work on the first run AND lets you grow the data later by editing the CSV.
    CALLED:  At program start, and again after a real student is added (so the model re-learns).
    """
    if not os.path.exists(CSV_FILE):                      # first run: no file yet
        generate_students(N_STUDENTS, seed=42).to_csv(CSV_FILE, index=False)  # generate and save the students
        print(paint(f"  Created {CSV_FILE} with {N_STUDENTS} generated students.", GREEN))
    df = pd.read_csv(CSV_FILE)                            # read the file (including any rows you added by hand)
    return df.dropna()                                    # drop incomplete rows so they cannot break training


# =====================================================================
# 4. MODEL - learning, saving and predicting
# =====================================================================

MODEL_INFO = {}                                       # filled by load_or_train_model(); the GUI reads it to show the model status


def train_model(df):
    """
    WHAT:    Trains a Random Forest that maps habits -> subject scores and measures its accuracy.
    PURPOSE: This is the "learning" step; every prediction in the program depends on it.
    CALLED:  By load_or_train_model(), only when no valid saved model exists.
    RETURNS: (model, typical error in points, R2 score)
    """
    X = df[list(FEATURES)]                                # inputs: the habit columns
    y = df[list(SUBJECTS)]                                # outputs: one score column per subject (multi-output)

    # Keep 20% of students hidden during training so we can test on students the model has never seen.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=200, random_state=42)  # 200 trees; fixed seed = repeatable results
    model.fit(X_train, y_train)                           # learn the habit -> score patterns from training students

    predicted = model.predict(X_test)                     # predict the hidden students' subject scores
    real_avg = y_test.mean(axis=1)                        # their real average score
    pred_avg = predicted.mean(axis=1)                     # the model's estimated average score
    mae = mean_absolute_error(real_avg, pred_avg)         # typical error in points (lower is better)
    r2 = r2_score(real_avg, pred_avg)                     # 1.0 = perfect, 0 = no better than guessing the mean

    model.fit(X, y)                                       # retrain on ALL students so the final model uses every row
    return model, mae, r2                                 # hand everything back to the caller


def data_fingerprint(df):
    """
    WHAT:    Creates a short text that changes whenever the CSV content or the settings columns change.
    PURPOSE: Lets us know if a saved model still matches the data it was trained on.
    CALLED:  By load_or_train_model().
    """
    row_hashes = pd.util.hash_pandas_object(df, index=False).values   # one number per row, based on its values
    content = hashlib.md5(row_hashes.tobytes()).hexdigest()           # combine all rows into one short code
    return f"{len(df)}|{content}|{list(FEATURES)}|{list(SUBJECTS)}"   # also include the column lists from the settings


def load_or_train_model(df):
    """
    WHAT:    Loads the saved model if it matches the CSV; otherwise trains a new one and saves it.
    PURPOSE: Saves time (no retraining at every start) while never using a model that is out of date.
    CALLED:  At program start, and after a real student is added.
    """
    fingerprint = data_fingerprint(df)                    # identity of the current data
    print(f"\n  Data  : {len(df)} students ({CSV_FILE})")

    if os.path.exists(MODEL_FILE):                        # a saved model exists, check if it is still valid
        try:
            saved = joblib.load(MODEL_FILE)               # load the file (only load files you created yourself)
            if saved["fingerprint"] == fingerprint:       # same data and same settings -> reuse it
                print(f"  Model : loaded from {MODEL_FILE} | typical error {saved['mae']:.1f} pts | R2 {saved['r2']:.2f}")
                MODEL_INFO.update(source="loaded", rows=len(df), mae=saved["mae"], r2=saved["r2"])  # remember the status
                return saved["model"]
            print("  Model : saved model is outdated (data or settings changed), retraining...")
        except Exception:                                 # damaged file or incompatible version -> just retrain
            print("  Model : saved model could not be read, retraining...")

    model, mae, r2 = train_model(df)                      # learn from the data
    joblib.dump({"model": model, "fingerprint": fingerprint, "mae": mae, "r2": r2}, MODEL_FILE)  # save for next time
    print(f"  Model : trained and saved | typical error {mae:.1f} pts | R2 {r2:.2f}")
    MODEL_INFO.update(source="trained", rows=len(df), mae=mae, r2=r2)  # remember the status
    return model                                          # hand the model back to the caller


def predict_batch(model, list_of_features):
    """
    WHAT:    Predicts the subject scores of MANY students (or "what if" variants) with a single model call.
    PURPOSE: One call for many rows is far faster than many calls; this keeps the GUI sliders smooth.
    CALLED:  By predict_subjects(), find_improvements() and plan_for_goal().
    """
    rows = pd.DataFrame(list_of_features)[list(FEATURES)]  # one table row per student, columns in the training order
    return pd.DataFrame(model.predict(rows), columns=list(SUBJECTS))  # one column per subject, one row per student


def predict_subjects(model, features):
    """
    WHAT:    Predicts the score of every subject for one student.
    PURPOSE: Single place where a single prediction happens, reused by the report, the advice and goal mode.
    CALLED:  By show_report(), show_goal_mode() and the GUI.
    """
    return predict_batch(model, [features]).iloc[0]       # the first (and only) row, labelled with the subject names


# =====================================================================
# 5. ANALYSIS - advice and goal planning
# =====================================================================

def find_improvements(model, features, current_avg):
    """
    WHAT:    Tests "what if" scenarios: changes ONE habit to its ideal value and measures the score gain.
    PURPOSE: Turns the model into a coach; the advice is based on this student's own numbers, not generic rules.
    CALLED:  By show_report() after the average has been predicted.
    """
    names = list(IDEAL)                                   # every habit we can try to improve
    variants = []                                         # one "what if" student per habit
    for name in names:
        what_if = dict(features)                          # copy, so the student's real data is not modified
        what_if[name] = IDEAL[name]                       # change only this habit to the ideal value
        variants.append(what_if)
    new_avgs = predict_batch(model, variants).mean(axis=1)  # ONE model call predicts all variants at once

    results = []                                          # will hold (feature, ideal value, gain) tuples
    for name, new_avg in zip(names, new_avgs):            # pair every habit with its predicted new average
        gain = new_avg - current_avg                      # positive gain = this change would help
        if gain >= MIN_GAIN:                              # ignore tiny or negative effects (already good habits)
            results.append((name, IDEAL[name], gain))     # remember this useful change
    return sorted(results, key=lambda r: r[2], reverse=True)  # biggest improvement first


def plan_for_goal(model, features, target):
    """
    WHAT:    Builds a step-by-step plan, using as few habit changes as possible, to reach a target average.
    PURPOSE: Answers "what must I change to reach X?"; it is the engine of goal mode.
    CALLED:  By show_goal_mode().
    METHOD:  Greedy search: each round applies the single change that helps most, until the target is reached.
    RETURNS: (current average, list of steps, final estimated average)
    """
    state = dict(features)                                # working copy that accumulates the changes
    current = predict_subjects(model, state).mean()       # starting estimate
    average = current                                     # estimate after the changes applied so far
    remaining = dict(IDEAL)                               # habits we have not changed yet
    plan = []                                             # list of (habit, old value, new value, average after)

    while average < target and remaining:                 # keep going until the goal is met or nothing is left to try
        names = list(remaining)                           # habits we can still change this round
        trials = []                                       # one trial student per habit
        for name in names:
            trial = dict(state)                           # copy the current state
            trial[name] = remaining[name]                 # move this habit to its ideal value
            trials.append(trial)
        new_avgs = predict_batch(model, trials).mean(axis=1).to_numpy()  # estimate all trials with ONE model call
        best_index = int(new_avgs.argmax())               # position of the highest result
        name = names[best_index]                          # the habit that helps most this round
        ideal_value = remaining[name]                     # its ideal value
        new_avg = new_avgs[best_index]                    # the average after applying it
        if new_avg - average < MIN_GAIN:                  # nothing helps enough any more -> stop searching
            break
        plan.append((name, state[name], ideal_value, new_avg))  # record the step
        state[name] = ideal_value                         # apply it for the next round
        average = new_avg                                 # update the running estimate
        del remaining[name]                               # never change the same habit twice
    return current, plan, average                         # hand the result back to show_goal_mode()


# =====================================================================
# 6. SCREENS - asking questions and showing results
# =====================================================================

def get_number(question, low, high):
    """
    WHAT:    Asks a question until the user types a number (or a clock time like 6:30) between low and high.
    PURPOSE: Prevents crashes and nonsense values (e.g. 40 sleep hours).
    CALLED:  By ask_student_features(), add_real_student() and show_goal_mode().
    """
    while True:                                           # keep asking until the answer is valid
        try:
            text = input(f"  {question} [{low}-{high}]: ").strip()  # read the answer as text, remove extra spaces
            if ":" in text:                               # the user typed a clock time such as 6:30
                hours, minutes = text.split(":")          # split it into hours and minutes
                value = int(hours) + int(minutes) / 60    # convert to decimal hours (6:30 -> 6.5)
            else:
                value = float(text)                       # otherwise treat it as a plain number (6.5, 7, 40...)
            if low <= value <= high:                      # accept it only inside the allowed range
                return value
        except ValueError:                                # the user typed letters instead of a number
            pass
        print(paint("    Please enter a valid number in the given range.", RED))  # explain and ask again


def ask_yes_no(question, default=False):
    """
    WHAT:    Asks a yes/no question; pressing Enter gives the default answer.
    PURPOSE: Quick confirmations without typing full words.
    CALLED:  By choose_student() and show_report().
    """
    hint = "Y/n" if default else "y/N"                    # the capital letter marks the default answer
    answer = input(f"  {question} [{hint}]: ").strip().lower()  # read and normalise the answer
    if answer == "":                                      # Enter alone = default
        return default
    return answer.startswith("y")                         # 'y' or 'yes' means yes, anything else means no


def ask_student_features():
    """
    WHAT:    Collects every habit of one student from the keyboard, with a progress counter.
    PURPOSE: Builds the input dictionary the model needs for a prediction.
    CALLED:  By choose_student() and add_real_student().
    """
    heading("STUDENT HABITS")
    total = len(FEATURES)                                 # how many questions there will be
    answers = {}                                          # collected answers: habit -> number
    # Loop over FEATURES, so new features added in the settings are asked automatically.
    for i, (name, (label, low, high)) in enumerate(FEATURES.items(), start=1):
        answers[name] = get_number(f"({i}/{total}) {label}", low, high)
    return answers


def choose_student(last_student):
    """
    WHAT:    Returns the habits to analyse: either the previous student again or a new one.
    PURPOSE: Lets you run the report, then goal mode, on the same student without retyping 8 answers.
    CALLED:  By menu options 1 and 2.
    """
    if last_student is not None and ask_yes_no("Use the same student data as last time?", default=True):
        return last_student                               # reuse the stored answers
    return ask_student_features()                         # otherwise ask again


def show_report(model, features):
    """
    WHAT:    Prints the average score, per-subject scores, weak subjects and routine advice.
    PURPOSE: The main output of the program.
    CALLED:  From menu option 1.
    """
    scores = predict_subjects(model, features)            # predicted score for each subject
    average = scores.mean()                               # estimated average score
    label, color = level_of(average)                      # readable level and its colour

    heading("RESULT")
    avg_text = f"{average:5.1f} / 100"                    # formatted average
    print(f"  Estimated average score : {paint(avg_text, BOLD + color)}  {paint(label, color)}")
    print(f"  {paint(bar(average), color)}")

    heading("SCORE PER SUBJECT")
    for subject, score in scores.items():                 # one line per subject: name, bar, number
        mark = paint("  <- weak", RED) if score < WEAK_BELOW else ""   # flag subjects under the weak limit
        print(f"  {subject:<12} {paint(bar(score), score_color(score))} {score:5.1f}{mark}")

    heading("WEAK SUBJECTS")
    weak = scores[scores < WEAK_BELOW].sort_values()      # weak subjects, weakest first
    if len(weak) > 0:
        for subject, score in weak.items():
            print(f"  - {subject} ({score:.1f})")
        print(paint("  Give these extra study blocks and review them first.", DIM))
    else:
        print(paint(f"  None. Lowest: {scores.idxmin()} ({scores.min():.1f}).", GREEN))

    improvements = find_improvements(model, features, average)  # best routine changes for this student
    heading("ROUTINE IMPROVEMENTS (biggest effect first)")
    if not improvements:
        print(paint("  Your routine is already close to ideal. Keep it up!", GREEN))
    for rank, (name, ideal_value, gain) in enumerate(improvements, start=1):
        gain_text = paint(f"+{gain:.1f} pts", GREEN)      # coloured gain
        print(f"  {rank}. {short(name)}: {features[name]:g} -> {ideal_value:g}   {gain_text}")
        print(paint(f"     Tip: {TIPS[name]}", DIM))

    print(paint("\n  Want a specific target score? Try Goal mode (option 2).", DIM))

    if HAS_PLOT:                                          # offer charts only if matplotlib is installed
        if ask_yes_no("Show charts?"):
            show_charts(scores, features, improvements)
    else:
        print(paint("  (Charts need: pip install matplotlib)", DIM))


def show_charts(scores, features, improvements):
    """
    WHAT:    Draws two charts: subject scores, and your habits compared with the ideal values.
    PURPOSE: A picture shows strengths and problems faster than a table.
    CALLED:  By show_report() when the user answers yes to "Show charts?".
    """
    needs_change = {name for name, _, _ in improvements}  # habits that find_improvements() marked as worth changing
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5)) # one window with two charts side by side

    # ---- Left chart: predicted score per subject (red = weak) ----
    colors = ["#e74c3c" if s < WEAK_BELOW else "#2ecc71" for s in scores]  # red for weak, green otherwise
    ax1.bar(scores.index, scores.values, color=colors)    # one bar per subject
    ax1.axhline(WEAK_BELOW, color="gray", linestyle="--", label=f"weak limit ({WEAK_BELOW})")  # reference line
    ax1.set_ylim(0, 100)                                  # scores always live between 0 and 100
    ax1.set_title("Predicted score per subject")
    ax1.legend()

    # ---- Right chart: each habit as a percentage of its ideal value ----
    names = list(IDEAL)                                   # habits, in the order of the settings
    ratios = [min(features[n] / IDEAL[n] * 100, 300) for n in names]  # 100% = exactly ideal (capped so one habit cannot squash the rest)
    colors2 = ["#f39c12" if n in needs_change else "#2ecc71" for n in names]  # orange = worth improving, green = fine
    ax2.barh([short(n) for n in names], ratios, color=colors2)  # horizontal bars, one per habit
    ax2.axvline(100, color="gray", linestyle="--")        # the "ideal" line
    for i, n in enumerate(names):                         # write the real numbers next to each bar
        ax2.text(ratios[i] + 4, i, f"{features[n]:g}  (ideal {IDEAL[n]:g})", va="center", fontsize=8)
    ax2.set_xlim(0, max(ratios + [100]) + 120)            # leave just enough room on the right for the text labels
    ax2.invert_yaxis()                                    # first habit at the top
    ax2.set_title("Your habits as % of ideal (orange = worth improving)")

    fig.tight_layout()                                    # avoid overlapping labels
    fig.savefig(CHART_FILE, dpi=120)                      # also save the picture as a file
    print(paint(f"  Chart saved as {CHART_FILE}. Close the chart window to continue.", DIM))
    plt.show()                                            # open the window (the program waits until it is closed)


def show_goal_mode(model, features):
    """
    WHAT:    Asks for a target average and prints the smallest set of habit changes that should reach it.
    PURPOSE: Turns the estimator into a planner: "I want 85, what must I change?"
    CALLED:  From menu option 2.
    """
    heading("GOAL MODE")
    target = get_number("Target average score", 0, 100)   # the score the student wants
    current, plan, final = plan_for_goal(model, features, target)  # let the planner search for changes

    print(f"\n  Current estimate : {current:.1f}")
    print(f"  Your target      : {target:g}")

    if current >= target:                                 # nothing to change
        print(paint("\n  You are already at or above your target. Keep your routine!", GREEN))
        return

    heading("PLAN (fewest changes, biggest effect first)")
    for step, (name, old, new, avg_after) in enumerate(plan, start=1):
        print(f"  Step {step}: {short(name)}  {old:g} -> {new:g}   estimated average becomes {avg_after:.1f}")
        print(paint(f"          Tip: {TIPS[name]}", DIM))

    if final >= target:                                   # the plan is enough
        print(paint(f"\n  Target reachable with {len(plan)} change(s).", GREEN))
    else:                                                 # even all useful changes are not enough
        print(paint(f"\n  Habit changes alone are not enough. Best estimate: {final:.1f}.", YELLOW))
        print(paint("  Lower the target, or add real data so the model knows more about you.", DIM))
    print(paint("  These are model estimates, not guarantees.", DIM))


def show_feature_importance(model):
    """
    WHAT:    Shows which habits influence the predicted scores most, across all students.
    PURPOSE: Helps you understand WHAT the model learned and where changes matter most.
    CALLED:  From menu option 3.
    """
    heading("WHAT AFFECTS SCORES MOST?")
    importances = pd.Series(model.feature_importances_, index=list(FEATURES)).sort_values(ascending=False)  # trees report how useful each habit was
    top = importances.max()                               # the strongest habit fills the whole bar
    for name, value in importances.items():
        print(f"  {short(name):<14} {paint(bar(value, top), CYAN)} {value * 100:5.1f}%")
    print(paint("\n  Higher % = this habit moves the predicted scores more.", DIM))
    print(paint("  It describes the data the model learned from, so real data gives real insight.", DIM))


def save_student_row(habits, scores):
    """
    WHAT:    Appends one real student (habits + real subject scores) as a new line of the CSV.
    PURPOSE: Shared by the terminal menu and the GUI, so both expand the model in exactly the same way.
    CALLED:  By add_real_student() (terminal) and by the GUI's "Add student" page.
    """
    row = dict(habits)                                    # start from the habits (copy, original stays untouched)
    row.update(scores)                                    # add the real score of every subject
    row["average_score"] = round(float(np.mean([scores[s] for s in SUBJECTS])), 1)  # compute the average like the CSV does
    columns = list(FEATURES) + list(SUBJECTS) + ["average_score"]  # keep the CSV column order unchanged
    pd.DataFrame([row])[columns].to_csv(CSV_FILE, mode="a", header=False, index=False)  # append one line


def add_real_student():
    """
    WHAT:    Asks for a real student's habits AND real subject scores, then appends them to the CSV.
    PURPOSE: This is how the model "expands": more real data = better predictions after retraining.
    CALLED:  From menu option 4.
    """
    habits = ask_student_features()                       # the habits of the new student
    heading("REAL SCORES")
    scores = {subject: get_number(f"Real score in {subject}", 0, 100) for subject in SUBJECTS}  # real score per subject
    save_student_row(habits, scores)                      # write the new line to the CSV
    print(paint("\n  Student saved to the CSV. Retraining the model...", GREEN))


# =====================================================================
# 7. MAIN - program flow
# =====================================================================

def main():
    """
    WHAT:    Prepares the terminal, loads data, gets a model and runs the menu loop.
    PURPOSE: Connects all the parts above in the right order.
    CALLED:  Automatically when the file is run (see the last lines).
    """
    setup_terminal()                                      # step 0: console colours and encoding
    show_banner()                                         # title box
    df = load_or_create_data()                            # step 1: get the data
    model = load_or_train_model(df)                       # step 2: load the saved model or learn a new one
    student = None                                        # last student entered (so modes can reuse it)

    while True:                                           # step 3: menu until the user quits
        show_menu()
        choice = input("\n  Choose 1-5: ").strip()        # read the choice and remove stray spaces
        if choice == "1":
            student = choose_student(student)             # ask the habits (or reuse the last ones)
            show_report(model, student)                   # full report with advice and optional charts
        elif choice == "2":
            student = choose_student(student)             # same student data, different question
            show_goal_mode(model, student)                # plan to reach a target score
        elif choice == "3":
            show_feature_importance(model)                # what matters most overall
        elif choice == "4":
            add_real_student()                            # save the new real record
            model = load_or_train_model(load_or_create_data())  # the data changed, so a new model is trained and saved
        elif choice == "5":
            print(paint("\n  Goodbye, and good luck with your studies!", CYAN))
            break                                         # leave the loop and end the program
        else:
            print(paint("  Please type a number from 1 to 5.", RED))  # invalid choice, show the menu again


if __name__ == "__main__":                                # True only when run directly, not when imported
    try:
        main()
    except (KeyboardInterrupt, EOFError):                 # Ctrl+C or closed input: exit politely instead of a traceback
        print("\n  Goodbye!")
