"""
Student Score Predictor - Graphical Interface
=============================================
A modern desktop window on top of the prediction engine in student_score_predictor.py.

  Predict      8 sliders -> results update LIVE: average, subject bars, weak subjects, best improvements
  Goal mode    pick a target average -> a step-by-step plan of habit changes
  Charts       subject scores, habits vs ideal, what matters most
  Add student  save a real student (habits + real scores) to the CSV and retrain the model

How to run:   python student_gui.py          (keep it in the SAME folder as student_score_predictor.py)
Needs:        pip install customtkinter pandas numpy scikit-learn matplotlib
"""

import os                                                   # os: change to the script folder so the CSV/model are found
import sys                                                  # sys: exit with a clear message if a library is missing
from functools import lru_cache                             # lru_cache: create each font only once

try:                                                        # CustomTkinter gives the modern rounded look
    import customtkinter as ctk
except ImportError:
    sys.exit("This interface needs CustomTkinter. Install it with:  pip install customtkinter")

import pandas as pd                                         # pandas: sorting the feature importances
from matplotlib.figure import Figure                        # Figure: the chart canvas (no pop-up window, so it embeds cleanly)
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # glue that displays a matplotlib Figure inside Tkinter

import student_score_predictor as eng                       # the ENGINE: data, model, predictions, advice, goal planner

# =====================================================================
# 1. SETTINGS - look and behaviour of the sliders
# =====================================================================

# Starting value of every slider (any habit missing here starts in the middle of its range).
DEFAULTS = {"sleep_hours": 7, "study_hours": 3, "attendance": 80, "phone_hours": 4,
            "travel_hours": 1, "wake_up_hour": 7.5, "exercise_days": 3, "stress_level": 5}
# Slider step size (any habit missing here uses 1).
STEPS = {"sleep_hours": 0.5, "study_hours": 0.5, "attendance": 1, "phone_hours": 0.5,
         "travel_hours": 0.5, "wake_up_hour": 0.25, "exercise_days": 1, "stress_level": 1}
# Text added after the number (any habit missing here has no unit).
UNITS = {"sleep_hours": " h", "study_hours": " h", "attendance": " %", "phone_hours": " h",
         "travel_hours": " h", "exercise_days": " days", "stress_level": " /10"}

# Colours as (light mode, dark mode) pairs: CustomTkinter picks the right one automatically.
GOOD = ("#1e8e3e", "#2ecc71")                               # green: good / fine
WARN = ("#b26a00", "#f5a623")                               # orange: borderline / worth improving
BAD = ("#c62828", "#ff5c5c")                                # red: weak / at risk
ACCENT = ("#1f6aa5", "#4da3ff")                             # blue: highlights
MUTED = ("gray40", "gray65")                                # grey: secondary text
HEX_GOOD, HEX_WARN, HEX_BAD, HEX_ACCENT = "#2ecc71", "#f5a623", "#ff5c5c", "#4da3ff"  # single colours for matplotlib

PAGES = ["Predict", "Goal mode", "Charts", "Add student"]   # sidebar order
MAX_TIPS = 3                                                # how many improvements the Predict page lists


# =====================================================================
# 2. SMALL HELPERS
# =====================================================================

@lru_cache(maxsize=None)
def font(size, bold=False):
    """
    WHAT:    Returns a font of the given size (bold or normal), creating each one only once.
    PURPOSE: Keeps text styles consistent and avoids creating hundreds of identical font objects.
    CALLED:  Every time a label or button is created (always after the main window exists).
    """
    return ctk.CTkFont(size=size, weight="bold" if bold else "normal")


def card(master):
    """
    WHAT:    Creates a rounded panel.
    PURPOSE: The building block of the layout: every group of widgets sits on a card.
    CALLED:  By every page when building its layout.
    """
    return ctk.CTkFrame(master, corner_radius=14)


def format_value(name, value):
    """
    WHAT:    Turns a slider value into readable text (7.5 -> '7:30' for wake-up time, 4 -> '4 h' for others).
    PURPOSE: People read '7:30', not '7.5'.
    CALLED:  By the sliders, the plan steps and the "Add student" summary.
    """
    if name == "wake_up_hour":                              # clock times need hours and minutes
        hours = int(value)                                  # whole hours
        minutes = int(round((value - hours) * 60))          # remaining fraction converted to minutes
        return f"{hours}:{minutes:02d}"                     # e.g. 7:30
    return f"{value:g}{UNITS.get(name, '')}"                # number without useless '.0', plus its unit


def score_color(score):
    """
    WHAT:    Chooses green / orange / red for a score.
    PURPOSE: Colour tells the story at a glance: red = weak.
    CALLED:  By the Predict and Goal pages.
    """
    return GOOD if score >= 70 else WARN if score >= eng.WEAK_BELOW else BAD


def level_of(average):
    """
    WHAT:    Converts an average score into a label and a colour.
    PURPOSE: The word "Good" is easier to understand than 72.8.
    CALLED:  By the Predict page.
    """
    if average >= 85:
        return "Excellent", GOOD
    if average >= 70:
        return "Good", GOOD
    if average >= eng.WEAK_BELOW:
        return "Pass", WARN
    return "At risk", BAD


# =====================================================================
# 3. PAGES - each page is a frame; the App shows one at a time
# =====================================================================

class PredictPage(ctk.CTkFrame):
    """
    WHAT:    Sliders on the left, live results on the right.
    PURPOSE: The main screen: move a habit and instantly see what happens to the scores.
    CALLED:  Shown first; the sliders' values are shared with all other pages through app.habits.
    """

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")    # invisible frame: only the cards inside are visible
        self.app = app                                      # the App gives us the model and the shared habits
        self.after_id = None                                # id of the scheduled refresh (used for debouncing)
        self.sliders, self.value_labels = {}, {}            # widgets per habit, to update them later
        self.grid_columnconfigure(0, weight=5, uniform="cols")  # left column (sliders); "uniform" fixes the 5:6 ratio
        self.grid_columnconfigure(1, weight=6, uniform="cols")  # right column (results), a bit wider
        self.grid_rowconfigure(0, weight=1)                 # both columns fill the full height
        self.build_inputs()                                 # create the sliders
        self.build_results()                                # create the result widgets
        self.refresh()                                      # fill them with the first prediction

    def build_inputs(self):
        """Creates one slider per habit, from the FEATURES settings of the engine (new features appear automatically)."""
        box = card(self)                                    # panel for all sliders
        box.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ctk.CTkLabel(box, text="Your habits", font=font(20, True)).pack(anchor="w", padx=18, pady=(14, 0))
        ctk.CTkLabel(box, text="Move a slider: the results update instantly.",
                     font=font(12), text_color=MUTED).pack(anchor="w", padx=18, pady=(0, 4))

        for name, (_label, low, high) in eng.FEATURES.items():   # one block per habit
            row = ctk.CTkFrame(box, fg_color="transparent")      # block holding label, value and slider
            row.pack(fill="x", padx=18, pady=(5, 0))
            row.grid_columnconfigure(0, weight=1)                # the label column takes the free space
            ideal = f"   (ideal {format_value(name, eng.IDEAL[name])})" if name in eng.IDEAL else ""
            ctk.CTkLabel(row, text=eng.short(name) + ideal, font=font(13), anchor="w").grid(row=0, column=0, sticky="w")
            value_label = ctk.CTkLabel(row, text="", font=font(14, True))   # shows the current value, coloured later
            value_label.grid(row=0, column=1, sticky="e")
            steps = max(1, round((high - low) / STEPS.get(name, 1)))        # number of slider positions
            slider = ctk.CTkSlider(row, from_=low, to=high, number_of_steps=steps,
                                   command=lambda value, n=name: self.on_slider(n, value))  # n=name freezes the habit for this slider
            slider.set(self.app.habits[name])                    # start at the shared value
            slider.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 4))
            self.sliders[name], self.value_labels[name] = slider, value_label

    def build_results(self):
        """Creates the three result cards: average, subjects, improvements."""
        side = ctk.CTkFrame(self, fg_color="transparent")    # container for the three cards
        side.grid(row=0, column=1, sticky="nsew")
        side.grid_columnconfigure(0, weight=1)
        side.grid_rowconfigure(2, weight=1)                  # the bottom card takes the leftover height

        # ---- Card 1: the big average ----
        top = card(side)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ctk.CTkLabel(top, text="Estimated average score", font=font(13), text_color=MUTED).pack(anchor="w", padx=18, pady=(12, 0))
        line = ctk.CTkFrame(top, fg_color="transparent")
        line.pack(fill="x", padx=18)
        self.avg_label = ctk.CTkLabel(line, text="--", font=font(50, True))      # the big number
        self.avg_label.pack(side="left")
        self.level_label = ctk.CTkLabel(line, text="", font=font(18, True))      # Excellent / Good / Pass / At risk
        self.level_label.pack(side="left", padx=14, pady=(16, 0))
        self.avg_bar = ctk.CTkProgressBar(top, height=14)                        # the same number as a bar
        self.avg_bar.pack(fill="x", padx=18, pady=(0, 14))

        # ---- Card 2: one bar per subject ----
        mid = card(side)
        mid.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ctk.CTkLabel(mid, text="Predicted score per subject", font=font(15, True)).pack(anchor="w", padx=18, pady=(12, 4))
        self.subject_rows = {}                               # subject -> (bar, score label, "WEAK" flag)
        for subject in eng.SUBJECTS:
            row = ctk.CTkFrame(mid, fg_color="transparent")
            row.pack(fill="x", padx=18, pady=2)
            row.grid_columnconfigure(1, weight=1)            # the bar stretches
            ctk.CTkLabel(row, text=subject, width=96, anchor="w", font=font(13)).grid(row=0, column=0)
            bar = ctk.CTkProgressBar(row, height=10)
            bar.grid(row=0, column=1, sticky="ew", padx=10)
            score_label = ctk.CTkLabel(row, text="", width=44, font=font(13, True))
            score_label.grid(row=0, column=2)
            flag = ctk.CTkLabel(row, text="", width=50, font=font(11, True))
            flag.grid(row=0, column=3)
            self.subject_rows[subject] = (bar, score_label, flag)
        self.weak_label = ctk.CTkLabel(mid, text="", font=font(12), anchor="w", justify="left", wraplength=470)  # sentence naming the weak subjects (wraps if long)
        self.weak_label.pack(anchor="w", padx=18, pady=(4, 12))

        # ---- Card 3: the best routine changes ----
        bottom = card(side)
        bottom.grid(row=2, column=0, sticky="nsew")
        bottom.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(bottom, text="Best routine changes", font=font(15, True)).grid(row=0, column=0, sticky="w", padx=18, pady=(12, 2))
        self.tip_rows = []                                   # each: (frame, title, gain, tip)
        for i in range(MAX_TIPS):
            frame = ctk.CTkFrame(bottom, fg_color="transparent")
            frame.grid_columnconfigure(0, weight=1)
            title = ctk.CTkLabel(frame, text="", font=font(13, True), anchor="w")
            title.grid(row=0, column=0, sticky="w")
            gain = ctk.CTkLabel(frame, text="", font=font(13, True), text_color=GOOD)
            gain.grid(row=0, column=1, sticky="e")
            tip = ctk.CTkLabel(frame, text="", font=font(12), text_color=MUTED, anchor="w", justify="left", wraplength=430)
            tip.grid(row=1, column=0, columnspan=2, sticky="w")
            frame.grid(row=i + 1, column=0, sticky="ew", padx=18, pady=3)    # fixed row, so the order never changes
            frame.grid_remove()                              # hidden until there is something to show
            self.tip_rows.append((frame, title, gain, tip))
        self.tip_message = ctk.CTkLabel(bottom, text="", font=font(13), anchor="w", justify="left", wraplength=430)  # "already ideal" / "and N more"
        self.tip_message.grid(row=MAX_TIPS + 1, column=0, sticky="w", padx=18, pady=(2, 10))

    def on_slider(self, name, value):
        """Called by a slider while it moves: stores the value, updates its label and schedules a refresh."""
        value = round(float(value), 2)                       # tidy the float (7.4999999 -> 7.5)
        self.app.habits[name] = value                        # share the value with all pages
        self.value_labels[name].configure(text=format_value(name, value))  # instant feedback
        if self.after_id is not None:                        # a refresh is already waiting...
            self.after_cancel(self.after_id)                 # ...cancel it, only the last slider position matters
        self.after_id = self.after(80, self.refresh)         # recompute 80 ms after the slider stops moving

    def refresh(self):
        """Predicts with the current habits and updates every result widget."""
        self.after_id = None                                 # nothing is waiting any more
        habits = self.app.habits
        scores = eng.predict_subjects(self.app.model, habits)            # score of each subject
        average = float(scores.mean())                                   # estimated average
        improvements = eng.find_improvements(self.app.model, habits, average)  # (habit, ideal, gain), best first

        label, color = level_of(average)                     # words + colour for the average
        self.avg_label.configure(text=f"{average:.1f}", text_color=color)
        self.level_label.configure(text=label, text_color=color)
        self.avg_bar.configure(progress_color=color)
        self.avg_bar.set(min(max(average / 100, 0), 1))      # clamp to 0..1 as required by the progress bar

        weak = []                                            # subjects below the weak limit
        for subject, score in scores.items():
            bar, score_label, flag = self.subject_rows[subject]
            bar.configure(progress_color=score_color(score))
            bar.set(min(max(score / 100, 0), 1))
            score_label.configure(text=f"{score:.1f}")
            is_weak = score < eng.WEAK_BELOW
            flag.configure(text="WEAK" if is_weak else "", text_color=BAD)
            if is_weak:
                weak.append(subject)
        if weak:
            self.weak_label.configure(text="Weak subjects: " + ", ".join(weak) + "  ->  give them extra study time.", text_color=BAD)
        else:
            self.weak_label.configure(text="No weak subjects. Keep it up!", text_color=GOOD)

        needs_change = {name for name, _ideal, _gain in improvements}      # habits worth improving
        for name, value_label in self.value_labels.items():  # orange value = this habit could be better
            value_label.configure(text=format_value(name, habits[name]), text_color=WARN if name in needs_change else GOOD)

        for i, (frame, title, gain, tip) in enumerate(self.tip_rows):      # fill the improvement rows
            if i < len(improvements):
                name, ideal, gain_value = improvements[i]
                title.configure(text=f"{eng.short(name)}:  {format_value(name, habits[name])}  →  {format_value(name, ideal)}")
                gain.configure(text=f"+{gain_value:.1f} pts")
                tip.configure(text=eng.TIPS[name])
                frame.grid()                                 # show the row (grid_remove remembered its place)
            else:
                frame.grid_remove()                          # hide unused rows
        if not improvements:
            self.tip_message.configure(text="Your routine is already close to ideal.", text_color=GOOD)
        elif len(improvements) > MAX_TIPS:
            self.tip_message.configure(text=f"...and {len(improvements) - MAX_TIPS} smaller change(s). Try Goal mode for a full plan.", text_color=MUTED)
        else:
            self.tip_message.configure(text="", text_color=MUTED)

    def on_show(self):
        """Called by the App when this page becomes visible; nothing to refresh because sliders are live."""
        return


class GoalPage(ctk.CTkFrame):
    """
    WHAT:    Choose a target average; get the fewest habit changes that should reach it.
    PURPOSE: Turns the estimator into a planner ("I want 85, what must I change?").
    CALLED:  From the sidebar; uses the habits set on the Predict page.
    """

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.grid_columnconfigure(0, weight=2, uniform="cols")  # left: target controls (fixed 2:5 ratio)
        self.grid_columnconfigure(1, weight=5, uniform="cols")  # right: the plan
        self.grid_rowconfigure(0, weight=1)

        left = card(self)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ctk.CTkLabel(left, text="Goal mode", font=font(20, True)).pack(anchor="w", padx=18, pady=(14, 0))
        ctk.CTkLabel(left, text="Pick the average score you want. The planner searches for the fewest habit changes "
                                "that should get you there, starting from the habits on the Predict page.",
                     font=font(12), text_color=MUTED, wraplength=215, justify="left").pack(anchor="w", padx=18, pady=(2, 18))
        ctk.CTkLabel(left, text="Target average", font=font(13), text_color=MUTED).pack(anchor="w", padx=18)
        self.target_label = ctk.CTkLabel(left, text="80", font=font(54, True), text_color=ACCENT)
        self.target_label.pack(anchor="w", padx=18)
        self.target_slider = ctk.CTkSlider(left, from_=0, to=100, number_of_steps=100, command=self.on_target)
        self.target_slider.set(80)
        self.target_slider.pack(fill="x", padx=18, pady=(4, 18))
        ctk.CTkButton(left, text="Build my plan", height=42, font=font(15, True), command=self.build_plan).pack(fill="x", padx=18)

        right = card(self)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        self.summary = ctk.CTkLabel(right, text="Press \"Build my plan\" to see the steps.", font=font(15, True),
                                    text_color=MUTED, anchor="w", justify="left", wraplength=640)
        self.summary.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 6))
        self.steps_frame = ctk.CTkScrollableFrame(right, fg_color="transparent")    # scrolls when there are many steps
        self.steps_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        self.steps_frame.grid_columnconfigure(0, weight=1)

    def on_target(self, value):
        """Called while the target slider moves: shows the chosen number."""
        self.target_label.configure(text=f"{round(value)}")

    def build_plan(self):
        """Asks the engine for a plan and draws one card per step."""
        target = round(self.target_slider.get())             # the wanted average
        habits = self.app.habits                             # habits from the Predict page
        current, plan, final = eng.plan_for_goal(self.app.model, habits, target)   # the engine searches the plan

        for child in self.steps_frame.winfo_children():      # remove the previous plan
            child.destroy()

        if current >= target:                                # nothing to do
            self.summary.configure(text=f"Already there: your current estimate is {current:.1f}, target {target}.", text_color=GOOD)
            return
        if final >= target:                                  # the plan is enough
            self.summary.configure(text=f"Reachable with {len(plan)} change(s): from {current:.1f} to about {final:.1f}.", text_color=GOOD)
        else:                                                # even all useful changes are not enough
            self.summary.configure(text=f"Habit changes alone reach about {final:.1f}, short of {target}. "
                                        f"Lower the target or add real data to the model.", text_color=WARN)

        for step, (name, old, new, avg_after) in enumerate(plan, start=1):   # one card per step
            box = ctk.CTkFrame(self.steps_frame, corner_radius=12)
            box.grid(row=step - 1, column=0, sticky="ew", pady=4, padx=4)
            box.grid_columnconfigure(1, weight=1)
            badge = ctk.CTkFrame(box, width=36, height=36, corner_radius=18, fg_color=ACCENT)   # the circle
            badge.grid(row=0, column=0, rowspan=2, padx=12, pady=12)
            badge.grid_propagate(False)                      # keep the circle size even though a label is inside
            ctk.CTkLabel(badge, text=str(step), text_color="white", font=font(14, True)).place(relx=0.5, rely=0.5, anchor="center")
            ctk.CTkLabel(box, text=f"{eng.short(name)}:  {format_value(name, old)}  →  {format_value(name, new)}",
                         font=font(14, True), anchor="w").grid(row=0, column=1, sticky="w", pady=(10, 0))
            ctk.CTkLabel(box, text=eng.TIPS[name], font=font(12), text_color=MUTED, anchor="w", justify="left",
                         wraplength=360).grid(row=1, column=1, sticky="w", pady=(0, 10))
            result = ctk.CTkFrame(box, fg_color="transparent")             # estimated average after this step
            result.grid(row=0, column=2, rowspan=2, padx=14)
            ctk.CTkLabel(result, text=f"{avg_after:.1f}", font=font(22, True), text_color=score_color(avg_after)).pack()
            ctk.CTkLabel(result, text="average after", font=font(11), text_color=MUTED).pack()

    def on_show(self):
        """Called when the page becomes visible; the old plan may be outdated, so we keep it until the user rebuilds."""
        return


class ChartsPage(ctk.CTkFrame):
    """
    WHAT:    Three matplotlib charts inside the window, switched with a segmented button.
    PURPOSE: A picture shows strengths and problems faster than numbers.
    CALLED:  From the sidebar; redrawn whenever the page opens or the theme changes.
    """

    VIEWS = ["Subjects", "Habits vs ideal", "What matters most"]   # one entry per chart

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.selector = ctk.CTkSegmentedButton(self, values=self.VIEWS, command=lambda _value: self.draw())  # tabs
        self.selector.set(self.VIEWS[0])
        self.selector.grid(row=0, column=0, sticky="w", pady=(0, 10))
        holder = card(self)
        holder.grid(row=1, column=0, sticky="nsew")
        self.figure = Figure(figsize=(8, 5), dpi=100, layout="tight")  # 'tight' re-fits the labels when the window is resized
        self.canvas = FigureCanvasTkAgg(self.figure, master=holder)    # displays the figure inside the card
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def on_show(self):
        """Called when the page becomes visible: draw with the latest habits."""
        self.draw()

    def draw(self):
        """Redraws the selected chart using the current habits, model and theme colours."""
        dark = ctk.get_appearance_mode() == "Dark"          # the chart must match the window theme
        bg = "#2b2b2b" if dark else "#dbdbdb"               # same grey as the card behind it
        fg = "#e8e8e8" if dark else "#1a1a1a"               # readable text colour
        self.figure.clear()                                 # remove the previous chart
        self.figure.patch.set_facecolor(bg)
        ax = self.figure.add_subplot(111)                   # one big plot area
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg)                           # axis numbers and labels
        for spine in ax.spines.values():                    # the box around the plot
            spine.set_color(fg)

        view = self.selector.get()                          # which chart is selected
        if view == self.VIEWS[0]:
            self.draw_subjects(ax, fg, bg)
        elif view == self.VIEWS[1]:
            self.draw_habits(ax, fg)
        else:
            self.draw_importance(ax, fg)
        self.canvas.draw_idle()                             # ask Tk to repaint the canvas

    def draw_subjects(self, ax, fg, bg):
        """Bars with the predicted score of each subject; weak subjects are red."""
        scores = eng.predict_subjects(self.app.model, self.app.habits)
        colors = [HEX_BAD if s < eng.WEAK_BELOW else HEX_GOOD for s in scores]
        bars = ax.bar(scores.index, scores.values, color=colors)
        ax.axhline(eng.WEAK_BELOW, color="gray", linestyle="--", label=f"weak limit ({eng.WEAK_BELOW})")
        ax.set_ylim(0, 100)
        ax.set_title("Predicted score per subject", color=fg)
        ax.legend(facecolor=bg, labelcolor=fg, edgecolor=fg)
        for rect, value in zip(bars, scores.values):        # write the number above each bar
            ax.text(rect.get_x() + rect.get_width() / 2, value + 1.5, f"{value:.1f}", ha="center", color=fg)

    def draw_habits(self, ax, fg):
        """Each habit as a percentage of its ideal value; orange = the model says it is worth improving."""
        habits = self.app.habits
        average = float(eng.predict_subjects(self.app.model, habits).mean())
        needs_change = {name for name, _i, _g in eng.find_improvements(self.app.model, habits, average)}
        names = list(eng.IDEAL)
        ratios = [min(habits[n] / eng.IDEAL[n] * 100, 300) for n in names]   # capped so one habit cannot squash the others
        colors = [HEX_WARN if n in needs_change else HEX_GOOD for n in names]
        ax.barh([eng.short(n) for n in names], ratios, color=colors)
        ax.axvline(100, color="gray", linestyle="--")       # the ideal line
        for i, n in enumerate(names):                       # real numbers next to the bars
            ax.text(ratios[i] + 4, i, f"{format_value(n, habits[n])}  (ideal {format_value(n, eng.IDEAL[n])})",
                    va="center", fontsize=9, color=fg)
        ax.set_xlim(0, max(ratios + [100]) + 140)
        ax.invert_yaxis()                                   # first habit at the top
        ax.set_title("Your habits as % of ideal  (orange = worth improving)", color=fg)

    def draw_importance(self, ax, fg):
        """How much each habit matters to the model overall (feature importance)."""
        importances = pd.Series(self.app.model.feature_importances_, index=list(eng.FEATURES)).sort_values()
        ax.barh([eng.short(n) for n in importances.index], importances.values * 100, color=HEX_ACCENT)
        for i, value in enumerate(importances.values):
            ax.text(value * 100 + 0.5, i, f"{value * 100:.1f}%", va="center", color=fg, fontsize=9)
        ax.set_xlim(0, importances.max() * 100 * 1.15)
        ax.set_title("What matters most to the model (all students)", color=fg)


class AddStudentPage(ctk.CTkFrame):
    """
    WHAT:    Saves a real student (habits from the sliders + real scores typed here) and retrains the model.
    PURPOSE: This is how the model grows: more real data = better predictions.
    CALLED:  From the sidebar.
    """

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        box = card(self)
        box.pack(fill="both", expand=True)
        ctk.CTkLabel(box, text="Add a real student", font=font(20, True)).pack(anchor="w", padx=22, pady=(16, 0))
        ctk.CTkLabel(box, text="1)  Set the student's habits with the sliders on the Predict page.\n"
                               "2)  Type the student's real scores below.\n"
                               "3)  Save: the line is added to the CSV and the model retrains right away.",
                     font=font(13), text_color=MUTED, justify="left").pack(anchor="w", padx=22, pady=(2, 12))
        self.habit_summary = ctk.CTkLabel(box, text="", font=font(12), anchor="w", justify="left", wraplength=760, text_color=ACCENT)
        self.habit_summary.pack(anchor="w", padx=22, pady=(0, 12))
        self.entries = {}                                    # subject -> text box
        for subject in eng.SUBJECTS:
            row = ctk.CTkFrame(box, fg_color="transparent")
            row.pack(anchor="w", padx=22, pady=4)
            ctk.CTkLabel(row, text=subject, width=120, anchor="w", font=font(14)).pack(side="left")
            entry = ctk.CTkEntry(row, width=130, placeholder_text="0 - 100")
            entry.pack(side="left")
            self.entries[subject] = entry
        self.save_button = ctk.CTkButton(box, text="Save and retrain", height=42, width=220, font=font(15, True), command=self.save)
        self.save_button.pack(anchor="w", padx=22, pady=(18, 6))
        self.status = ctk.CTkLabel(box, text="", font=font(13), anchor="w")
        self.status.pack(anchor="w", padx=22)

    def on_show(self):
        """Called when the page opens: shows which habits will be saved."""
        habits = self.app.habits
        text = "Habits that will be saved:   " + "  |  ".join(f"{eng.short(n)} {format_value(n, habits[n])}" for n in eng.FEATURES)
        self.habit_summary.configure(text=text)

    def save(self):
        """Validates the scores, appends the student to the CSV and retrains the model."""
        scores = {}
        for subject, entry in self.entries.items():
            try:
                value = float(entry.get().replace(",", "."))  # accept 7,5 as well as 7.5
            except ValueError:
                value = -1                                    # force the error message below
            if not 0 <= value <= 100:
                self.status.configure(text=f"Please type a score from 0 to 100 for {subject}.", text_color=BAD)
                return                                        # stop: nothing is saved
            scores[subject] = value
        self.save_button.configure(state="disabled")          # prevent double clicks while training
        self.status.configure(text="Saving and retraining the model...", text_color=MUTED)
        self.update()                                         # repaint now, because training blocks the window for a moment
        eng.save_student_row(self.app.habits, scores)         # append the line to the CSV
        self.app.reload_model()                               # retrain on the bigger CSV and refresh every page
        for entry in self.entries.values():                   # empty the boxes for the next student
            entry.delete(0, "end")
        rows = eng.MODEL_INFO.get("rows", "?")
        self.status.configure(text=f"Saved. The model now learns from {rows} students.", text_color=GOOD)
        self.save_button.configure(state="normal")


# =====================================================================
# 4. THE APP WINDOW - sidebar, page switching, theme, model
# =====================================================================

class App(ctk.CTk):
    """
    WHAT:    The main window: a sidebar for navigation and a stack of pages.
    PURPOSE: Connects the engine (model, data) with the pages and shares the habit values between them.
    CALLED:  Created once by main().
    """

    def __init__(self):
        super().__init__()
        self.title("Student Score Predictor")
        self.geometry("1180x720")                            # comfortable size for 1366x768 screens and larger
        self.minsize(1040, 660)
        self.grid_columnconfigure(1, weight=1)               # column 0 = sidebar, column 1 = pages
        self.grid_rowconfigure(0, weight=1)

        # Shared state: the model and the habit values that every page reads.
        self.model = eng.load_or_train_model(eng.load_or_create_data())
        self.habits = {name: float(DEFAULTS.get(name, (low + high) / 2)) for name, (_l, low, high) in eng.FEATURES.items()}

        self.build_sidebar()
        self.main = ctk.CTkFrame(self, fg_color="transparent")  # area where the pages live
        self.main.grid(row=0, column=1, sticky="nsew", padx=18, pady=18)
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(0, weight=1)
        self.pages = {                                       # name -> page object (all stacked in the same grid cell)
            "Predict": PredictPage(self.main, self),
            "Goal mode": GoalPage(self.main, self),
            "Charts": ChartsPage(self.main, self),
            "Add student": AddStudentPage(self.main, self),
        }
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")
        self.update_status()
        self.show_page("Predict")                            # start on the main screen

    def build_sidebar(self):
        """Creates the left navigation bar with the page buttons, theme switch and model status."""
        side = ctk.CTkFrame(self, width=230, corner_radius=0)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)                           # keep the width fixed
        ctk.CTkLabel(side, text="Score\nPredictor", font=font(28, True), justify="left").pack(anchor="w", padx=22, pady=(26, 2))
        ctk.CTkLabel(side, text="Habits in, scores out", font=font(12), text_color=MUTED).pack(anchor="w", padx=22, pady=(0, 24))
        self.nav_buttons = {}
        for name in PAGES:                                   # one button per page
            button = ctk.CTkButton(side, text=name, anchor="w", height=42, corner_radius=10, font=font(14, True),
                                   fg_color="transparent", text_color=("gray10", "gray90"), hover_color=("gray75", "gray28"),
                                   command=lambda n=name: self.show_page(n))  # n=name freezes the page for this button
            button.pack(fill="x", padx=14, pady=3)
            self.nav_buttons[name] = button
        self.status_label = ctk.CTkLabel(side, text="", font=font(11), text_color=MUTED, justify="left", anchor="w")
        self.status_label.pack(side="bottom", anchor="w", padx=22, pady=(0, 20))
        self.theme_switch = ctk.CTkSwitch(side, text="Dark mode", command=self.toggle_theme)
        self.theme_switch.select()                           # the app starts in dark mode
        self.theme_switch.pack(side="bottom", anchor="w", padx=22, pady=(0, 16))

    def show_page(self, name):
        """Brings one page to the front and highlights its sidebar button."""
        self.pages[name].tkraise()                           # put it on top of the other pages
        self.pages[name].on_show()                           # let the page refresh itself
        for page_name, button in self.nav_buttons.items():   # highlight the active button only
            button.configure(fg_color=("gray78", "gray25") if page_name == name else "transparent")

    def toggle_theme(self):
        """Switches between dark and light mode and redraws the charts in matching colours."""
        ctk.set_appearance_mode("dark" if self.theme_switch.get() == 1 else "light")
        self.after(150, self.pages["Charts"].draw)           # wait a moment so the widgets have the new colours first

    def update_status(self):
        """Shows how the model was obtained and how accurate it is."""
        info = eng.MODEL_INFO
        self.status_label.configure(text=f"Model {info.get('source', '?')}\n{info.get('rows', '?')} students\n"
                                         f"error ~ {info.get('mae', 0):.1f} pts | R2 {info.get('r2', 0):.2f}")

    def reload_model(self):
        """Reloads the CSV, retrains (or loads) the model and refreshes every page that shows predictions."""
        self.model = eng.load_or_train_model(eng.load_or_create_data())
        self.update_status()
        self.pages["Predict"].refresh()
        self.pages["Charts"].draw()


def main():
    """
    WHAT:    Starts the application.
    PURPOSE: Single entry point.
    CALLED:  When the file is run directly.
    """
    os.chdir(os.path.dirname(os.path.abspath(__file__)))     # the CSV and model files live next to the scripts
    ctk.set_appearance_mode("dark")                          # start dark (the switch in the sidebar changes it)
    ctk.set_default_color_theme("blue")                      # accent colour of buttons and sliders
    App().mainloop()                                         # create the window and wait for the user


if __name__ == "__main__":                                   # True only when run directly, not when imported
    main()
