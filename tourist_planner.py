#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 00:20:25 2026

@author: martazariquiegui
"""

# 1. Imports and data loading
import numpy as np
import pandas as pd
import os
import re
import sys
import time
import heapq
import subprocess
import webbrowser
import importlib.util

from collections import deque
from datetime import datetime
from pathlib import Path

import folium

import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk

# Data paths

ATTRACTIONS_PATH = "input_data/Barcelona_20_Attractions_With_Importance.xlsx"

TIMES_PATH = "input_data/Barcelona_Times_20_Attractions.xlsx"

CATEGORIES = ["History", "Art", "Architecture", "Nature",
              "Local Culture", "Views", "Religion", "Science"]

TRAVEL_SHEETS = {"walking": "Walking",
                 "transit": "Public transport"}

CATEGORY_ICONS = {"History": "🏛️", "Art": "🎨", "Architecture": "🏰",
                  "Nature": "🌳", "Local Culture": "🥘", "Views": "🌅",
                  "Religion": "⛪", "Science": "🔬"}

QUALITY_OPTIONS = ["Personal interests only", "Balanced", "High importance"]

# Colors
C_PRIMARY = "#087E8B"
C_PRIMARY_HOVER = "#066670"
C_ACTION = "#F26B38"
C_ACTION_HOVER = "#D4561F"
C_DARK = "#0B3954"
C_DARK_HOVER = "#072A3E"
C_CARD = "#FFFFFF"
C_SOFT = "#EAF4F4"
C_ACCENT = "#FFC857"


# 2. Data loading and personalized scoring
def load_data(attractions_path=ATTRACTIONS_PATH, times_path=TIMES_PATH, mode="walking"):
    attractions = pd.read_excel(attractions_path).set_index("Attraction")
    travel = pd.read_excel(times_path, sheet_name=TRAVEL_SHEETS[mode], index_col=0)
    travel = travel.loc[attractions.index, attractions.index]
    return attractions, travel.to_numpy(dtype=float)

def compute_scores(attractions, preferences, lam=0.5):
    missing = [c for c in CATEGORIES if c not in preferences]
    if missing:
        raise ValueError(f"Missing preferences for: {missing}")
    weights = np.array([preferences[c] for c in CATEGORIES], dtype=float)
    if weights.min() < 0 or weights.max() > 5:
        raise ValueError("Preferences must be between 0 and 5")
    if not 0 <= lam <= 1:
        raise ValueError("lam must be between 0 and 1")

    x = attractions[CATEGORIES].to_numpy(dtype=float)
    interest = (x @ weights) / (5 * x.sum(axis=1))

    def minmax(values):
        values = np.asarray(values, dtype=float)
        return (values - values.min()) / (values.max() - values.min())

    quality = 0.5 * minmax(attractions["Rating /5"]) + 0.5 * minmax(attractions["Importance /5"])
    return 100 * interest * (1 - lam + lam * quality)


# 3. Search algorithms

def make_expansion(scores, visit, travel, budget):
    n = len(scores)

    def expand(w):
        route, elapsed, score, _ = w
        last = route[-1]
        children = []
        for j in range(n):
            if j in route:
                continue
            cost = travel[last, j] + visit[j]
            if elapsed + cost > budget:
                continue
            children.append((route + (j,), elapsed + cost, score + scores[j], scores[j] / cost))
        return children

    return expand

def goal_cost(w):
    return (-w[2], w[1])

def merge_greedy(working_set, children):
    if children:
        working_set.append(max(children, key=lambda child: child[3]))
    return working_set

def merge_dfs(working_set, children):
    working_set.extendleft(reversed(children))
    return working_set

def search(initial, expand, merge):
    working_set = deque([initial])
    best = initial
    nodes = 0
    while working_set:
        w = working_set.popleft()
        nodes += 1
        if goal_cost(w) < goal_cost(best):
            best = w
        working_set = merge(working_set, expand(w))
    return best, nodes


def run_search(merge, scores, visit, travel, start, budget):
    t0 = time.perf_counter()
    best, nodes = (((), 0.0, 0.0, 0.0), 0)
    if visit[start] <= budget:
        initial = ((start,), visit[start], scores[start], 0.0)
        best, nodes = search(initial, make_expansion(scores, visit, travel, budget), merge)
    return {"route": list(best[0]), "score": best[2], "time": best[1],
            "nodes_expanded": nodes, "runtime": time.perf_counter() - t0}

def greedy_search(scores, visit, travel, start, budget):
    return run_search(merge_greedy, scores, visit, travel, start, budget)

def dfs_search(scores, visit, travel, start, budget):
    return run_search(merge_dfs, scores, visit, travel, start, budget)

def heuristic(route, elapsed, scores, visit, budget, order):

    remaining = budget - elapsed
    h = 0

    for i in order:
        if remaining <= 0:
            break

        if i not in route:

            if visit[i] <= remaining:
                h += scores[i]
                remaining -= visit[i]

            else:
                h += scores[i] * remaining/visit[i]
                break
    return h

def astar_search(scores, visit, travel, start, budget):
    t0 = time.perf_counter()
    nodes = 0
    best = ((), 0.0, 0.0, 0.0)

    ratios = scores / visit
    order = np.argsort(-ratios)

    if visit[start] <= budget:

        initial = ((start,), visit[start], scores[start], 0.0)
        greedy = greedy_search(scores, visit, travel, start, budget)
        best = (tuple(greedy["route"]), greedy["time"], greedy["score"], 0.0)

        expand = make_expansion(scores, visit, travel, budget)

        h = heuristic(initial[0], initial[1], scores, visit, budget, order)
        f = initial[2] + h
        working_set = [(-f, initial)]

        while working_set:

            neg_f, w = heapq.heappop(working_set)
            f = -neg_f

            if f < best[2] - 1e-9:
                break
            nodes += 1

            if goal_cost(w) < goal_cost(best):
                best = w

            children = expand(w)

            for child in children:
                g = child[2]
                h = heuristic(child[0], child[1], scores, visit, budget, order)
                f_child = g + h

                if f_child >= best[2] - 1e-9:
                    heapq.heappush(working_set, (-f_child, child))

    return {"route": list(best[0]), "score": best[2], "time": best[1], "nodes_expanded": nodes, "runtime": time.perf_counter() - t0}


# 4. Map generation with Folium

def route_filename(name):
    clean = re.sub(r"[^\w-]+", "_", name.strip()).strip("_")
    if not clean:
        clean = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"barcelona_route_{clean}.html"
    counter = 2
    while os.path.exists(filename):
        filename = f"barcelona_route_{clean}_{counter}.html"
        counter += 1
    return filename

def gradient_color(t):
    stops = [(46, 125, 50), (242, 169, 0), (200, 16, 46)]
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    k = min(int(t), len(stops) - 2)
    f = t - k
    a, b = stops[k], stops[k + 1]
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * f) for i in range(3))

def numbered_icon(number, color):
    html = (f'<div style="background:{color}; color:white; border-radius:50%; '
            f'width:30px; height:30px; line-height:30px; text-align:center; '
            f'font-weight:bold; font-size:14px; border:2px solid white; '
            f'box-shadow:0 0 4px rgba(0,0,0,0.5);">{number}</div>')
    return folium.DivIcon(html=html, icon_size=(30, 30), icon_anchor=(15, 15))

def plot_route(route, attractions, travel=None, filename="barcelona_route.html"):

    m = folium.Map(
        location=[41.3874, 2.1686],
        zoom_start=13,
        tiles="Esri.WorldStreetMap"
    )

    n = len(route)
    coordinates = []

    for j in range(n):

        i = route[j]

        lat = attractions["Latitude"].iloc[i]
        lon = attractions["Longitude"].iloc[i]
        name = attractions.index[i]
        visit_time = attractions["Visiting time (min)"].iloc[i]

        coordinates.append([lat, lon])

        color = gradient_color(j / (n - 1)) if n > 1 else gradient_color(0)

        folium.Marker(
            location=[lat, lon],
            popup=f"<b>{j+1}. {name}</b><br>Visit: {visit_time:.0f} min",
            tooltip=f"{j+1}. {name}",
            icon=numbered_icon(j + 1, color)
        ).add_to(m)

    for j in range(n - 1):

        a, b = route[j], route[j + 1]
        label = f"{attractions.index[a]} → {attractions.index[b]}"
        if travel is not None:
            label += f": {travel[a, b]:.0f} min"

        folium.PolyLine(
            [coordinates[j], coordinates[j + 1]],
            color=gradient_color((j + 0.5) / (n - 1)),
            weight=5,
            opacity=0.9,
            tooltip=label
        ).add_to(m)

    if n > 1:
        m.fit_bounds(coordinates)

    m.save(filename)
    return filename


# 5. Map viewer (separate window with pywebview)

def open_map_window(path):
    abs_path = os.path.abspath(path)
    if importlib.util.find_spec("webview") is None:
        webbrowser.open(Path(abs_path).as_uri())
        return
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "--viewer", abs_path])

def run_viewer(path):
    import webview
    webview.create_window(os.path.basename(path), url=Path(path).as_uri(),
                          width=1100, height=760)
    webview.start()

def open_map_browser(path):
    webbrowser.open(Path(os.path.abspath(path)).as_uri())


# 6. User interface with customtkinter

class BackgroundCanvas(tk.Canvas):

    def __init__(self, master):
        super().__init__(master, highlightthickness=0)
        self.card_id = None
        self.bind("<Configure>", self.redraw)

    def redraw(self, event):
        w, h = event.width, event.height
        self.delete("bg")
        steps = 60
        r1, g1, b1 = (0x0B, 0x39, 0x54)
        r2, g2, b2 = (0x1B, 0x9A, 0xAA)
        for k in range(steps):
            t = k / (steps - 1)
            color = "#%02x%02x%02x" % (int(r1 + (r2 - r1) * t),
                                       int(g1 + (g2 - g1) * t),
                                       int(b1 + (b2 - b1) * t))
            self.create_rectangle(0, h * k / steps, w, h * (k + 1) / steps + 1,
                                  fill=color, outline=color, tags="bg")
        self.tag_lower("bg")
        if self.card_id is not None:
            self.coords(self.card_id, w / 2, h / 2)


class PlannerApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("Barcelona Tourist Planner")
        self.geometry("1040x820")
        self.minsize(980, 800)

        self.last_map_file = None
        self.attractions, _ = load_data()
        self.start_values = list(self.attractions.index)

        self.background = BackgroundCanvas(self)
        self.background.pack(fill="both", expand=True)

        self.card = ctk.CTkFrame(self.background, fg_color=C_CARD, corner_radius=0)
        self.background.card_id = self.background.create_window(
            520, 410, window=self.card, anchor="center")

        self.build_header()
        self.build_trip_settings()
        self.build_interests()
        self.build_actions()
        self.build_results()

    def build_header(self):
        header = ctk.CTkFrame(self.card, fg_color=C_DARK, corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(20, 15))

        ctk.CTkLabel(header, text="🧭  Barcelona Tourist Planner", text_color="white",
                     font=ctk.CTkFont(size=24, weight="bold")).pack(pady=(14, 0))
        ctk.CTkLabel(header, text="Design your ideal route based on your interests",
                     text_color=C_ACCENT,
                     font=ctk.CTkFont(size=13, slant="italic")).pack(pady=(0, 14))

    def add_label(self, parent, text):
        ctk.CTkLabel(parent, text=text, text_color=C_DARK, anchor="w").pack(
            anchor="w", pady=(8, 0))

    def build_trip_settings(self):
        left = ctk.CTkFrame(self.card, fg_color="transparent")
        left.grid(row=1, column=0, sticky="n", padx=(20, 15))

        ctk.CTkLabel(left, text="✈️  Your trip", text_color=C_PRIMARY, anchor="w",
                     font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w")

        self.add_label(left, "Starting attraction")
        self.start_box = ctk.CTkComboBox(left, values=self.start_values,
                                         state="readonly", width=300)
        self.start_box.set(self.start_values[0])
        self.start_box.pack(anchor="w", pady=(2, 0))

        self.add_label(left, "Available time (minutes)")
        self.budget_box = ctk.CTkEntry(left, width=120)
        self.budget_box.insert(0, "480")
        self.budget_box.pack(anchor="w", pady=(2, 0))

        self.add_label(left, "Transportation")
        self.mode_box = ctk.CTkComboBox(left, values=["Walking", "Public transport"],
                                        state="readonly", width=300)
        self.mode_box.set("Public transport")
        self.mode_box.pack(anchor="w", pady=(2, 0))

        self.add_label(left, "Search algorithm")
        self.algorithm_box = ctk.CTkComboBox(left, values=["Greedy", "DFS", "A*"],
                                             state="readonly", width=300)
        self.algorithm_box.set("A*")
        self.algorithm_box.pack(anchor="w", pady=(2, 0))

        self.add_label(left, "Importance of general quality")
        self.quality_box = ctk.CTkComboBox(left, values=QUALITY_OPTIONS,
                                           state="readonly", width=300)
        self.quality_box.set("Balanced")
        self.quality_box.pack(anchor="w", pady=(2, 0))

        self.add_label(left, "Route name (barcelona_route_...)")
        self.route_name_box = ctk.CTkEntry(left, width=300,
                                           placeholder_text="e.g. family, weekend")
        self.route_name_box.pack(anchor="w", pady=(2, 0))

    def build_interests(self):
        right = ctk.CTkFrame(self.card, fg_color="transparent")
        right.grid(row=1, column=1, sticky="n", padx=(15, 20))

        ctk.CTkLabel(right, text="❤️  Personal interests (0-5)", text_color=C_PRIMARY,
                     anchor="w", font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))

        self.preference_vars = {}

        for i, category in enumerate(CATEGORIES):
            var = ctk.DoubleVar(value=3)
            self.preference_vars[category] = var

            ctk.CTkLabel(right, text=f"{CATEGORY_ICONS[category]}  {category}",
                         text_color=C_DARK, anchor="w", width=140).grid(
                row=i + 1, column=0, sticky="w", pady=7)

            value_label = ctk.CTkLabel(right, text="3", text_color=C_PRIMARY, width=20,
                                       font=ctk.CTkFont(weight="bold"))

            def update(value, label=value_label):
                label.configure(text=str(int(round(float(value)))))

            ctk.CTkSlider(right, from_=0, to=5, number_of_steps=5, variable=var,
                          width=180, command=update,
                          button_color=C_PRIMARY, button_hover_color=C_PRIMARY_HOVER,
                          progress_color=C_PRIMARY).grid(row=i + 1, column=1, padx=8)
            value_label.grid(row=i + 1, column=2)

    def build_actions(self):
        buttons = ctk.CTkFrame(self.card, fg_color="transparent")
        buttons.grid(row=2, column=0, columnspan=2, pady=(20, 8))

        self.generate_button = ctk.CTkButton(
            buttons, text="🗺️  Generate itinerary", height=44, width=220,
            fg_color=C_ACTION, hover_color=C_ACTION_HOVER,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self.generate_itinerary)
        self.generate_button.pack(side="left", padx=8)

        self.view_map_button = ctk.CTkButton(
            buttons, text="View map in window", height=44, width=190,
            fg_color=C_DARK, hover_color=C_DARK_HOVER, state="disabled",
            command=lambda: open_map_window(self.last_map_file))
        self.view_map_button.pack(side="left", padx=8)

        self.browser_button = ctk.CTkButton(
            buttons, text="Open in browser", height=44, width=170,
            fg_color=C_DARK, hover_color=C_DARK_HOVER, state="disabled",
            command=lambda: open_map_browser(self.last_map_file))
        self.browser_button.pack(side="left", padx=8)

    def build_results(self):
        self.result_label = ctk.CTkLabel(self.card, text="", text_color=C_DARK,
                                         font=ctk.CTkFont(size=13, weight="bold"))
        self.result_label.grid(row=3, column=0, columnspan=2)

        self.route_text = ctk.CTkTextbox(self.card, height=130, fg_color=C_SOFT,
                                         text_color=C_DARK, state="disabled",
                                         font=ctk.CTkFont(size=13))
        self.route_text.grid(row=4, column=0, columnspan=2, sticky="ew",
                             padx=20, pady=(6, 20))

    def set_route_text(self, lines):
        self.route_text.configure(state="normal")
        self.route_text.delete("1.0", "end")
        self.route_text.insert("1.0", "\n".join(lines))
        self.route_text.configure(state="disabled")

    def set_map_buttons(self, enabled):
        state = "normal" if enabled else "disabled"
        self.view_map_button.configure(state=state)
        self.browser_button.configure(state=state)

    def generate_itinerary(self):

        try:
            budget = int(self.budget_box.get())
            if budget <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid input",
                                   "Available time must be a positive whole number.")
            return

        start = self.start_values.index(self.start_box.get())
        mode = "walking" if self.mode_box.get() == "Walking" else "transit"
        preferences = {c: int(round(self.preference_vars[c].get())) for c in CATEGORIES}
        lam = QUALITY_OPTIONS.index(self.quality_box.get()) / 2

        attractions, travel = load_data(mode=mode)
        visit = attractions["Visiting time (min)"].to_numpy(dtype=float)
        scores = compute_scores(attractions, preferences, lam)

        algorithm = self.algorithm_box.get()
        self.configure(cursor="watch")
        self.result_label.configure(text="Calculating route...")
        self.update_idletasks()

        if algorithm == "Greedy":
            result = greedy_search(scores, visit, travel, start, budget)
        elif algorithm == "DFS":
            result = dfs_search(scores, visit, travel, start, budget)
        else:
            result = astar_search(scores, visit, travel, start, budget)

        self.configure(cursor="")

        print("Algorithm:", algorithm)
        print("Mode:", mode)
        print("Mean travel time:", travel.mean())
        print("Route:", result["route"])
        print("Score:", result["score"])
        print("Total time:", result["time"])

        if result["route"]:
            filename = plot_route(result["route"], attractions, travel,
                                  route_filename(self.route_name_box.get()))
            self.last_map_file = filename

            self.set_route_text(
                [f"  {k}.  {attractions.index[idx]}"
                 for k, idx in enumerate(result["route"], start=1)])

            self.result_label.configure(
                text=f"Map saved as {filename}\n"
                     f"{len(result['route'])} attractions  •  "
                     f"{result['time']:.0f} min  •  "
                     f"Score {result['score']:.2f}  •  "
                     f"{result['runtime']:.2f} s")
            self.set_map_buttons(True)
        else:
            self.set_route_text([])
            self.result_label.configure(
                text="Not enough time for the starting attraction.")
            self.set_map_buttons(False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--viewer":
        run_viewer(sys.argv[2])
    else:
        ctk.set_appearance_mode("light")
        PlannerApp().mainloop()
