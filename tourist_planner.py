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
import time
import heapq

from collections import deque

import folium

import tkinter as tk
from tkinter import ttk

# Data paths

ATTRACTIONS_PATH = "input_data/Barcelona_20_Attractions_With_Importance.xlsx"

TIMES_PATH = "input_data/Barcelona_Times_20_Attractions.xlsx"

CATEGORIES = ["History", "Art", "Architecture", "Nature",
              "Local Culture", "Views", "Religion", "Science"]

TRAVEL_SHEETS = {"walking": "Walking",
                 "transit": "Public transport"}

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
    
    ratios = scores /visit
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

def plot_route(route, attractions):

    m = folium.Map(
        location=[41.3874, 2.1686],
        zoom_start=13,
        tiles="Esri.WorldStreetMap"
    )

    coordinates = []

    for j in range(len(route)):

        i = route[j]

        lat = attractions["Latitude"].iloc[i]
        lon = attractions["Longitude"].iloc[i]
        name = attractions.index[i]

        coordinates.append([lat, lon])

        folium.Marker(
            location=[lat, lon],
            popup=name,
            tooltip=f"{j+1}. {name}",
            icon=folium.DivIcon(
                html=f'<div style="font-size: 18px; color: blue; font-weight: bold;">{j+1}</div>'
            )
        ).add_to(m)

    if len(coordinates) > 1:

        folium.PolyLine(
            coordinates,
            color="blue",
            weight=4
        ).add_to(m)

        m.fit_bounds(coordinates)

    m.save("barcelona_route.html")

# 5. User interface with Tkinter

window = tk.Tk()
window.title("Barcelona Tourist Planner")
window.geometry("450x780")

attractions, travel = load_data()

tk.Label(window, text="Barcelona Tourist Planner",
         font=("Arial", 20, "bold")).pack(pady=15)

tk.Label(window, text="Starting attraction").pack()

start_box = ttk.Combobox(window,
                         values=list(attractions.index),
                         state="readonly",
                         width=35)

start_box.current(0)
start_box.pack(pady=5)

tk.Label(window, text="Available time (minutes)").pack()

budget_box = tk.Entry(window)
budget_box.insert(0, "480")
budget_box.pack(pady=5)

tk.Label(window, text="Transportation").pack()

mode_box = ttk.Combobox(window,
                        values=["Walking", "Public transport"],
                        state="readonly")

mode_box.current(1)
mode_box.pack(pady=5)

tk.Label(window, text="Search algorithm").pack()

algorithm_box = ttk.Combobox(
    window,
    values=["Greedy", "DFS", "A*"],
    state="readonly",
    width=25
)

algorithm_box.current(2)
algorithm_box.pack(pady=5)

tk.Label(window, text="Personal interests (0-5)",
         font=("Arial", 14, "bold")).pack(pady=10)

preferences_frame = tk.Frame(window)
preferences_frame.pack()

preference_boxes = {}

for i in range(len(CATEGORIES)):

    category = CATEGORIES[i]

    tk.Label(preferences_frame, text=category).grid(
        row=i, column=0, sticky="w", padx=10, pady=3)

    box = tk.Spinbox(preferences_frame,
                     from_=0, to=5, width=5,
                     state="readonly")

    box.grid(row=i, column=1)

    preference_boxes[category] = box
    
tk.Label(window, text="Importance of general quality").pack(pady=10)

quality_box = ttk.Combobox(
    window,
    values=["Personal interests only", "Balanced", "High importance"],
    state="readonly",
    width=30
)

quality_box.current(1)
quality_box.pack()

def generate_itinerary():

    # Get user inputs
    start = start_box.current()
    budget = int(budget_box.get())

    if mode_box.get() == "Walking":
        mode = "walking"
    else:
        mode = "transit"

    # Get personal preferences
    preferences = {}

    for category in CATEGORIES:
        preferences[category] = int(preference_boxes[category].get())

    # Get lambda
    lam = quality_box.current() / 2

    # Load data
    attractions, travel = load_data(mode=mode)
    visit = attractions["Visiting time (min)"].to_numpy(dtype=float)

    # Calculate personalized scores
    scores = compute_scores(attractions, preferences, lam)

    # Select and run the search algorithm
    algorithm = algorithm_box.get()
    
    if algorithm == "Greedy":
        result = greedy_search(scores, visit, travel, start, budget)
    
    elif algorithm == "DFS":
        result = dfs_search(scores, visit, travel, start, budget)
    
    elif algorithm == "A*":
        result = astar_search(scores, visit, travel, start, budget)
    
    print("Algorithm:", algorithm)
    print("Mode:", mode)
    print("Mean travel time:", travel.mean())
    print("Route:", result["route"])
    print("Score:", result["score"])
    print("Total time:", result["time"])

    # Generate map
    if result["route"]:
        plot_route(result["route"], attractions)

        result_label.config(
            text=f"Map saved as barcelona_route.html\n"
                 f"Attractions: {len(result['route'])}\n"
                 f"Total time: {result['time']:.0f} minutes\n"
                 f"Score: {result['score']:.2f}"
        )
    else:
        result_label.config(text="Not enough time for the starting attraction.")

tk.Button(window,
          text="Generate itinerary",
          command=generate_itinerary).pack(pady=15)

result_label = tk.Label(window, text="")
result_label.pack()

window.mainloop()





