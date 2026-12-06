# Personalized Tourist Route Planner (Barcelona)

**COMP 3106 – Group 13** · Olaia Cortés (101427634) and Marta Zariquiegui (101427648)

Given a starting attraction, a time budget, a travel mode and interest ratings (0–5) for eight categories, the program builds an itinerary over 20 Barcelona attractions that maximizes a personalized score without exceeding the time budget (visiting + travel time). The problem is solved as a state-space search with three algorithms: **Greedy**, **DFS with pruning** and **A\*** (fractional-knapsack heuristic, admissible and consistent).

## Branches

| Branch | Role | Contents |
|---|---|---|
| `final` (default) | Definitive version | Final data in `input_data/`, `route_search.py` (Greedy, DFS, A\*, experiments), `tourist_planner.py` (interface and map), `requirements.txt`, `README.md`. |
| `development` | Earlier work, kept for reference | First version of the data, `personalized_scoring.ipynb` (scoring formulation and implementation) and a first `route_search.py` with only Greedy and DFS, used for testing. |

To run the project use `final`. Switch to `development` only to see how the scoring and the first search code were built.

## Repository structure

**`final` branch**

```
.
├── input_data/
│   ├── Barcelona_20_Attractions_With_Importance.xlsx   # rating, importance, visiting time, 8 categories, coordinates
│   └── Barcelona_Times_20_Attractions.xlsx             # travel times (sheets "Walking" and "Public transport")
├── route_search.py        # scoring, Greedy, DFS and A*; runs all experiments and saves results/
├── tourist_planner.py     # interface: user input -> A* itinerary -> map
├── requirements.txt       # dependencies
└── README.md
```

**`development` branch**

```
.
├── input_data/                  # first version of the data
├── personalized_scoring.ipynb   # scoring: LaTeX explanation and implementation
└── route_search.py              # first version: Greedy and DFS only, a few test scenarios
```

## Installation

Python 3.9 or newer.

```
pip install -r requirements.txt
```

Installs `numpy`, `pandas`, `openpyxl` (reads the `.xlsx` files), `matplotlib` (plots), `folium` (map), `customtkinter` (interface) and `pywebview` (shows the map in a window). `customtkinter` is built on `tkinter`, which ships with Python on Windows and macOS; on Linux install it with `sudo apt install python3-tk`. Jupyter is only needed to open the notebook (`pip install notebook`).

## Running

Run everything from the repository root so the relative `input_data/` paths resolve.

- **Interface:** `python tourist_planner.py`. Choose the start, time budget, travel mode, interests and λ, then press the button. The itinerary is printed and the route is saved to `barcelona_route.html` (open it in a browser).
- **Experiments:** `python route_search.py`. Runs the three algorithms over all starts, modes, budgets, λ values and user profiles, then writes `results/results.csv` and the figures. The full sweep takes about 10–15 minutes; for a quick test, shorten `STARTS`, `LAMBDAS` or `BUDGETS` at the top of the file.
- **Scoring notebook:** on the `development` branch, open `personalized_scoring.ipynb`. The final scoring code is `compute_scores` in `route_search.py`.
