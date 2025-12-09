import os
import re
import math
import traceback
from collections import defaultdict
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

import warnings
warnings.filterwarnings("ignore")

###############################################################
# CONFIGURATION
###############################################################

EXCEL_PATH = r"C:\Users\Fast Computer\Downloads\Discrete\Data Combined.xlsx"

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)

DEFAULT_TAU = 0.70


###############################################################
#  SANITIZE FILENAME UTILITY
###############################################################

def sanitize_filename(name: str) -> str:
    """
    Remove special characters so filenames do not break Windows paths.
    Converts spaces to underscores, removes symbols.
    """
    name = name.replace("&", "and")
    name = name.replace(" ", "_")
    name = re.sub(r"[^A-Za-z0-9_.-]", "", name)
    return name


###############################################################
#  CATEGORY DEFINITIONS
###############################################################

PRODUCT_CATEGORY_MAP = {
    # 1 — Food Staples & Grains
    "Wheat Flour Bag - 20kg": "Food Staples & Grains",
    "Rice Basmati Broken (Average Quality)": "Food Staples & Grains",
    "Rice IRRI-6/9 (Sindh/Punjab)": "Food Staples & Grains",
    "Bread plain (Small Size)": "Food Staples & Grains",
    "Sugar Refined": "Food Staples & Grains",

    # 2 — Meat, Poultry & Dairy
    "Beef with Bone (Average Quality)": "Meat, Poultry & Dairy",
    "Cooked Beef at Average Hotel (per plate)": "Meat, Poultry & Dairy",
    "Eggs Hen (Farm) - 1 Dozen": "Meat, Poultry & Dairy",
    "Mutton (Average Quality)": "Meat, Poultry & Dairy",
    "Curd (Dahi) Loose": "Meat, Poultry & Dairy",

    # 3 — Oils, Condiments & Sweeteners
    "Mustard Oil (Average Quality)": "Oils, Condiments & Sweeteners",
    "Vegetable Ghee DALDA/HABIB 2.5 kg": "Oils, Condiments & Sweeteners",
    "Vegetable Ghee DALDA/HABIB or Oth": "Oils, Condiments & Sweeteners",
    "Gur (Average Quality)": "Oils, Condiments & Sweeteners",
    "Chilies Powder NATIONAL 200 gm Pa": "Oils, Condiments & Sweeteners",

    # 4 — Fruits & Vegetables
    "Bananas (Kela) Local - 1 Dozen": "Fruits & Vegetables",
    "Potatoes": "Fruits & Vegetables",
    "Onions": "Fruits & Vegetables",
    "Tomatoes": "Fruits & Vegetables",
    "Garlic (Lehsun)": "Fruits & Vegetables",

    # 5 — Non-Food Essentials
    "Toilet Soap LIFEBUOY 115 gm": "Non-Food Essentials",
    "Sufi Washing Soap 250 gm Cake": "Non-Food Essentials",
    "Gents Sponge Chappal Bata (Pair)": "Non-Food Essentials",
    "Gents Sandal Bata (Pair)": "Non-Food Essentials",
    "Ladies Sandal Bata (Pair)": "Non-Food Essentials",
    "Pulse Masoor (Washed)": "Non-Food Essentials",
    "Pulse Moong (Washed)": "Non-Food Essentials",
    "Pulse Mash (Washed)": "Non-Food Essentials",
    "Pulse Gram": "Non-Food Essentials",
    "Tea Lipton Yellow Label 190 gm Pack": "Non-Food Essentials",
    "Tea Prepared Ordinary (per cup)": "Non-Food Essentials",
    "Cigarettes Capstan 20'S Packet": "Non-Food Essentials",
    "Cooked Daal at Average Hotel (per plate)": "Non-Food Essentials",
    "Firewood Whole (40kg)": "Non-Food Essentials",

    # 6 — Utilities & Transport
    "Electricity Charges upto 50 Units (per unit)": "Utilities & Transport",
    "Gas Charges upto 3.3719 MMBTU": "Utilities & Transport",
    "LPG 11.67 kg Cylinder": "Utilities & Transport",
    "Energy Saver Philips 14 Watt": "Utilities & Transport",
    "Petrol Super": "Utilities & Transport",
    "Hi-Speed Diesel": "Utilities & Transport",
    "Telephone Call Charges (per mins)": "Utilities & Transport",

    # 7 - Clothing & Miscellaneous
    "Long Cloth 57\" Gul Ahmed/Al Karam": "Clothing & Miscellaneous",
    "Shirting (Average Quality)": "Clothing & Miscellaneous",
    "Lawn Printed Gul Ahmed/Al Karam": "Clothing & Miscellaneous",
    "Georgette (Average Quality)": "Clothing & Miscellaneous",
}

CATEGORY_KEYWORDS = {
    "Food Staples & Grains": ["flour", "wheat", "rice", "bread", "sugar", "atta"],
    "Meat, Poultry & Dairy": ["beef", "mutton", "chicken", "egg", "curd", "milk"],
    "Oils, Condiments & Sweeteners": ["oil", "ghee", "mustard", "gur", "chilies"],
    "Fruits & Vegetables": ["banana", "kela", "potato", "onion", "tomato", "garlic"],
    "Non-Food Essentials": ["soap", "pulse", "tea", "cigarette", "dal", "firewood"],
    "Utilities & Transport": ["electricity", "gas", "lpg", "petrol", "diesel", "telephone"],
    "Clothing & Miscellaneous": ["lawn", "cloth", "shirting", "georgette", "gul ahmed"],
}


###############################################################
#   SAFE DATA LOADING
###############################################################

def safe_load_excel(path: str) -> pd.DataFrame:
    """Robust loader for Data Combined.xlsx."""
    print(f"Loading Excel from: {path}")

    if not os.path.exists(path):
        print("ERROR: File not found!")
        raise FileNotFoundError(path)

    try:
        df = pd.read_excel(path)
    except Exception as e:
        print("Error reading Excel:", e)
        raise

    df.columns = [str(c).strip() for c in df.columns]

    # Identify required columns
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if "year" in cl:
            col_map["Year"] = c
        if "month" in cl:
            col_map["Month"] = c
        if "city" in cl or "centre" in cl:
            col_map["City"] = c
        if "product" in cl or "item" in cl:
            col_map["Product"] = c
        if "price" in cl or "value" in cl:
            col_map["Price"] = c

    df = df.rename(columns=col_map)

    required = {"Year", "Month", "City", "Product", "Price"}
    if not required.issubset(df.columns):
        print("ERROR: Excel missing required columns")
        print("Found:", df.columns)
        raise ValueError("Missing columns")

    df = df.dropna(subset=["Year", "City", "Product", "Price"])
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype(int)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df[df["Price"] > 0]

    print(f"Loaded {len(df)} records successfully.")
    return df


###############################################################
# CATEGORY MAPPING
###############################################################

def map_product_to_category(prod: str) -> str:
    """Maps product -> one of 7 categories."""
    if prod in PRODUCT_CATEGORY_MAP:
        return PRODUCT_CATEGORY_MAP[prod]

    pl = prod.lower()
    for cat, keys in CATEGORY_KEYWORDS.items():
        if any(k in pl for k in keys):
            return cat

    return "Clothing & Miscellaneous"


###############################################################
# MATRIX / SIMILARITY HELPERS
###############################################################

def build_city_vectors(df: pd.DataFrame, category: str, year: int) -> Tuple[List[str], np.ndarray]:
    """
    Build city x product matrix for given category and year.
    Columns are products, values are average price across months.
    Returns list of cities and numpy matrix.
    """
    sub = df[(df["Category"] == category) & (df["Year"] == year)]
    if sub.empty:
        return [], np.array([[]])

    pivot = sub.groupby(["City", "Product"])["Price"].mean().unstack(fill_value=np.nan)
    # fill NaNs with column mean
    pivot = pivot.apply(lambda col: col.fillna(col.mean()), axis=0)
    pivot = pivot.fillna(0.0)
    cities = pivot.index.tolist()
    mat = pivot.values.astype(float)
    return cities, mat


def normalize_matrix(mat: np.ndarray) -> np.ndarray:
    """MinMax normalize rows (cities) across features."""
    if mat.size == 0:
        return mat
    scaler = MinMaxScaler()
    try:
        return scaler.fit_transform(mat)
    except Exception:
        return mat


def cosine_sim_matrix(mat: np.ndarray) -> np.ndarray:
    """Return cosine similarity matrix for rows in mat."""
    if mat.size == 0:
        return np.array([[]])
    sim = cosine_similarity(mat)
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def build_similarity_graph(cities: List[str], sim: np.ndarray, tau: float = DEFAULT_TAU) -> nx.Graph:
    """Thresholded graph from similarity matrix."""
    G = nx.Graph()
    G.add_nodes_from(cities)
    if sim.size == 0:
        return G
    n = len(cities)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim[i, j])
            if w >= tau:
                G.add_edge(cities[i], cities[j], weight=w)
    return G


###############################################################
# CENTRALITY COMPUTATIONS
###############################################################

def normalize_dict_0_1(d: Dict[str, float]) -> Dict[str, float]:
    """Normalize values of a dict to [0,1]."""
    if not d:
        return {}
    arr = np.array(list(d.values()), dtype=float)
    mn, mx = arr.min(), arr.max()
    if math.isclose(mx, mn):
        return {k: 0.0 for k in d}
    return {k: float((v - mn) / (mx - mn)) for k, v in d.items()}


def compute_all_centralities(G: nx.Graph) -> Dict[str, Dict[str, float]]:
    """
    Compute degree, closeness, betweenness, eigenvector centralities.
    Returned structure: {node: {'degree':x, 'closeness':y, ...}, ...}
    All measures normalized to [0,1].
    """
    if G.number_of_nodes() == 0:
        return {}

    nodes = list(G.nodes())

    # degree (weighted)
    if nx.is_weighted(G):
        deg = {}
        for n in nodes:
            s = sum(d.get("weight", 1.0) for _, _, d in G.edges(n, data=True))
            deg[n] = s / max(1, len(nodes) - 1)
    else:
        deg = dict(G.degree())
        deg = {k: v / max(1, len(nodes) - 1) for k, v in deg.items()}

    # closeness (weighted as distance = 1/weight)
    try:
        if nx.is_weighted(G):
            Gd = nx.Graph()
            for u, v, d in G.edges(data=True):
                w = d.get("weight", 1.0)
                dist = 1.0 / w if w > 0 else 1e6
                Gd.add_edge(u, v, weight=dist)
            clos = nx.closeness_centrality(Gd, distance="weight")
        else:
            clos = nx.closeness_centrality(G)
    except Exception:
        clos = {n: 0.0 for n in nodes}

    # betweenness
    try:
        if nx.is_weighted(G) and "Gd" in locals():
            bet = nx.betweenness_centrality(Gd, normalized=True, weight="weight")
        else:
            bet = nx.betweenness_centrality(G, normalized=True)
    except Exception:
        bet = {n: 0.0 for n in nodes}

    # eigenvector
    try:
        if nx.is_weighted(G):
            eig = nx.eigenvector_centrality_numpy(G, weight="weight")
        else:
            eig = nx.eigenvector_centrality_numpy(G)
    except Exception:
        eig = {n: deg.get(n, 0.0) for n in nodes}

    # normalize
    deg_n = normalize_dict_0_1(deg)
    clos_n = normalize_dict_0_1(clos)
    bet_n = normalize_dict_0_1(bet)
    eig_n = normalize_dict_0_1(eig)

    out = {}
    for n in nodes:
        out[n] = {
            "degree": deg_n.get(n, 0.0),
            "closeness": clos_n.get(n, 0.0),
            "betweenness": bet_n.get(n, 0.0),
            "eigenvector": eig_n.get(n, 0.0),
        }
    return out


###############################################################
# WEIGHTING SCHEMES
###############################################################

def equal_weighting() -> np.ndarray:
    """Equal weights for D, C, B, E."""
    return np.array([0.25, 0.25, 0.25, 0.25], dtype=float)


def correlation_based_weights(centrality_df: pd.DataFrame) -> np.ndarray:
    """Correlation-based metric weights."""
    if centrality_df.shape[0] < 2:
        return equal_weighting()
    corr = centrality_df.corr().abs().fillna(0.0)
    metrics = corr.columns.tolist()
    vals = []
    for m in metrics:
        s = corr[m].sum() - corr.at[m, m]
        vals.append(1.0 / (1.0 + s))
    arr = np.array(vals, dtype=float)
    if arr.sum() <= 0:
        return equal_weighting()
    return arr / arr.sum()


def entropy_based_weights(centrality_df: pd.DataFrame) -> np.ndarray:
    """Entropy-based metric weights."""
    eps = 1e-12
    metrics = ['degree', 'closeness', 'betweenness', 'eigenvector']
    ent = []
    for m in metrics:
        v = centrality_df[m].astype(float).values
        v = v - v.min()
        if v.max() > 0:
            v = v / v.max()
        s = v.sum()
        if s <= 0:
            p = np.ones_like(v) / len(v)
        else:
            p = v / (s + eps)
        p = np.clip(p, eps, 1.0)
        H = -np.sum(p * np.log(p))
        ent.append(H)
    ent = np.array(ent)
    if ent.sum() <= 0:
        return equal_weighting()
    return ent / ent.sum()


def aggregate_centralities(centrality_dict: Dict[str, Dict[str, float]], weights: np.ndarray) -> Dict[str, float]:
    """Compute S = wD*D + wC*C + wB*B + wE*E for each city."""
    metrics = ['degree', 'closeness', 'betweenness', 'eigenvector']
    out = {}
    for city, vals in centrality_dict.items():
        arr = np.array([vals.get(m, 0.0) for m in metrics], dtype=float)
        out[city] = float(np.dot(weights, arr))
    return out


###############################################################
# HASSE BUILDER (TEMPORAL RELATION)
###############################################################

def build_hasse(edge_sets_by_year: Dict[int, set]) -> Tuple[nx.DiGraph, nx.DiGraph]:
    """
    Given edge sets per year (each as set of frozenset pairs), build partial order P
    where year_i -> year_j if E_i ⊆ E_j. Return (P, H) where H = transitive reduction (Hasse).
    """
    years = sorted(edge_sets_by_year.keys())
    P = nx.DiGraph()
    P.add_nodes_from(years)
    for i in years:
        for j in years:
            if i == j:
                continue
            if edge_sets_by_year[i].issubset(edge_sets_by_year[j]):
                P.add_edge(i, j)
    P.remove_edges_from(nx.selfloop_edges(P))
    try:
        H = nx.transitive_reduction(P)
    except Exception:
        H = P.copy()
        for a, b in list(P.edges()):
            for c in P.nodes():
                if c in (a, b):
                    continue
                if P.has_edge(a, c) and P.has_edge(c, b) and H.has_edge(a, b):
                    H.remove_edge(a, b)
                    break
    return P, H


###############################################################
# CPIProject CLASS
###############################################################

class CPIProject:
    def __init__(self, df: pd.DataFrame, tau: float = DEFAULT_TAU):
        self.df = df.copy()
        if 'Category' not in self.df.columns:
            self.df['Category'] = self.df['Product'].apply(map_product_to_category)
        self.categories = sorted(self.df['Category'].unique().tolist())
        self.years = sorted(self.df['Year'].unique().tolist())
        self.cities = sorted(self.df['City'].unique().tolist())
        self.tau = tau

        # storage
        self.sim_matrices = defaultdict(dict)    # [cat][year] -> (cities, sim)
        self.graphs = defaultdict(dict)          # [cat][year] -> nx.Graph
        self.centralities = defaultdict(dict)    # [cat][year] -> {city: {...}}
        self.aggregated = defaultdict(dict)      # [cat][year] -> {'scores':..., 'weights':...}
        self.final_scores = defaultdict(dict)    # [year] -> {city:score}

        # precompute sim matrices
        self.precompute()

    def precompute(self):
        print("Precomputing similarity matrices for all categories & years...")
        for cat in self.categories:
            for y in self.years:
                cities, mat = build_city_vectors(self.df, cat, y)
                if len(cities) == 0:
                    self.sim_matrices[cat][y] = ([], np.array([[]]))
                    continue
                mat_n = normalize_matrix(mat)
                sim = cosine_sim_matrix(mat_n)
                self.sim_matrices[cat][y] = (cities, sim)
        print("Precompute complete.")

    def build_graphs_and_centralities(self, tau: float = None):
        """Build thresholded graphs and compute centralities for all cat-year combos."""
        if tau is None:
            tau = self.tau
        for cat in self.categories:
            for y in self.years:
                cities, sim = self.sim_matrices.get(cat, {}).get(y, ([], np.array([[]])))
                if len(cities) == 0:
                    self.graphs[cat][y] = nx.Graph()
                    self.centralities[cat][y] = {}
                    continue
                G = build_similarity_graph(cities, sim, tau=tau)
                self.graphs[cat][y] = G
                self.centralities[cat][y] = compute_all_centralities(G)

    def aggregate(
        self,
        weighting_method: str = 'equal',
        custom_weights: np.ndarray = None,
        selected_categories: List[str] = None,
        category_alphas: Dict[str, float] = None
    ):
        """
        Aggregate centralities per category-year then combine across categories.
        - weighting_method: 'equal' | 'correlation' | 'entropy' | 'custom'
        - custom_weights: numpy array [wD, wC, wB, wE] if weighting_method == 'custom'
        - selected_categories: list of categories to include; if None include all
        - category_alphas: optional dictionary category->alpha weight (sums to 1)
        """
        if selected_categories is None:
            selected_categories = list(self.categories)

        # per category-year aggregated scores
        for cat in self.categories:
            for y in self.years:
                cent = self.centralities.get(cat, {}).get(y, {})
                if not cent:
                    self.aggregated[cat][y] = {'scores': {}, 'weights': equal_weighting()}
                    continue
                cent_df = pd.DataFrame.from_dict(cent, orient='index')
                if weighting_method == 'correlation':
                    w = correlation_based_weights(cent_df)
                elif weighting_method == 'entropy':
                    w = entropy_based_weights(cent_df)
                elif weighting_method == 'custom' and custom_weights is not None:
                    w = np.array(custom_weights, dtype=float)
                    if w.sum() <= 0:
                        w = equal_weighting()
                    else:
                        w = w / w.sum()
                else:
                    w = equal_weighting()
                scores = aggregate_centralities(cent, w)
                self.aggregated[cat][y] = {'scores': scores, 'weights': w}

        # category alphas
        if category_alphas:
            alphas = {c: float(category_alphas.get(c, 0.0)) for c in self.categories}
            arr = np.array([alphas[c] for c in self.categories], dtype=float)
            if arr.sum() <= 0:
                selected = [c for c in self.categories if c in selected_categories]
                arr = np.array(
                    [1.0 / len(selected) if c in selected else 0.0 for c in self.categories],
                    dtype=float,
                )
            else:
                arr = arr / arr.sum()
            alphas_map = {c: float(arr[i]) for i, c in enumerate(self.categories)}
        else:
            selected = [c for c in self.categories if c in selected_categories]
            if selected:
                alphas_map = {
                    c: (1.0 / len(selected) if c in selected else 0.0)
                    for c in self.categories
                }
            else:
                alphas_map = {c: 0.0 for c in self.categories}

        # combine into final_scores per year
        for y in self.years:
            city_scores = defaultdict(float)
            for cat in selected_categories:
                S = self.aggregated.get(cat, {}).get(y, {}).get('scores', {})
                alpha_c = alphas_map.get(cat, 0.0)
                for city, val in S.items():
                    city_scores[city] += alpha_c * val
            self.final_scores[y] = dict(city_scores)

        return alphas_map

    def save_static_reports(self, outdir: str = REPORT_DIR):
        """Save centralities, aggregated scores, final scores to CSV."""
        os.makedirs(outdir, exist_ok=True)
        for cat in self.categories:
            for y in self.years:
                cities, sim = self.sim_matrices.get(cat, {}).get(y, ([], np.array([[]])))
                if len(cities) == 0:
                    continue
                safe_cat = sanitize_filename(cat)
                cent = self.centralities.get(cat, {}).get(y, {})
                if cent:
                    pd.DataFrame.from_dict(cent, orient='index').to_csv(
                        os.path.join(outdir, f"centralities_{safe_cat}_{y}.csv")
                    )
                agg = self.aggregated.get(cat, {}).get(y, {})
                if agg and agg.get('scores'):
                    pd.DataFrame.from_dict(
                        agg['scores'],
                        orient='index',
                        columns=['score']
                    ).to_csv(os.path.join(outdir, f"agg_{safe_cat}_{y}.csv"))

        for y, scores in self.final_scores.items():
            if scores:
                pd.DataFrame.from_dict(
                    scores,
                    orient='index',
                    columns=['score']
                ).sort_values('score', ascending=False)\
                 .to_csv(os.path.join(outdir, f"final_scores_{y}.csv"))

    def save_hasse_and_network_pngs(self, outdir: str = REPORT_DIR, tau: float = None):
        """Save Hasse diagrams (per category) and network PNGs (per category per year)."""
        if tau is None:
            tau = self.tau
        # ensure graphs reflect tau
        self.build_graphs_and_centralities(tau=tau)
        for cat in self.categories:
            # collect edge sets
            edge_sets = {}
            for y in self.years:
                G = self.graphs.get(cat, {}).get(y, nx.Graph())
                edge_sets[y] = set(frozenset(e) for e in G.edges())
            _, H = build_hasse(edge_sets)
            # save hasse
            plt.figure(figsize=(6, 5))
            pos = nx.spring_layout(H, seed=42)
            nx.draw(
                H,
                pos,
                with_labels=True,
                node_color="lightblue",
                node_size=900,
                arrows=True
            )
            plt.title(f"Hasse — {cat}")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"hasse_{sanitize_filename(cat)}.png"), dpi=150)
            plt.close()
            # save networks per year
            for y in self.years:
                G = self.graphs.get(cat, {}).get(y, nx.Graph())
                if G.number_of_nodes() == 0:
                    continue
                plt.figure(figsize=(7, 6))
                pos = nx.spring_layout(G, seed=42)
                deg = dict(G.degree(weight='weight'))
                sizes = [deg.get(n, 0) * 150 + 100 for n in G.nodes()]
                nx.draw_networkx_nodes(
                    G,
                    pos,
                    node_size=sizes,
                    node_color='lightgreen',
                    edgecolors='black'
                )
                nx.draw_networkx_labels(G, pos, font_size=8)
                nx.draw_networkx_edges(G, pos, alpha=0.6)
                plt.title(f"{cat} — {y}")
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(
                    os.path.join(outdir, f"network_{sanitize_filename(cat)}_{y}.png"),
                    dpi=150,
                )
                plt.close()

import matplotlib
from matplotlib.widgets import Slider, RadioButtons, CheckButtons


class InteractiveMatplotlib:
    """
    Interactive GUI:
      - Slider for threshold τ
      - Sliders for wD, wC, wB, wE (centrality weights)
      - RadioButtons for weighting method
      - RadioButtons for year
      - CheckButtons for category selection
    """

    def __init__(self, project: CPIProject):
        self.project = project
        self.tau = project.tau
        self.w = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
        self.method = 'equal'
        self.selected_categories = list(project.categories)

        # Interactive figure
        plt.ion()
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.suptitle(
            "Temporal Price Similarity Network Analysis (Interactive)",
            fontsize=16,
            fontweight='bold'
        )

        # Layout using GridSpec
        gs = self.fig.add_gridspec(6, 6, hspace=0.4, wspace=0.4)

        # Main panels
        self.ax_net = self.fig.add_subplot(gs[0:4, 0:3])
        self.ax_rank = self.fig.add_subplot(gs[0:3, 3:6])
        self.ax_weights = self.fig.add_subplot(gs[3:4, 3:6])

        # Control panels
        self.ax_year = self.fig.add_subplot(gs[4:6, 0:1])
        self.ax_method = self.fig.add_subplot(gs[4:6, 1:2])
        self.ax_cats = self.fig.add_subplot(gs[4:6, 2:4])

        # Sliders (manual placement in figure coordinates)
        self.ax_tau = plt.axes([0.70, 0.30, 0.25, 0.03])
        self.ax_wd = plt.axes([0.70, 0.25, 0.25, 0.03])
        self.ax_wc = plt.axes([0.70, 0.20, 0.25, 0.03])
        self.ax_wb = plt.axes([0.70, 0.15, 0.25, 0.03])
        self.ax_we = plt.axes([0.70, 0.10, 0.25, 0.03])

        # Slider widgets
        self.slider_tau = Slider(
            self.ax_tau, 'Threshold τ', 0.40, 0.95,
            valinit=self.tau, valstep=0.01
        )
        self.slider_wd = Slider(self.ax_wd, 'wD', 0.0, 1.0, valinit=self.w[0])
        self.slider_wc = Slider(self.ax_wc, 'wC', 0.0, 1.0, valinit=self.w[1])
        self.slider_wb = Slider(self.ax_wb, 'wB', 0.0, 1.0, valinit=self.w[2])
        self.slider_we = Slider(self.ax_we, 'wE', 0.0, 1.0, valinit=self.w[3])

        # Year selection
        yrs = [str(y) for y in self.project.years]
        self.radio_year = RadioButtons(self.ax_year, yrs, active=0)

        # Weighting method selection
        self.radio_method = RadioButtons(
            self.ax_method,
            ('Equal', 'Correlation', 'Entropy', 'Custom'),
            active=0
        )

        # Categories checkboxes
        cat_labels = [
            c if len(c) <= 22 else (c[:19] + '...')
            for c in self.project.categories
        ]
        self.check_cats = CheckButtons(
            self.ax_cats,
            cat_labels,
            [True] * len(cat_labels)
        )

        # Titles on small control axes
        self.ax_year.set_title('Year')
        self.ax_method.set_title('Weighting')
        self.ax_cats.set_title('Categories')

        # Connect events
        self.slider_tau.on_changed(lambda v: self._on_change())
        self.slider_wd.on_changed(lambda v: self._on_change())
        self.slider_wc.on_changed(lambda v: self._on_change())
        self.slider_wb.on_changed(lambda v: self._on_change())
        self.slider_we.on_changed(lambda v: self._on_change())
        self.radio_year.on_clicked(lambda label: self._on_change())
        self.radio_method.on_clicked(lambda label: self._on_change())
        self.check_cats.on_clicked(lambda label: self._on_change())

        # Initial computation/draw
        self._on_change()

    # --------------------------
    # Helpers
    # --------------------------
    def _get_selected_categories(self) -> List[str]:
        status = self.check_cats.get_status()
        return [self.project.categories[i] for i, s in enumerate(status) if s]

    # --------------------------
    # Main update callback
    # --------------------------
    def _on_change(self):
        # Read sliders
        self.tau = float(self.slider_tau.val)
        wvals = np.array([
            self.slider_wd.val,
            self.slider_wc.val,
            self.slider_wb.val,
            self.slider_we.val
        ])
        if wvals.sum() > 0:
            wvals = wvals / wvals.sum()
        else:
            wvals = equal_weighting()
        self.w = wvals

        # Read method and categories
        self.method = self.radio_method.value_selected.lower()
        self.selected_categories = self._get_selected_categories()
        year = int(self.radio_year.value_selected)

        # Rebuild graphs with new τ
        self.project.build_graphs_and_centralities(tau=self.tau)

        # Aggregate
        if self.method == 'custom':
            self.project.aggregate(
                weighting_method='custom',
                custom_weights=self.w,
                selected_categories=self.selected_categories
            )
        else:
            self.project.aggregate(
                weighting_method=self.method,
                selected_categories=self.selected_categories
            )

        # Redraw panels
        self.draw_network(year)
        self.draw_ranking(year)
        self.draw_weights()

        self.fig.canvas.draw_idle()

    # --------------------------
    # Network drawing
    # --------------------------
    def draw_network(self, year: int):
        self.ax_net.clear()
        cities = self.project.cities
        n = len(cities)
        idx = {c: i for i, c in enumerate(cities)}
        combined = np.zeros((n, n))

        if not self.selected_categories:
            self.ax_net.text(0.5, 0.5, "No categories selected",
                             ha="center", va="center")
            self.ax_net.axis("off")
            return

        # Average similarity over selected categories
        alpha = 1.0 / len(self.selected_categories)
        for cat in self.selected_categories:
            cats, sim = self.project.sim_matrices.get(cat, {}).get(
                year, ([], np.array([[]]))
            )
            if sim.size == 0:
                continue
            for i, ci in enumerate(cats):
                for j, cj in enumerate(cats):
                    if ci in idx and cj in idx:
                        combined[idx[ci], idx[cj]] += alpha * float(sim[i, j])

        # Threshold to form combined graph
        G = nx.Graph()
        G.add_nodes_from(cities)
        for i in range(n):
            for j in range(i + 1, n):
                if combined[i, j] >= self.tau:
                    G.add_edge(cities[i], cities[j], weight=float(combined[i, j]))

        if G.number_of_edges() == 0:
            self.ax_net.text(0.5, 0.5, "No edges at this threshold",
                             ha="center", va="center")
            self.ax_net.axis("off")
            return

        pos = nx.spring_layout(G, seed=42)
        edges = list(G.edges())
        widths = [G[u][v]['weight'] * 2 for u, v in edges]

        scores = self.project.final_scores.get(year, {})
        node_sizes = [scores.get(node, 0.0) * 1500 + 100 for node in G.nodes()]

        nx.draw_networkx_edges(G, pos, ax=self.ax_net, width=widths, alpha=0.6)
        nx.draw_networkx_nodes(G, pos, ax=self.ax_net,
                               node_size=node_sizes,
                               node_color='skyblue',
                               edgecolors='black')
        nx.draw_networkx_labels(G, pos, ax=self.ax_net, font_size=8)

        self.ax_net.set_title(f"Combined Network — Year {year} (τ={self.tau:.2f})",
                              fontsize=12)
        self.ax_net.axis("off")

    # --------------------------
    # Ranking bar chart
    # --------------------------
    def draw_ranking(self, year: int):
        self.ax_rank.clear()
        scores = self.project.final_scores.get(year, {})
        if not scores:
            self.ax_rank.text(0.5, 0.5, "No ranking data",
                              ha="center", va="center")
            self.ax_rank.axis("off")
            return

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:20]
        names = [r[0] for r in ranked][::-1]
        vals = [r[1] for r in ranked][::-1]
        y_pos = np.arange(len(names))

        self.ax_rank.barh(y_pos, vals, color='coral')
        self.ax_rank.set_yticks(y_pos)
        self.ax_rank.set_yticklabels(names, fontsize=8)
        self.ax_rank.invert_yaxis()
        self.ax_rank.set_title(f"Top Cities — Year {year}", fontsize=12)
        self.ax_rank.set_xlabel("Score")

    # --------------------------
    # Weights bar chart
    # --------------------------
    def draw_weights(self):
        self.ax_weights.clear()
        metrics = ['Degree', 'Closeness', 'Betweenness', 'Eigenvector']
        self.ax_weights.bar(metrics, self.w,
                            color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        self.ax_weights.set_ylim(0, 1)
        self.ax_weights.set_title(f"Weights ({self.method.capitalize()})", fontsize=12)
        for i, v in enumerate(self.w):
            self.ax_weights.text(i, v + 0.02, f"{v:.2f}",
                                 ha="center", fontsize=8)


# -------------------------------------------------------------
# Utility: Save Top K Ranked Cities
# -------------------------------------------------------------
def save_top_city_rankings(project: CPIProject, outdir: str, top_k: int = 5):
    os.makedirs(outdir, exist_ok=True)

    for year in project.years:
        scores = project.final_scores.get(year, {})
        if not scores:
            continue

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top = ranked[:top_k]

        df = pd.DataFrame(top, columns=["City", "Score"])
        df.to_csv(os.path.join(outdir, f"top_{top_k}_cities_{year}.csv"),
                  index=False)


# -------------------------------------------------------------
# Utility: Save Relation Properties (Reflexive, Symmetric, Transitive)
# -------------------------------------------------------------
def analyze_relation_properties(G: nx.Graph):
    V = list(G.nodes())
    E = set(G.edges())

    # Reflexive: For all v, (v,v) ∈ R
    reflexive = all((v, v) in E or (v, v) in G.edges() for v in V)

    # Symmetric: If (u,v) then (v,u)
    symmetric = all(((v, u) in E) for (u, v) in E)

    # Transitive: If (u,v) & (v,w) then (u,w)
    transitive = True
    for u in V:
        for v in V:
            if (u, v) in E:
                for w in V:
                    if (v, w) in E and (u, w) not in E and u != w:
                        transitive = False
                        break

    return reflexive, symmetric, transitive


def save_relation_property_reports(project: CPIProject, outdir: str, tau: float):
    os.makedirs(outdir, exist_ok=True)

    for cat in project.categories:
        for y in project.years:
            G = project.graphs[cat][y]
            reflexive, symmetric, transitive = analyze_relation_properties(G)

            with open(
                os.path.join(
                    outdir,
                    f"relation_properties_{sanitize_filename(cat)}_{y}.txt"
                ),
                "w",
                encoding="utf-8"
            ) as f:
                f.write(f"Category: {cat}\nYear: {y}\nTau: {tau}\n")
                f.write(f"Reflexive: {reflexive}\n")
                f.write(f"Symmetric: {symmetric}\n")
                f.write(f"Transitive: {transitive}\n")


# -------------------------------------------------------------
# Utility: Generate Demo Script
# -------------------------------------------------------------
def generate_demo_script(project: CPIProject, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "demo_script.txt")

    script = []
    script.append("DEMO NARRATION SCRIPT")
    script.append("=====================\n")

    for y in project.years:
        script.append(f"\nYEAR {y}:")
        ranked = sorted(project.final_scores[y].items(),
                        key=lambda x: x[1],
                        reverse=True)
        script.append("  Top 3 Cities:")
        for city, score in ranked[:3]:
            script.append(f"   - {city}: {score:.4f}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(script))


# -------------------------------------------------------------
# DISPLAY: ALL DIAGRAMS (HASSE → NETWORK → HEATMAP → RANKING)
# -------------------------------------------------------------
def display_all_diagrams_in_order(project: CPIProject, tau: float = None):
    import matplotlib
    matplotlib.use("TkAgg")

    if tau is None:
        tau = project.tau

    project.build_graphs_and_centralities(tau=tau)
    latest_year = max(project.years)

    print("\n============================================================")
    print("                 DISPLAYING HASSE DIAGRAMS")
    print("============================================================\n")

    # ------------------------------ H A S S E ------------------------------
    for cat in project.categories:
        edge_sets = {}
        for y in project.years:
            G = project.graphs[cat][y]
            edge_sets[y] = set(frozenset(e) for e in G.edges())

        _, H = build_hasse(edge_sets)

        plt.figure(figsize=(9, 7))
        pos = nx.spring_layout(H, seed=42)
        nx.draw_networkx_nodes(H, pos, node_size=900,
                               node_color="skyblue",
                               edgecolors="black")
        nx.draw_networkx_labels(H, pos)
        nx.draw_networkx_edges(H, pos, arrows=True, arrowstyle="->",
                               arrowsize=15)

        plt.title(f"HASSE DIAGRAM\nCategory: {cat}",
                  fontsize=18, fontweight="bold")
        plt.axis("off")
        plt.tight_layout()
        plt.show(block=True)
        plt.close()

    print("\n============================================================")
    print("                 DISPLAYING NETWORK DIAGRAMS")
    print("============================================================\n")

    # ---------------------------- N E T W O R K --------------------------
    for cat in project.categories:
        for y in project.years:
            G = project.graphs[cat][y]
            if G.number_of_nodes() == 0:
                continue

            plt.figure(figsize=(9, 7))
            pos = nx.spring_layout(G, seed=42)
            deg = dict(G.degree(weight="weight"))
            sizes = [deg.get(n, 0.0) * 200 + 120 for n in G.nodes()]

            edges = list(G.edges(data=True))
            widths = [d.get("weight", 0.0) * 2.0 for _, _, d in edges]

            nx.draw_networkx_edges(G, pos, width=widths, alpha=0.6)
            nx.draw_networkx_nodes(G, pos, node_size=sizes,
                                   node_color="lightgreen",
                                   edgecolors="black")
            nx.draw_networkx_labels(G, pos, font_size=9)

            plt.title(
                f"PRICE SIMILARITY NETWORK\nCategory: {cat} | Year: {y}",
                fontsize=18,
                fontweight="bold",
            )
            plt.axis("off")
            plt.tight_layout()
            plt.show(block=True)
            plt.close()

    print("\n============================================================")
    print("                    DISPLAYING HEATMAPS")
    print("============================================================\n")

    # ---------------------------- H E A T M A P S ------------------------
    for cat in project.categories:
        cities, sim = project.sim_matrices[cat][latest_year]
        if sim.size == 0:
            continue

        plt.figure(figsize=(12, 10))
        ax = plt.gca()
        im = ax.imshow(sim, cmap="viridis", vmin=0, vmax=1)

        ax.set_xticks(np.arange(len(cities)))
        ax.set_yticks(np.arange(len(cities)))
        ax.set_xticklabels(cities, rotation=75, fontsize=8, ha="right")
        ax.set_yticklabels(cities, fontsize=8)

        ax.set_xticks(np.arange(-0.5, len(cities), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(cities), 1), minor=True)
        ax.grid(which="minor", color="black", linestyle="-", linewidth=0.25)

        plt.title(
            f"PRICE SIMILARITY HEATMAP\nCategory: {cat} | Year: {latest_year}",
            fontsize=18, fontweight="bold",
        )
        cbar = plt.colorbar(im)
        cbar.set_label("Cosine Similarity", fontsize=10)

        plt.tight_layout()
        plt.show(block=True)
        plt.close()

    print("\n============================================================")
    print("                 DISPLAYING FINAL RANKING")
    print("============================================================\n")

    # ------------------------------- R A N K I N G -----------------------
    scores = project.final_scores[latest_year]
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    cities = [x[0] for x in ranked][::-1]
    vals = [x[1] for x in ranked][::-1]

    plt.figure(figsize=(12, 10))
    y_pos = np.arange(len(cities))

    plt.barh(y_pos, vals, color="coral", edgecolor="black")
    plt.yticks(y_pos, cities)
    plt.title(
        f"FINAL CITY RANKINGS — YEAR {latest_year}",
        fontsize=22,
        fontweight="bold"
    )
    plt.xlabel("Final Score")
    plt.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show(block=True)
    plt.close()


###############################################################
# MAIN ENTRYPOINT
###############################################################

def main():
    print("\n" + "=" * 80)
    print("TEMPORAL AND CATEGORY-BASED PRICE SIMILARITY NETWORK ANALYSIS")
    print("=" * 80 + "\n")

    # ----------------------------------------------------------
    # 1) LOAD DATA
    # ----------------------------------------------------------
    try:
        df = safe_load_excel(EXCEL_PATH)
    except Exception as e:
        print("FAILED TO LOAD EXCEL:", e)
        return

    if "Category" not in df.columns:
        df["Category"] = df["Product"].apply(map_product_to_category)

    # ----------------------------------------------------------
    # 2) Build Project
    # ----------------------------------------------------------
    project = CPIProject(df, tau=DEFAULT_TAU)
    project.build_graphs_and_centralities(tau=DEFAULT_TAU)
    project.aggregate(weighting_method="equal")

    # ----------------------------------------------------------
    # 3) GENERATE ALL REPORT FILES (CSV + PNG)
    # ----------------------------------------------------------
    print("Saving centrality & score reports...")
    project.save_static_reports(REPORT_DIR)

    print("Saving Hasse & Network PNGs...")
    project.save_hasse_and_network_pngs(REPORT_DIR)

    print("Saving relation property reports...")
    save_relation_property_reports(project, REPORT_DIR, tau=DEFAULT_TAU)

    print("Saving top city ranking reports...")
    save_top_city_rankings(project, REPORT_DIR, top_k=5)

    print("Saving demo narration script...")
    generate_demo_script(project, REPORT_DIR)

    # ----------------------------------------------------------
    # 4) INTERACTIVE GUI
    # ----------------------------------------------------------
    print("\nLaunching interactive GUI...")
    viz = InteractiveMatplotlib(project)
    plt.show(block=True)  # BLOCKS UNTIL CLOSED

    # ----------------------------------------------------------
    # 5) DISPLAY ALL DIAGRAMS IN ORDER
    # ----------------------------------------------------------
    print("\nInteractive session ended.")
    print("Now displaying all diagrams...")

    display_all_diagrams_in_order(project, tau=DEFAULT_TAU)

    print("\nAll tasks complete!")
    print("Reports saved to:", os.path.abspath(REPORT_DIR))


if __name__ == "__main__":
    main()
