"""
topozoo.py
----------
Download and load real ISP backbone topologies from the Internet Topology Zoo
(Knight et al., IEEE JSAC 2011), used as real-world test instances for the
MBDT algorithms.

Data source
-----------
The Topology Zoo GML files are mirrored in the public GitHub repository
    https://github.com/mroughan/InternetTopologyZoo   (gml/ directory)
We download the raw GML for a curated list of well-known networks, cache them
under code/data/topzoo/, and load them with NetworkX.

The networks are converted to finite simple undirected graphs: directions,
self-loops, and parallel edges are collapsed, matching the model of the paper
(G = (V, E) a finite simple undirected graph).  Isolated vertices, if any, are
kept because they are meaningful for the model (an isolated station forces
k_max = 0).
"""

from __future__ import annotations

import os
import re
import time
import urllib.request
import networkx as nx

RAW_BASE = "https://raw.githubusercontent.com/mroughan/InternetTopologyZoo/main/gml"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "topzoo")

# A curated set of widely-cited Topology Zoo networks spanning a range of sizes
# (research/education backbones and commercial ISPs).
CURATED = [
    "Abilene",       # Internet2 (US)
    "Geant2012",     # pan-European research backbone
    "Renater2010",   # French NREN
    "Bics",          # BICS (European carrier)
    "Uunet",         # UUNET (large commercial ISP)
    "Cesnet201006",  # Czech NREN
    "Nsfnet",        # historical NSFNET backbone
    "Sinet",         # Japanese NREN
    "Janetbackbone", # UK JANET
    "Dfn",           # German research network
    "Cogentco",      # Cogent (large ISP)
    "Colt",          # COLT (European ISP)
    "GtsCe",         # GTS Central Europe
    "Interoute",     # Interoute
    "TataNld",       # Tata (India/global)
]


def download_all(names=None, verbose=True):
    """Download the curated GML files into DATA_DIR (skips already-cached ones).
    Returns the list of local file paths successfully available."""
    names = names or CURATED
    os.makedirs(DATA_DIR, exist_ok=True)
    paths = []
    for name in names:
        dst = os.path.join(DATA_DIR, name + ".gml")
        if not os.path.exists(dst):
            url = f"{RAW_BASE}/{name}.gml"
            data = None
            for attempt in range(4):             # retry transient SSL/network errors
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    data = urllib.request.urlopen(req, timeout=60).read()
                    break
                except Exception as e:           # noqa: BLE001
                    last = e
                    time.sleep(1.5 * (attempt + 1))
            if data is None:
                if verbose:
                    print(f"  FAILED {name}: {last}")
                continue
            with open(dst, "wb") as f:
                f.write(data)
            if verbose:
                print(f"  downloaded {name}.gml ({len(data)} bytes)")
        else:
            if verbose:
                print(f"  cached    {name}.gml")
        paths.append(dst)
    return paths


def _parse_gml_regex(path):
    """Minimal GML parser that tolerates parallel edges (which NetworkX's
    strict reader rejects).  Extracts node ids and edge source/target pairs.
    Returns a simple undirected nx.Graph."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    G = nx.Graph()
    # node [ ... id <int> ... ]
    for block in re.findall(r"node\s*\[(.*?)\]", text, flags=re.DOTALL):
        m = re.search(r"\bid\s+(\d+)", block)
        if m:
            G.add_node(int(m.group(1)))
    # edge [ ... source <int> ... target <int> ... ]
    for block in re.findall(r"edge\s*\[(.*?)\]", text, flags=re.DOTALL):
        s = re.search(r"\bsource\s+(\d+)", block)
        t = re.search(r"\btarget\s+(\d+)", block)
        if s and t:
            u, v = int(s.group(1)), int(t.group(1))
            if u != v:
                G.add_edge(u, v)                  # parallel edges collapse
    return G


def load_simple_graph(path):
    """Load a GML file and return a finite simple undirected graph.
    Falls back to a tolerant regex parser for files with parallel edges."""
    try:
        G0 = nx.read_gml(path, label="id")
        G = nx.Graph()
        G.add_nodes_from(G0.nodes())
        for u, v in G0.edges():
            if u != v:                            # drop self-loops
                G.add_edge(u, v)                  # parallel edges auto-collapsed
    except Exception:                             # noqa: BLE001  (duplicate edge etc.)
        G = _parse_gml_regex(path)
    # Relabel nodes 0..n-1 for a clean incidence matrix.
    return nx.convert_node_labels_to_integers(G)


def load_all(names=None, verbose=True):
    """Download (if needed) and load all curated topologies.
    Returns list of (name, graph)."""
    names = names or CURATED
    paths = download_all(names, verbose=verbose)
    out = []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            G = load_simple_graph(p)
            out.append((name, G))
        except Exception as e:                    # noqa: BLE001
            if verbose:
                print(f"  parse FAILED {name}: {e}")
    return out


if __name__ == "__main__":
    print("Downloading curated Internet Topology Zoo networks...")
    data = load_all()
    print(f"\nLoaded {len(data)} topologies:")
    for name, G in data:
        print(f"  {name:16s} n={G.number_of_nodes():4d}  m={G.number_of_edges():4d}"
              f"  connected={nx.is_connected(G) if G.number_of_nodes() else False}")
