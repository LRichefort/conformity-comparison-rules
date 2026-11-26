"""Footnote 10: census of reversals under arithmetic-mean rules (Proposition 6(iii)).

For every connected, irregular graph with 3 to 7 nodes (networkx graph atlas), a profile of
marginal benefits with a > 0 exists for which (Q*)'(0) and Q*(inf) - Q*(0) are non-zero with
opposite signs iff  u != 0, z != 0 and z is not a positive multiple of u, where
    u_j = sum_{i in N_j} 1/n_i - 1,   z_j = n_j - mean degree.
Expected output: 980 irregular networks, 49 without reversal.
"""
import numpy as np
import networkx as nx
from networkx.generators.atlas import graph_atlas_g

TOL = 1e-9


def admits_reversal(G):
    n = G.number_of_nodes()
    deg = np.array([G.degree(i) for i in range(n)], dtype=float)
    u = np.array([sum(1 / deg[i] for i in G[j]) for j in range(n)]) - 1
    z = deg - deg.mean()
    if np.linalg.norm(u) < TOL or np.linalg.norm(z) < TOL:
        return False
    k = (u @ z) / (u @ u)                    # z = k u ?
    positive_multiple = np.linalg.norm(z - k * u) < TOL and k > 0
    return not positive_multiple


def biregular_bipartite(G):
    """Bipartite with all agents of each side of the same degree (Proposition 6(v))."""
    if not nx.is_bipartite(G):
        return False
    X, Y = nx.bipartite.sets(G)
    return len({G.degree(i) for i in X}) == 1 and len({G.degree(i) for i in Y}) == 1


total = no_rev = 0
no_rev_graphs, bb_all = [], 0
for G in graph_atlas_g():
    n = G.number_of_nodes()
    if not (3 <= n <= 7) or not nx.is_connected(G):
        continue
    if len({d for _, d in G.degree()}) == 1:          # regular: aggregate invariance
        continue
    total += 1
    bb_all += biregular_bipartite(G)
    if not admits_reversal(G):
        no_rev += 1
        no_rev_graphs.append(G)

print(f"connected irregular networks with 3 to 7 agents: {total}")
print(f"without reversal under arithmetic rules:         {no_rev}")

# Consistency with Proposition 6(v): every biregular bipartite irregular network, hence every
# star, must be among the networks without reversal.
bb = [G for G in no_rev_graphs if biregular_bipartite(G)]
stars = [G for G in no_rev_graphs if max(d for _, d in G.degree()) == G.number_of_nodes() - 1
         and G.number_of_edges() == G.number_of_nodes() - 1]
assert len(bb) == bb_all, "a biregular bipartite network admits a reversal: contradicts Prop. 6(v)"
print(f"  of which biregular bipartite: {len(bb)} (all {bb_all} of them; stars: {len(stars)})")
