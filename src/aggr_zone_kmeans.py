"""Build robust aggregation zones for a power network.

Method summary:
1) Compute a PTDF matrix and convert bus-to-bus PTDF similarity into an
   electrical distance proxy.
2) Fuse electrical similarity with physical branch coupling to build a weighted
   graph.
3) Apply spectral clustering and select the number of zones with a robustness
   score that combines silhouette, normalized-cut, and connectivity checks.

This follows standard graph-partitioning ideas from:
- Shi and Malik (2000), Normalized Cuts and Image Segmentation.
- von Luxburg (2007), A Tutorial on Spectral Clustering.

And it uses PTDF-derived electrical influence, as commonly done in market
zoning and network reduction practice.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from pandapower import runpp
from pandapower.networks.power_system_test_cases import case39
from pandapower.networks.power_system_test_cases import case118
from pandapower.networks.power_system_test_cases import case145
from pandapower.networks.power_system_test_cases import case300
from pandapower.plotting.simple_plot import simple_plot
from pandapower.pypower.idx_brch import BR_STATUS, BR_X, F_BUS, T_BUS
from pandapower.pypower.idx_bus import BUS_I
from pandapower.pypower.makePTDF import makePTDF
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.cluster import SpectralClustering


def _canonical_bus_numbers(net, ppc: Dict[str, np.ndarray]) -> np.ndarray:
	"""Return human-facing bus numbers (IEEE format when available)."""
	if "name" in net.bus.columns and len(net.bus) > 0:
		name_vals = net.bus.loc[list(net.bus.index), "name"].to_numpy()
		try:
			name_as_int = np.array([int(str(v)) for v in name_vals], dtype=int)
			if len(name_as_int) == ppc["bus"].shape[0]:
				return name_as_int
		except (TypeError, ValueError):
			pass

	bus_numbers = ppc["bus"][:, BUS_I].astype(int)
	if bus_numbers.size and int(np.min(bus_numbers)) == 0:
		return bus_numbers + 1
	return bus_numbers


def _normalized_cut(labels: np.ndarray, W: np.ndarray) -> float:
	"""Lower is better."""
	k = len(np.unique(labels))
	if k <= 1:
		return np.inf
	total = 0.0
	for c in np.unique(labels):
		S = labels == c
		notS = ~S
		cut = np.sum(W[np.ix_(S, notS)])
		assoc = np.sum(W[np.ix_(S, np.ones(len(labels), dtype=bool))])
		total += cut / max(assoc, 1e-12)
	return float(total)


def _connectivity_penalty(labels: np.ndarray, adj_bool: np.ndarray) -> float:
	"""Fraction of clusters that are disconnected in the physical graph."""
	disconnected = 0
	clusters = np.unique(labels)

	for c in clusters:
		nodes = np.where(labels == c)[0]
		if len(nodes) <= 1:
			continue

		seen = set()
		stack = [int(nodes[0])]
		node_set = set(int(x) for x in nodes)
		while stack:
			u = stack.pop()
			if u in seen:
				continue
			seen.add(u)
			nbrs = np.where(adj_bool[u])[0]
			for v in nbrs:
				v = int(v)
				if v in node_set and v not in seen:
					stack.append(v)

		if len(seen) < len(nodes):
			disconnected += 1

	return disconnected / max(len(clusters), 1)


def _branch_adjacency(ppc: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Build bus-to-bus adjacency from in-service branches.

	Returns:
		A_topo: Weighted adjacency where each edge weight is inverse reactance
			(1/|x|), normalized to [0, 1]. Higher means stronger physical coupling.
		A_bool: Boolean adjacency used for connectivity checks inside clusters.
		A_x: Raw reactance adjacency (|x|), averaged if parallel branches exist.
	"""
	bus_numbers = ppc["bus"][:, BUS_I].astype(int)
	num_to_idx = {b: i for i, b in enumerate(bus_numbers)}
	n = len(bus_numbers)

	A_topo = np.zeros((n, n), dtype=float)
	A_bool = np.zeros((n, n), dtype=bool)
	A_x_sum = np.zeros((n, n), dtype=float)
	A_x_count = np.zeros((n, n), dtype=float)

	for row in ppc["branch"]:
		if int(row[BR_STATUS]) == 0:
			continue
		f_bus = int(row[F_BUS])
		t_bus = int(row[T_BUS])
		if f_bus not in num_to_idx or t_bus not in num_to_idx:
			continue
		i = num_to_idx[f_bus]
		j = num_to_idx[t_bus]
		x = abs(float(row[BR_X]))
		coupling = 1.0 / max(x, 1e-6)
		A_x_sum[i, j] += x
		A_x_sum[j, i] += x
		A_x_count[i, j] += 1.0
		A_x_count[j, i] += 1.0
		A_topo[i, j] += coupling
		A_topo[j, i] += coupling
		A_bool[i, j] = True
		A_bool[j, i] = True

	if np.max(A_topo) > 0:
		A_topo /= np.max(A_topo)
	A_x = np.divide(A_x_sum, np.maximum(A_x_count, 1.0))
	return A_topo, A_bool, A_x


def _ptdf_distance(ptdf: np.ndarray) -> np.ndarray:
	"""Correlation-based electrical distance from PTDF columns."""
	P = ptdf - np.mean(ptdf, axis=1, keepdims=True)
	C = np.corrcoef(P, rowvar=False)
	C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
	C = np.clip(C, -1.0, 1.0)
	D = np.sqrt(np.clip(2.0 * (1.0 - C), 0.0, None))
	np.fill_diagonal(D, 0.0)
	return D

def _choose_k(
	W: np.ndarray,
	D: np.ndarray,
	adj_bool: np.ndarray,
	k_candidates: Iterable[int],
) -> Tuple[int, np.ndarray, List[Tuple[int, float, float, float, float]]]:
	"""Pick k via a composite robustness score."""
	report: List[Tuple[int, float, float, float, float]] = []
	best = (-np.inf, None, None)

	for k in k_candidates:
		labels = SpectralClustering(n_clusters=k, affinity="precomputed", assign_labels="kmeans", random_state=None).fit_predict(W)
		sil = silhouette_score(D, labels, metric="precomputed")
		ncut = _normalized_cut(labels, W)
		disc = _connectivity_penalty(labels, adj_bool)
		score = sil - 0.5 * ncut - 0.8 * disc
		report.append((k, score, sil, ncut, disc))
		if score > best[0]:
			best = (score, k, labels)

	if best[1] is None or best[2] is None:
		raise RuntimeError("Could not determine a valid number of zones.")
	return int(best[1]), best[2], report


def _plot_colored_busbars(net, labels: np.ndarray, output_path: Path) -> None:
	"""Plot buses using one color per zone and save the figure."""
	zones = np.sort(np.unique(labels))
	cmap = plt.colormaps["tab20"]
	zone_to_color = {int(z): cmap(i % 20) for i, z in enumerate(zones)}
	bus_colors = [zone_to_color[int(z)] for z in labels]

	simple_plot(
		net,
		bus_size=0.9,
		bus_color=bus_colors,
		line_color="lightgray",
		trafo_color="gray",
		show_plot=False,
	)

	handles = [
		plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=zone_to_color[int(z)], markersize=8, label=f"Zone {int(z)}")
		for z in zones
	]
	plt.legend(handles=handles, title="Aggregation Zones", loc="upper left", frameon=True)
	plt.title("Network Aggregation Zones (Colored Busbars)")
	plt.tight_layout()
	plt.savefig(output_path, dpi=220)
	plt.show()
	plt.close()


def _build_bus_positions(G: nx.Graph, net) -> Dict[int, Tuple[float, float]]:
	"""Use existing geodata when available, otherwise deterministic spring layout."""
	if hasattr(net, "bus_geodata") and len(net.bus_geodata) > 0:
		needed = set(int(n) for n in G.nodes)
		available = set(int(i) for i in net.bus_geodata.index)
		if needed.issubset(available):
			x = net.bus_geodata.loc[list(G.nodes), "x"].to_numpy(dtype=float)
			y = net.bus_geodata.loc[list(G.nodes), "y"].to_numpy(dtype=float)
			if np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
				return {int(n): (float(px), float(py)) for n, px, py in zip(G.nodes, x, y)}

	return nx.spring_layout(G, seed=42, k=1.25 / max(np.sqrt(max(G.number_of_nodes(), 1)), 1.0))


def _plot_annotated_network(
	labels: np.ndarray,
	bus_numbers: np.ndarray,
	A_bool: np.ndarray,
	D_elec: np.ndarray,
	A_x: np.ndarray,
	net,
	output_path: Path,
) -> None:
	"""Plot node IDs and edge labels with electrical distance and reactance."""
	G = nx.Graph()
	for i, bus_num in enumerate(bus_numbers):
		G.add_node(int(i), bus_number=int(bus_num), zone=int(labels[i]))

	n = len(bus_numbers)
	for i in range(n):
		for j in range(i + 1, n):
			if A_bool[i, j]:
				G.add_edge(
					int(i),
					int(j),
					elec_dist=float(D_elec[i, j]),
					x=float(A_x[i, j]),
				)

	if G.number_of_nodes() == 0:
		return

	pos = _build_bus_positions(G, net)
	zones = np.sort(np.unique(labels))
	cmap = plt.colormaps["tab20"]
	zone_to_color = {int(z): cmap(i % 20) for i, z in enumerate(zones)}
	node_colors = [zone_to_color[int(labels[node])] for node in G.nodes]

	size = min(36.0, max(18.0, 6.0 + 0.8 * np.sqrt(G.number_of_nodes())))
	plt.figure(figsize=(size, size))
	nx.draw_networkx_edges(G, pos, edge_color="#888888", width=0.8, alpha=0.6)
	nx.draw_networkx_nodes(G, pos, node_size=160, node_color=node_colors, edgecolors="black", linewidths=0.45)

	node_labels = {node: str(int(bus_numbers[node])) for node in G.nodes}
	nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=8, font_weight="bold")

	edge_labels = {
		(u, v): f"d={data['elec_dist']:.3f}\nx={data['x']:.3f}"
		for u, v, data in G.edges(data=True)
	}
	nx.draw_networkx_edge_labels(
		G,
		pos,
		edge_labels=edge_labels,
		font_size=6,
		rotate=False,
		label_pos=0.5,
		bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.2},
	)

	handles = [
		plt.Line2D(
			[0],
			[0],
			marker="o",
			color="w",
			markerfacecolor=zone_to_color[int(z)],
			markersize=8,
			label=f"Zone {int(z)}",
		)
		for z in zones
	]
	plt.legend(handles=handles, title="Aggregation Zones", loc="upper left", frameon=True)
	plt.title("Annotated Network: Bus Labels, Electrical Distance, and Reactance")
	plt.axis("off")
	plt.tight_layout()
	plt.savefig(output_path, dpi=260)
	plt.show()
	plt.close()


def build_aggregation_zones() -> None:
	net = case39()
	#net = case118()
	#net = case145()
	#net = case300()
	runpp(net)
	ppc = net._ppc

	ptdf = makePTDF(ppc["baseMVA"], ppc["bus"], ppc["branch"])
	nbus = ppc["bus"].shape[0]

	A_topo, A_bool, A_x = _branch_adjacency(ppc)
	D_elec = _ptdf_distance(ptdf)

	nonzero_dist = D_elec[D_elec > 0]
	sigma = float(np.median(nonzero_dist)) if nonzero_dist.size else 1.0
	A_elec = np.exp(-(D_elec ** 2) / (2.0 * sigma ** 2))

	# Keep only physically connected bus pairs (branch adjacency), then
	# strengthen/weaken each physical edge using PTDF-based proximity.
	W = A_topo * (0.25 + 0.75 * A_elec)

	k_min = 3
	k_max = min(12, max(4, nbus // 8))
	k_star, labels, report = _choose_k(W, D_elec, A_bool, range(k_min, k_max + 1))

	bus_numbers = _canonical_bus_numbers(net, ppc)
	out_dir = Path(__file__).parent

	np.savetxt(out_dir / "ptdf.csv", ptdf, delimiter=",")
	np.savetxt(out_dir / "A_elec.csv", A_elec, delimiter=",", fmt="%.8f")
	np.savetxt(out_dir / "D_elec.csv", D_elec, delimiter=",", fmt="%.8f")
	np.savetxt(out_dir / "A_topo.csv", A_topo, delimiter=",", fmt="%.8f")
	np.savetxt(out_dir / "A_bool.csv", A_bool.astype(int), delimiter=",", fmt="%d")

	zone_csv = out_dir / "aggregation_zones.csv"
	header = "bus_idx,bus_number,zone_id"
	bus_idx = np.arange(len(bus_numbers), dtype=int)
	zone_rows = np.column_stack([bus_idx, bus_numbers, labels])
	np.savetxt(zone_csv, zone_rows, delimiter=",", fmt="%d", header=header, comments="")

	summary_csv = out_dir / "aggregation_zone_scores.csv"
	summary_header = "k,score,silhouette,normalized_cut,disconnected_fraction"
	np.savetxt(
		summary_csv,
		np.array(report),
		delimiter=",",
		header=summary_header,
		comments="",
		fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f"],
	)

	fig_path = out_dir / "aggregation_zones_colored_busbars.png"
	_plot_colored_busbars(net, labels, fig_path)
	annotated_fig_path = out_dir / "aggregation_zones_annotated_graph.png"
	_plot_annotated_network(labels, bus_numbers, A_bool, D_elec, A_x, net, annotated_fig_path)

	print(f"PTDF shape: {ptdf.shape}")
	print(f"Selected number of zones: k={k_star}")
	print(
		f"Saved: {zone_csv.name}, {summary_csv.name}, ptdf.csv, "
		f"A_elec.csv, A_topo.csv, A_bool.csv, {fig_path.name}, {annotated_fig_path.name}"
	)
	print("\nZone composition (bus numbers):")
	for z in sorted(np.unique(labels)):
		members = bus_numbers[labels == z]
		members_sorted = np.sort(members)
		print(f"  Zone {int(z):2d} -> {members_sorted.tolist()}")


if __name__ == "__main__":
	build_aggregation_zones()



