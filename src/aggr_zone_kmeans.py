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
import numpy as np
from pandapower import runpp
from pandapower.networks.power_system_test_cases import case118
from pandapower.plotting.simple_plot import simple_plot
from pandapower.pypower.idx_brch import BR_STATUS, BR_X, F_BUS, T_BUS
from pandapower.pypower.idx_bus import BUS_I
from pandapower.pypower.makePTDF import makePTDF


def _kmeans_pp(X: np.ndarray, k: int, n_init: int = 20, seed: int = 42) -> np.ndarray:
	"""Small k-means implementation with k-means++ init (no sklearn dependency)."""
	rng = np.random.default_rng(seed)
	best_labels = None
	best_inertia = np.inf
	n, _ = X.shape

	if k <= 0 or k > n:
		raise ValueError(f"Invalid k={k} for {n} samples")

	for init_id in range(n_init):
		centers = np.empty((k, X.shape[1]), dtype=float)
		first = rng.integers(0, n)
		centers[0] = X[first]

		for c in range(1, k):
			d2 = np.min(np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1)
			probs = d2 / np.sum(d2)
			choice = rng.choice(n, p=probs)
			centers[c] = X[choice]

		labels = np.zeros(n, dtype=int)
		for _ in range(100):
			dist = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
			new_labels = np.argmin(dist, axis=1)
			if np.array_equal(labels, new_labels):
				break
			labels = new_labels
			for c in range(k):
				members = X[labels == c]
				if len(members) == 0:
					centers[c] = X[rng.integers(0, n)]
				else:
					centers[c] = members.mean(axis=0)

		inertia = np.sum((X - centers[labels]) ** 2)
		if inertia < best_inertia:
			best_inertia = inertia
			best_labels = labels.copy()

		# Deterministic progression across inits, while still varying seeds.
		rng = np.random.default_rng(seed + init_id + 1)

	assert best_labels is not None
	return best_labels


def _distance_silhouette(labels: np.ndarray, D: np.ndarray) -> float:
	"""Silhouette score computed directly from a full distance matrix."""
	n = len(labels)
	unique = np.unique(labels)
	if len(unique) < 2:
		return -1.0

	sil = np.zeros(n, dtype=float)
	for i in range(n):
		own = labels[i]
		in_own = np.where(labels == own)[0]
		if len(in_own) <= 1:
			sil[i] = 0.0
			continue

		a_i = np.mean(D[i, in_own[in_own != i]])
		b_i = np.inf
		for other in unique:
			if other == own:
				continue
			grp = np.where(labels == other)[0]
			b_i = min(b_i, np.mean(D[i, grp]))
		sil[i] = (b_i - a_i) / max(a_i, b_i, 1e-12)
	return float(np.mean(sil))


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


def _branch_adjacency(ppc: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
	"""Return weighted and boolean adjacency from ppc branch data."""
	bus_numbers = ppc["bus"][:, BUS_I].astype(int)
	num_to_idx = {b: i for i, b in enumerate(bus_numbers)}
	n = len(bus_numbers)

	A_topo = np.zeros((n, n), dtype=float)
	A_bool = np.zeros((n, n), dtype=bool)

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
		A_topo[i, j] += coupling
		A_topo[j, i] += coupling
		A_bool[i, j] = True
		A_bool[j, i] = True

	if np.max(A_topo) > 0:
		A_topo /= np.max(A_topo)
	return A_topo, A_bool


def _ptdf_distance(ptdf: np.ndarray) -> np.ndarray:
	"""Correlation-based electrical distance from PTDF columns."""
	P = ptdf - np.mean(ptdf, axis=1, keepdims=True)
	C = np.corrcoef(P, rowvar=False)
	C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
	C = np.clip(C, -1.0, 1.0)
	D = np.sqrt(np.clip(2.0 * (1.0 - C), 0.0, None))
	np.fill_diagonal(D, 0.0)
	return D


def _spectral_labels(W: np.ndarray, k: int) -> np.ndarray:
	"""Ng-Jordan-Weiss style spectral embedding + k-means."""
	deg = np.sum(W, axis=1)
	inv_sqrt_deg = 1.0 / np.sqrt(np.clip(deg, 1e-12, None))
	Lsym = np.eye(W.shape[0]) - (inv_sqrt_deg[:, None] * W * inv_sqrt_deg[None, :])

	eigvals, eigvecs = np.linalg.eigh(Lsym)
	order = np.argsort(eigvals)
	U = eigvecs[:, order[:k]]
	U = U / np.clip(np.linalg.norm(U, axis=1, keepdims=True), 1e-12, None)
	return _kmeans_pp(U, k=k, n_init=30, seed=7)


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
		labels = _spectral_labels(W, k)
		sil = _distance_silhouette(labels, D)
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


def build_aggregation_zones() -> None:
	net = case118()
	runpp(net)
	ppc = net._ppc

	ptdf = makePTDF(ppc["baseMVA"], ppc["bus"], ppc["branch"])
	nbus = ppc["bus"].shape[0]

	A_topo, A_bool = _branch_adjacency(ppc)
	D_elec = _ptdf_distance(ptdf)

	nonzero_dist = D_elec[D_elec > 0]
	sigma = float(np.median(nonzero_dist)) if nonzero_dist.size else 1.0
	A_elec = np.exp(-(D_elec ** 2) / (2.0 * sigma ** 2))

	# Restrict to physical links; modulate by electrical proximity.
	W = A_topo * (0.25 + 0.75 * A_elec)

	k_min = 3
	k_max = min(12, max(4, nbus // 8))
	k_star, labels, report = _choose_k(W, D_elec, A_bool, range(k_min, k_max + 1))

	bus_numbers = ppc["bus"][:, BUS_I].astype(int)
	out_dir = Path(__file__).parent

	np.savetxt(out_dir / "ptdf.csv", ptdf, delimiter=",")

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

	print(f"PTDF shape: {ptdf.shape}")
	print(f"Selected number of zones: k={k_star}")
	print(f"Saved: {zone_csv.name}, {summary_csv.name}, ptdf.csv, {fig_path.name}")
	print("\nZone composition (bus numbers):")
	for z in sorted(np.unique(labels)):
		members = bus_numbers[labels == z]
		members_sorted = np.sort(members)
		print(f"  Zone {int(z):2d} -> {members_sorted.tolist()}")


if __name__ == "__main__":
	build_aggregation_zones()



