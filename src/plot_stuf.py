import numpy as np
import geojson
from pandapower.networks import mv_oberrhein
from pandapower.topology.create_graph import create_nxgraph
from pandapower.topology.graph_searches import calc_distance_to_bus, connected_components
from pandapower.plotting.simple_plot import simple_plot
from pandapower.run import runpp
from pandapower.plotting.plotting_toolbox import get_collection_sizes
from pandapower.plotting import create_line_collection, create_bus_collection, draw_collections, create_annotation_collection


# load example net (IEEE 9 buses)
net = mv_oberrhein()
# simple plot of net with existing geocoordinates or generated artificial geocoordinates
simple_plot(net, show_plot=True)

try:
    import seaborn
    colors = seaborn.color_palette()
except:
    colors = ["b", "g", "r", "c", "y"]


net = mv_oberrhein()
sizes = get_collection_sizes(net)

lc = create_line_collection(net, net.line.index, color="grey", zorder=1) #create lines
bc = create_bus_collection(net, net.bus.index, size=sizes['bus'], color=colors[0], zorder=2) #create buses
# draw_collections([lc, bc], figsize=(8,6)) # plot lines and buses


buses = net.bus.index.tolist() # list of all bus indices
coords = net.bus.geo.apply(geojson.loads).apply(geojson.utils.coords).apply(next).values

bic = create_annotation_collection(size=sizes['bus'] * 1.5, texts=np.char.mod('%d', buses), coords=coords, zorder=10, color=colors[1])
draw_collections([lc, bc, bic], figsize=(80,60)) # plot lines, buses and bus indices

# net = mv_oberrhein()
# long_lines = net.line[net.line.length_km > 2.].index
# lc = create_line_collection(net, net.line.index, color="grey", zorder=1)
# lcl = create_line_collection(net, long_lines, color="g", zorder=2)

# runpp(net)
# low_voltage_buses = net.res_bus[net.res_bus.vm_pu < 0.98].index
# bc = create_bus_collection(net, net.bus.index, size=sizes['bus'], color=colors[0], zorder=10)
# bch = create_bus_collection(net, low_voltage_buses, size=sizes['bus'], color=colors[2], zorder=11)
# draw_collections([lc, lcl, bc, bch], figsize=(8,6))

# net = mv_oberrhein()
# lc = create_line_collection(net, net.line.index, color="grey", zorder=1) #create lines
# bc = create_bus_collection(net, net.bus.index, size=sizes['bus'], color=colors[0], zorder=2) #create buses
# sc = create_bus_collection(net, net.ext_grid.bus.values, patch_type="rect", size=sizes['bus'], color=colors[4], zorder=11)
# draw_collections([lc, bc, sc], figsize=(8,6)) # plot lines and buses

# net = mv_oberrhein()
# close_buses = set()
# for slack in net.ext_grid.bus:
#     d = calc_distance_to_bus(net, slack)
#     close_buses |= set(d[d < 5].index)

# bc = create_bus_collection(net, net.bus.index, size=sizes['bus'], color=colors[0], zorder=1)
# bch = create_bus_collection(net, close_buses, size=sizes['bus'], color=colors[2], zorder=2)
# lc = create_line_collection(net, net.line.index, zorder=1, color="grey")
# sc = create_bus_collection(net, net.ext_grid.bus.values, patch_type="rect", size=sizes['bus'], color=colors[4], zorder=11)
# draw_collections([lc, bc, bch, sc], figsize=(8,6))


# net = mv_oberrhein()
# mg = create_nxgraph(net, nogobuses=set(net.trafo.lv_bus.values) | set(net.trafo.hv_bus.values))
# collections = []
# for color, area in zip(colors, connected_components(mg)):
#     collections.append(create_bus_collection(net, area, size=sizes['bus'], color=color, zorder=2))
# collections.append(create_line_collection(net, net.line.index, zorder=1, color="grey"))
# collections.append(create_bus_collection(net, net.ext_grid.bus.values, patch_type="rect", size=sizes['bus'],
#                                               color=colors[4], zorder=11))
# draw_collections(collections, figsize=(8,6))

# net = mv_oberrhein()
# bc = create_bus_collection(net, net.bus.index, size=sizes['bus'], color=colors[0], zorder=10)
# lcd = create_line_collection(net, net.line.index, use_bus_geodata=True, color="grey", linewidths=2.)
# sc = create_bus_collection(net, net.ext_grid.bus.values, patch_type="rect", size=sizes['bus'],
#                                               color=colors[4], zorder=11)
# draw_collections([lcd, bc, sc])


# net = mv_oberrhein()
# bc = create_bus_collection(net, net.bus.index, size=sizes['bus'], color=colors[0], zorder=10)
# lcd = create_line_collection(net, lines=net.line.index, color="grey",alpha=0.8, linewidths=2., use_bus_geodata=True)
# lc = create_line_collection(net, lines=net.line.index, color="grey",alpha=0.8, linestyles="dashed", linewidths=2.)
# sc = create_bus_collection(net, net.ext_grid.bus.values, patch_type="rect", size=sizes['bus'],
#                                               color=colors[4], zorder=11)
# draw_collections([lc, lcd, bc, sc])