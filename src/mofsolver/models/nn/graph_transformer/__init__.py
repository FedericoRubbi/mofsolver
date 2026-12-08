# __init__.py
"""Graph transformer with node, edge, global and coordinate streams (after MiDi).

    graph_features   Node features X [B, n, dx], edge features E [B, n, n, de], global features y [B, dy] and ...
    layer            One layer of the graph transformer (MiDi's XEyTransformerLayer)
    masked_pooling   Mean, minimum, maximum and variance of features over masked axes, projected by a linear layer ...
    node_edge_block  Attention block of MiDi (Vignac et al
    transformer      Graph transformer with node, edge, global and coordinate streams, after MiDi (Vignac et al
"""
