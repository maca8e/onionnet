import numpy as np
import pandas as pd
from graph_tool.all import Graph, GraphView, graph_draw, shortest_distance
from graph_tool.topology import label_components, label_out_component
from collections import deque
from typing import Dict, Tuple, List, Any

try:
    from IPython.display import display
    IPYTHON_AVAILABLE = True
except ImportError:
    IPYTHON_AVAILABLE = False

"""
This module defines the OnionNetGraph class, which serves as the core graph structure for the OnionNet project.
It uses graph-tool for graph representation and provides mapping functions for custom vertex identifiers and layers.
"""

#########################################
# Core Graph and Mappings
#########################################
class OnionNetGraph:
    """
    Core graph structure for the OnionNet project.
    
    This class encapsulates a graph_tool.Graph object and provides methods for mapping custom identifiers,
    layers, and handling categorical properties. It maintains several dictionaries for translating between
    user-defined identifiers and internal representations.
    
    Attributes:
        graph (Graph): The underlying graph_tool.Graph object.
        custom_id_to_vertex_index (Dict[Tuple[int, int], int]): Mapping from custom ID tuple (layer, node_id) to vertex index.
        vertex_index_to_custom_id (Dict[int, Tuple[int, int]]): Reverse mapping from vertex index to custom ID tuple.
        categorical_mappings (Dict[str, Dict[str, Dict[str, Dict]]]):
            Unified mappings for all categorical properties.  The top-level
            keys are ``'vertex'`` and ``'edge'``; each property under these
            stores a ``str_to_int`` and ``int_to_str`` dictionary.
    """
    def __init__(self, directed: bool = True):
        """
        Initialize the OnionNetGraph.
        
        Parameters:
            directed (bool, optional): Determines if the graph is directed. Defaults to True.
        
        The constructor initializes the underlying graph_tool.Graph and sets up dictionaries for custom ID mappings and
        categorical properties. It also creates vertex properties for layer and node identifiers.
        """
        self.graph = Graph(directed=directed)
        
        # Mapping dictionaries for custom IDs
        self.custom_id_to_vertex_index: Dict[Tuple[int, int], int] = {}
        self.vertex_index_to_custom_id: Dict[int, Tuple[int, int]] = {}

        # Unified mapping for all categorical properties
        # ``kind`` is either ``'vertex'`` or ``'edge'`` and ``prop`` is the
        # property name.  Each mapping holds both ``str_to_int`` and
        # ``int_to_str`` dictionaries for round-trip conversion.
        self.categorical_mappings: Dict[str, Dict[str, Dict[str, Dict]]] = {
            'vertex': {},
            'edge': {},
        }

        # Initialize core vertex properties for layer and node identifiers
        # These are now stored under the more concise names ``layer`` and
        # ``node_id`` to align with the unified categorical mapping structure.
        self.graph.vp['layer'] = self.graph.new_vertex_property('int64_t')
        self.graph.vp['node_id'] = self.graph.new_vertex_property('int64_t')
    
    def _map_category(self, kind: str, prop: str, value: str) -> int:
        """Map a categorical value to an integer code.

        Parameters
        ----------
        kind : str
            Either ``'vertex'`` or ``'edge'`` depending on the dimension of the
            property.
        prop : str
            The property name to map under.
        value : str
            The string value to be encoded.

        Returns
        -------
        int
            The integer code associated with ``value`` for the given property.
        """
        mapping = self.categorical_mappings[kind].setdefault(
            prop, {'str_to_int': {}, 'int_to_str': {}}
        )
        s2i = mapping['str_to_int']
        i2s = mapping['int_to_str']
        if value in s2i:
            return s2i[value]
        code = len(s2i)
        s2i[value] = code
        i2s[code] = value
        return code

    def _map_layer(self, layer_name: str) -> int:
        """Compatibility wrapper for mapping layer names.

        Delegates to :meth:`_map_category` using the ``'vertex'`` kind and the
        property name ``'layer'``.
        """
        return self._map_category('vertex', 'layer', layer_name)

    def _map_node_id(self, node_id_str: str) -> int:
        """Compatibility wrapper for mapping node identifiers.

        Delegates to :meth:`_map_category` using the ``'vertex'`` kind and the
        property name ``'node_id'``.
        """
        return self._map_category('vertex', 'node_id', node_id_str)
