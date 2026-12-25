"""Bounded public topology parsed from the canonical prompt alone."""

from dataclasses import dataclass
import json
import re

from ncm_lab.block8.spatial_input_serialization import DIRECTIONS, parse_table
from ncm_lab.runtime.io import canonical_hash


SCHEMA = "block8_public_relations_v1"
PREFIX = (151644, 872, 198)
SUFFIX = (151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271)
MAZE_PREFIX = PREFIX + (44, 9832, 12026)
GRAPH_PREFIX = PREFIX + (92669, 12822, 525)
GRAPH_CLAUSE = "Return only the chosen vertex label."
GRAPH_QUESTION = re.compile(
    r"Directed edges are (.+)\. Starting at (v(?:0|[1-9][0-9]*)), which of "
    r"(v(?:0|[1-9][0-9]*)) or (v(?:0|[1-9][0-9]*)) is reachable by following directed edges\?\n"
    + re.escape(GRAPH_CLAUSE)
)
VERTEX = re.compile(r"v(?:0|[1-9][0-9]*)")
MAX_NODES = 71
MAX_ARCS = 140
MAX_PROMPT = 4096
MAX_BODY = 32768
MAX_ADDRESS = 95


@dataclass(frozen=True)
class PublicGraph:
    kind: str
    vertices: tuple
    edges: tuple
    source: int
    anchors: tuple
    offset: int = 0

    def __post_init__(self):
        count = len(self.vertices)
        if (self.kind not in ("maze", "graph") or not 1 <= count <= MAX_NODES
                or len(set(self.vertices)) != count or len(self.edges) > MAX_ARCS
                or len(set(self.edges)) != len(self.edges) or type(self.source) is not int
                or not 0 <= self.source < count or len(self.anchors) != (1 if self.kind == "maze" else 2)
                or any(type(index) is not int or not 0 <= index < count for index in self.anchors)
                or type(self.offset) is not int or self.offset < 0
                or self.kind == "maze" and self.offset + 7 > MAX_ADDRESS):
            raise ValueError("a bounded public relation graph and visible offset are required")
        for left, right, direction in self.edges:
            if (any(type(index) is not int or not 0 <= index < count for index in (left, right))
                    or direction not in (range(4) if self.kind == "maze" else (4,))):
                raise ValueError("a public incidence has an invalid endpoint or relation")

    def identity(self):
        return canonical_hash([SCHEMA, self.kind, self.vertices, self.edges, self.source, self.anchors])


def graph_question(edges, start, options):
    return (f"Directed edges are {json.dumps(edges)}. Starting at {start}, which of {options[0]} "
            f"or {options[1]} is reachable by following directed edges?\n{GRAPH_CLAUSE}")


def table_graph(text, offset=0):
    board, start, goal = parse_table(text)
    vertices = tuple((row, column) for row, line in enumerate(board)
                     for column, cell in enumerate(line) if cell == ".")
    indices = {cell: index for index, cell in enumerate(vertices)}
    edges = tuple((index, indices[row + dr, column + dc], direction)
                  for index, (row, column) in enumerate(vertices)
                  for direction, (_, dr, dc) in enumerate(DIRECTIONS)
                  if (row + dr, column + dc) in indices)
    if len(vertices) > MAX_NODES or len(edges) > MAX_ARCS or offset < 0 or offset + 7 > MAX_ADDRESS:
        raise ValueError("the public maze exceeds the registered relation geometry")
    return PublicGraph("maze", vertices, edges, indices[tuple(goal)], (indices[tuple(start)],), offset)


def directed_graph(text, offset=0):
    match = GRAPH_QUESTION.fullmatch(text)
    if match is None:
        raise ValueError("the marked graph requires its canonical public question")
    edges = json.loads(match[1])
    start, first, second = match.groups()[1:]
    if (not isinstance(edges, list) or len(edges) > MAX_ARCS or first == second
            or any(not isinstance(edge, list) or len(edge) != 2
                   or any(not isinstance(value, str) or VERTEX.fullmatch(value) is None for value in edge)
                   for edge in edges)
            or len({tuple(edge) for edge in edges}) != len(edges)):
        raise ValueError("bounded unique directed public incidences are required")
    vertices = tuple(sorted({value for edge in edges for value in edge} | {start, first, second},
                            key=lambda value: int(value[1:])))
    if len(vertices) > MAX_NODES or graph_question(edges, start, (first, second)) != text or offset < 0:
        raise ValueError("the public graph exceeds its canonical bounded contract")
    indices = {vertex: index for index, vertex in enumerate(vertices)}
    triples = tuple(sorted((indices[left], indices[right], 4) for left, right in edges))
    return PublicGraph("graph", vertices, triples, indices[start], (indices[first], indices[second]), offset)


def routing(visible_ids):
    marker = tuple(visible_ids[:6])
    if marker not in (MAZE_PREFIX, GRAPH_PREFIX):
        return None
    if len(visible_ids) > MAX_PROMPT:
        raise ValueError("the activated prompt exceeds its relation input allowance")
    try:
        end = visible_ids.index(SUFFIX[0], len(PREFIX))
    except ValueError as error:
        raise ValueError("the public relation user body must have its canonical ending") from error
    if tuple(visible_ids[end:end + len(SUFFIX)]) != SUFFIX:
        raise ValueError("the relation input requires the canonical non-thinking wrapper")
    return "maze" if marker == MAZE_PREFIX else "graph", end, len(visible_ids) - end - len(SUFFIX)


class RelationParser:
    """The tokenizer is bound by the verified export loader or training setup."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def parse(self, visible_ids):
        route = routing(visible_ids)
        if route is None:
            return None
        kind, end, offset = route
        if self.tokenizer is None:
            raise ValueError("the relation parser needs its verified deployed tokenizer")
        text = self.tokenizer.decode(visible_ids[len(PREFIX):end], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
        if len(text) > MAX_BODY:
            raise ValueError("the public relation body exceeds its text allowance")
        return (table_graph if kind == "maze" else directed_graph)(text, offset)
