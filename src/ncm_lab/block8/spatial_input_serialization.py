"""Reversible room tables built exclusively from public maze inputs."""

import json
import re


DIRECTIONS = (("N", -1, 0), ("E", 0, 1), ("S", 1, 0), ("W", 0, -1))
HEADER = (
    "Maze rooms. Zero-based row,column. N E S W columns show the open corridors. "
    "X means wall. A move is one cell. Adjacent rooms are two cells apart."
)
FOOTER = "Return only comma-separated uppercase N,E,S,W moves."
RASTER = re.compile(
    r"^Maze rows: (.+)\. # is a wall, \. is open\. Start at zero-based"
    r"(\[[0-9, ]+\]|\([0-9, ]+\)), goal(\[[0-9, ]+\]|\([0-9, ]+\))"
    r"\. Return only comma-separated N,E,S,W moves reaching the goal; no explanation\.$"
)


def public_maze(question):
    """Read the original public question without consulting its reference."""
    match = RASTER.fullmatch(question)
    if match is None:
        raise ValueError("the original public maze question has an unsupported format")
    rows = json.loads(match[1])
    endpoints = [json.loads(value.replace("(", "[").replace(")", "]")) for value in match.groups()[1:]]
    board, start, goal = geometry(rows, *endpoints)
    return [list(row) for row in board], list(start), list(goal)


def geometry(board, start, goal):
    if not isinstance(board, (list, tuple)) or len(board) not in (9, 13):
        raise ValueError("a supported square room lattice is required")
    size = len(board)
    if any(not isinstance(row, (str, list, tuple)) or len(row) != size
           or any(cell not in ("#", ".") for cell in row) for row in board):
        raise ValueError("maze cells must be square wall/open rows")
    rows = ["".join(row) for row in board]
    rooms = {(r, c) for r in range(1, size - 1, 2) for c in range(1, size - 1, 2)}
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            required_wall = r in (0, size - 1) or c in (0, size - 1) or r % 2 == c % 2 == 0
            if required_wall and cell != "#" or (r, c) in rooms and cell != ".":
                raise ValueError("maze cells do not have a reversible room-lattice geometry")
    for endpoint in (start, goal):
        if (not isinstance(endpoint, (list, tuple)) or len(endpoint) != 2
                or any(type(value) is not int for value in endpoint) or tuple(endpoint) not in rooms):
            raise ValueError("both endpoints must be public interior room coordinates")
    return rows, tuple(start), tuple(goal)


def render_table(board, start, goal):
    rows, start, goal = geometry(board, start, goal)
    lines, ports = [HEADER], {}
    for r in range(1, len(rows) - 1, 2):
        for c in range(1, len(rows) - 1, 2):
            values = [name if rows[r + dr][c + dc] == "." else "X" for name, dr, dc in DIRECTIONS]
            ports[r, c] = " ".join(values)
            lines.append(f"{r},{c} {ports[r, c]}")
    lines.extend((f"Goal {goal[0]},{goal[1]}",
                  f"Start {start[0]},{start[1]} {ports[start]}", FOOTER))
    return "\n".join(lines)


def coordinate(value):
    if re.fullmatch(r"(0|[1-9][0-9]*),(0|[1-9][0-9]*)", value) is None:
        raise ValueError("canonical unpadded row,column coordinates are required")
    return tuple(map(int, value.split(",")))


def parse_table(text):
    """Independently reconstruct every cell and require a canonical inverse."""
    if not isinstance(text, str) or "\r" in text or text.endswith("\n"):
        raise ValueError("canonical LF lines without a trailing newline are required")
    lines = text.split("\n")
    if len(lines) not in (20, 40) or lines[0] != HEADER or lines[-1] != FOOTER:
        raise ValueError("the complete fixed room table and public instructions are required")
    size = 9 if len(lines) == 20 else 13
    rooms = [(r, c) for r in range(1, size - 1, 2) for c in range(1, size - 1, 2)]
    ports = {}
    for here, line in zip(rooms, lines[1:-3], strict=True):
        fields = line.split(" ")
        if (len(fields) != 5 or coordinate(fields[0]) != here
                or any(value not in ("X", direction[0])
                       for value, direction in zip(fields[1:], DIRECTIONS, strict=True))):
            raise ValueError("every ordered room must have four consistent directional columns")
        ports[here] = fields[1:]
    goal_fields, start_fields = lines[-3].split(" "), lines[-2].split(" ")
    if (len(goal_fields) != 2 or goal_fields[0] != "Goal"
            or len(start_fields) != 6 or start_fields[0] != "Start"):
        raise ValueError("canonical public goal and repeated start fields are required")
    goal, start = coordinate(goal_fields[1]), coordinate(start_fields[1])
    if goal not in ports or start not in ports or start_fields[2:] != ports[start]:
        raise ValueError("endpoints or repeated public start ports differ")
    board = [["#"] * size for _ in range(size)]
    for (r, c), flags in ports.items():
        board[r][c] = "."
        for index, ((name, dr, dc), flag) in enumerate(zip(DIRECTIONS, flags, strict=True)):
            if flag == "X":
                continue
            neighbor = r + 2 * dr, c + 2 * dc
            if neighbor not in ports or ports[neighbor][(index + 2) % 4] != DIRECTIONS[(index + 2) % 4][0]:
                raise ValueError("opposing public ports disagree or open through the perimeter")
            if flag != name:
                raise ValueError("a directional port changed its canonical column")
            board[r + dr][c + dc] = "."
    if render_table(board, start, goal) != text:
        raise ValueError("the table is not a canonical lossless public representation")
    return board, list(start), list(goal)
