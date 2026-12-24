"""Interactive directed knowledge graph with stable, selectable edge IDs."""

from collections import Counter
from html import escape
from math import atan2, degrees, hypot

import networkx as nx
import plotly.graph_objects as go


RELATION_LABELS = {
    "IS_A": "Là một dạng", "HAS_RISK_FACTOR": "Có yếu tố nguy cơ", "HAS_SYMPTOM": "Có thể có triệu chứng",
    "CAN_COMPLICATE": "Có thể dẫn đến biến chứng", "MANAGED_BY": "Kiểm soát bằng", "MEASURED_BY": "Đo bằng",
    "PRODUCED_BY": "Được tạo bởi", "INVOLVES": "Liên quan", "ESTIMATES_RISK": "Đánh giá nguy cơ bằng",
    "SUPPORTS_DIAGNOSTIC_ASSESSMENT": "Hỗ trợ đánh giá chẩn đoán bằng", "RISK_REDUCED_BY": "Giảm nguy cơ bằng",
    "HAS_SIDE_EFFECT": "Có thể gây tác dụng phụ", "AVOIDED_IN": "Nên tránh hoặc hạn chế khi có",
    "AFFECTED_BY": "Bị ảnh hưởng bởi",
}


def relation_label(edge, labels):
    predicate = RELATION_LABELS.get(edge["predicate"], edge["predicate"])
    return f'{labels[edge["head"]]} · {predicate} · {labels[edge["tail"]]}'


def evidence_graph_figure(labels, relations):
    network = nx.Graph()
    network.add_nodes_from(labels)
    network.add_edges_from((edge["head"], edge["tail"]) for edge in relations)
    positions = nx.spring_layout(network, seed=23)
    pairs = [tuple(sorted((edge["head"], edge["tail"]))) for edge in relations]
    counts, seen = Counter(pairs), Counter()
    line_x, line_y = [], []
    mid_x, mid_y, tip_x, tip_y, angles = [], [], [], [], []
    for edge, pair in zip(relations, pairs, strict=True):
        x, y = positions[edge["head"]]
        end_x, end_y = positions[edge["tail"]]
        dx, dy = end_x - x, end_y - y
        offset = (seen[pair] - (counts[pair] - 1) / 2) * .065 / (hypot(dx, dy) or 1)
        seen[pair] += 1
        if edge["head"] != pair[0]:
            offset = -offset
        x, y = x + offset * dy, y - offset * dx
        line_x.extend((x, x + dx, None))
        line_y.extend((y, y + dy, None))
        mid_x.append(x + .5 * dx)
        mid_y.append(y + .5 * dy)
        tip_x.append(x + .76 * dx)
        tip_y.append(y + .76 * dy)
        angles.append(degrees(atan2(dx, dy)))

    node_ink = "#17333b"
    figure = go.Figure([
        go.Scatter(x=line_x, y=line_y, mode="lines", line={"color": "#8294a9"}, hoverinfo="skip"),
        go.Scatter(x=tip_x, y=tip_y, mode="markers", hoverinfo="skip",
                   marker={"symbol": "triangle-up", "size": 9, "angle": angles, "color": "#58718c"},
                   unselected={"marker": {"opacity": 1}}),
        go.Scatter(x=[positions[key][0] for key in labels], y=[positions[key][1] for key in labels],
                   mode="markers+text", text=[escape(label) for label in labels.values()], textposition="top center",
                   textfont={"color": node_ink, "size": 14},
                   marker={"size": 12, "color": "#2563a6"}, hoverinfo="skip",
                   unselected={"marker": {"opacity": 1}, "textfont": {"color": node_ink}}),
        go.Scatter(x=mid_x, y=mid_y, mode="markers", name="Quan hệ", customdata=[edge["id"] for edge in relations],
                   text=[escape(relation_label(edge, labels)) for edge in relations], hovertemplate="%{text}<extra></extra>",
                   marker={"size": 13, "color": "#0f766e", "line": {"width": 1.5, "color": "#fff"}},
                   selected={"marker": {"color": "#a14d12", "size": 17}}, unselected={"marker": {"opacity": .75}}),
    ])
    figure.update_layout(
        height=min(670, max(295, len(labels) * 17)), showlegend=False, clickmode="event+select", dragmode="pan",
        margin={"l": 16, "r": 16, "t": 18, "b": 12},
        xaxis={"visible": False, "range": [-1.25, 1.25]},
        yaxis={"visible": False, "range": [-1.2, 1.2], "scaleanchor": "x"},
    )
    return figure
