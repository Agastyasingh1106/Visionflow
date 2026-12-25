import uuid
from pathlib import Path
from typing import Any

import networkx as nx
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.db_models import (
    Event,
    Interaction,
    TrackedObject,
    Video,
    Zone,
)


def _format_ms(ms: int) -> str:
    total_sec = max(0, ms) / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec % 60
    return f"{mins:02d}:{secs:04.1f}"


def _interaction_edge_type(interaction_type: str) -> str:
    if interaction_type == "zone_entry":
        return "ENTERED_ZONE"
    if interaction_type == "hand_near_shelf":
        return "HAND_NEAR_SHELF"
    if interaction_type == "hand_near_torso_concealment_candidate":
        return "CONCEALMENT_MOTION"
    return "APPROACHED"


def _interaction_short_label(interaction_type: str) -> str:
    if interaction_type == "zone_entry":
        return "Zone Entry"
    if interaction_type == "zone_exit":
        return "Zone Exit"
    if interaction_type == "hand_near_shelf":
        return "Shelf Reach"
    if interaction_type == "hand_near_torso_concealment_candidate":
        return "Torso Motion"
    return interaction_type


def build_event_graph(
    db: Session,
    video_id: uuid.UUID,
    event_id: str | None = None,
    track_id: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Construct a reproducible NetworkX DiGraph from PostgreSQL records."""
    video = db.get(Video, video_id)
    if video is None:
        return {"nodes": [], "edges": []}

    tracks = list(
        db.scalars(
            select(TrackedObject)
            .where(TrackedObject.video_id == video_id)
            .order_by(TrackedObject.first_seen_ms.asc(), TrackedObject.track_id.asc())
        ).all()
    )
    zones = list(
        db.scalars(
            select(Zone)
            .where(Zone.video_id == video_id)
            .order_by(Zone.created_at.asc(), Zone.name.asc())
        ).all()
    )
    interactions = list(
        db.scalars(
            select(Interaction)
            .where(Interaction.video_id == video_id)
            .order_by(Interaction.start_ms.asc(), Interaction.id.asc())
        ).all()
    )
    events = list(
        db.scalars(
            select(Event)
            .where(Event.video_id == video_id)
            .options(selectinload(Event.participants), selectinload(Event.evidence))
            .order_by(Event.start_ms.asc(), Event.event_code.asc())
        ).all()
    )

    graph = nx.DiGraph()

    # Video node
    video_node_id = "V-001"
    graph.add_node(
        video_node_id,
        node_type="video",
        label=video_node_id,
        subtitle=video.filename,
        timestamp_ms=0,
        evidence_url=None,
        metadata={
            "video_id": str(video.id),
            "filename": video.filename,
            "duration_sec": video.duration_sec,
            "fps": video.fps,
            "total_detections": video.total_detections,
        },
    )

    # Person / tracked object nodes
    person_nodes: set[str] = set()
    for tr in tracks:
        nid = tr.track_id
        person_nodes.add(nid)
        graph.add_node(
            nid,
            node_type="person",
            label=nid,
            subtitle=tr.object_class,
            timestamp_ms=tr.first_seen_ms,
            evidence_url=None,
            metadata={
                "track_id": tr.track_id,
                "object_class": tr.object_class,
                "first_seen_ms": tr.first_seen_ms,
                "last_seen_ms": tr.last_seen_ms,
                "total_frames": tr.total_frames,
            },
        )

    # Zone / shelf nodes (S-01 for shelf, Z-01 for others)
    zone_node_by_uuid: dict[uuid.UUID, str] = {}
    shelf_counter = 0
    zone_counter = 0
    for zone in zones:
        if zone.zone_type == "shelf":
            shelf_counter += 1
            nid = f"S-{shelf_counter:02d}"
        else:
            zone_counter += 1
            nid = f"Z-{zone_counter:02d}"
        zone_node_by_uuid[zone.id] = nid
        graph.add_node(
            nid,
            node_type="zone",
            label=nid,
            subtitle=zone.name,
            timestamp_ms=None,
            evidence_url=None,
            metadata={
                "zone_id": str(zone.id),
                "name": zone.name,
                "zone_type": zone.zone_type,
            },
        )

    # Interaction nodes (A-001, A-002, ...)
    inter_node_by_db_id: dict[int, str] = {}
    for idx, inter in enumerate(interactions, start=1):
        nid = f"A-{idx:03d}"
        inter_node_by_db_id[inter.id] = nid
        graph.add_node(
            nid,
            node_type="interaction",
            label=nid,
            subtitle=_interaction_short_label(inter.interaction_type),
            timestamp_ms=inter.start_ms,
            evidence_url=None,
            metadata={
                "interaction_id": inter.id,
                "interaction_type": inter.interaction_type,
                "track_id": inter.track_id,
                "start_ms": inter.start_ms,
                "end_ms": inter.end_ms,
                "confidence": inter.confidence,
                "description": inter.description,
            },
        )

        # Ensure track node exists even if track was filtered from tracked_objects
        if inter.track_id not in person_nodes:
            person_nodes.add(inter.track_id)
            graph.add_node(
                inter.track_id,
                node_type="person",
                label=inter.track_id,
                subtitle="person",
                timestamp_ms=inter.start_ms,
                evidence_url=None,
                metadata={"track_id": inter.track_id},
            )

        graph.add_edge(
            inter.track_id,
            nid,
            relationship=_interaction_edge_type(inter.interaction_type),
        )

        if inter.zone_id and inter.zone_id in zone_node_by_uuid:
            znid = zone_node_by_uuid[inter.zone_id]
            graph.add_edge(nid, znid, relationship="OCCURRED_NEAR")
            # Direct contextual edge from person -> zone
            if inter.interaction_type == "zone_entry" and not graph.has_edge(inter.track_id, znid):
                graph.add_edge(inter.track_id, znid, relationship="ENTERED_ZONE")
            elif not graph.has_edge(inter.track_id, znid):
                graph.add_edge(inter.track_id, znid, relationship="APPROACHED")

    # Event & Evidence nodes
    ev_counter = 0
    for event in events:
        enid = event.event_code
        graph.add_node(
            enid,
            node_type="event",
            label=enid,
            subtitle=event.event_type.replace("_", " "),
            timestamp_ms=event.start_ms,
            evidence_url=None,
            metadata={
                "event_id": str(event.id),
                "event_code": event.event_code,
                "event_type": event.event_type,
                "title": event.title,
                "description": event.description,
                "start_ms": event.start_ms,
                "end_ms": event.end_ms,
                "review_status": event.review_status,
                "step_count": len(event.steps_json or []),
            },
        )
        graph.add_edge(video_node_id, enid, relationship="INVOLVES")

        for part in event.participants:
            if part.relationship_type == "INVOLVES_PERSON" and part.track_id in graph:
                graph.add_edge(enid, part.track_id, relationship="INVOLVES")
            elif part.zone_id and part.zone_id in zone_node_by_uuid:
                graph.add_edge(enid, zone_node_by_uuid[part.zone_id], relationship="OCCURRED_NEAR")

        for step in event.steps_json or []:
            inter_db_id = step.get("interaction_id")
            if inter_db_id in inter_node_by_db_id:
                graph.add_edge(enid, inter_node_by_db_id[inter_db_id], relationship="SUPPORTED_BY")

        for ev in sorted(event.evidence, key=lambda item: (item.timestamp_ms, item.id)):
            ev_counter += 1
            ev_nid = f"EV-{ev_counter:03d}"
            filename = Path(ev.frame_path).name
            image_url = f"/api/evidence/{video_id}/{filename}"
            graph.add_node(
                ev_nid,
                node_type="evidence",
                label=ev_nid,
                subtitle=f"{ev.evidence_type.replace('_', ' ')} ({_format_ms(ev.timestamp_ms)})",
                timestamp_ms=ev.timestamp_ms,
                evidence_url=image_url,
                metadata={
                    "evidence_id": ev.id,
                    "event_code": event.event_code,
                    "evidence_type": ev.evidence_type,
                    "timestamp_ms": ev.timestamp_ms,
                    "filename": filename,
                },
            )
            graph.add_edge(enid, ev_nid, relationship="SUPPORTED_BY")

    # Apply optional subgraph filtering (?event_id= or ?track_id=)
    selected_nodes: set[str] | None = None
    if event_id and event_id.strip():
        target = event_id.strip()
        matched_event_node: str | None = None
        for nid, data in graph.nodes(data=True):
            if data.get("node_type") == "event" and (
                nid.lower() == target.lower()
                or str(data.get("metadata", {}).get("event_id", "")).lower() == target.lower()
            ):
                matched_event_node = nid
                break

        if matched_event_node is None:
            return {"nodes": [], "edges": []}

        keep = {matched_event_node, video_node_id}
        keep.update(graph.successors(matched_event_node))
        # Also include zones reached from those interactions
        for nbr in list(keep):
            if graph.nodes[nbr].get("node_type") == "interaction":
                keep.update(graph.successors(nbr))
                keep.update(graph.predecessors(nbr))
        selected_nodes = keep

    if track_id and track_id.strip():
        target_track = track_id.strip()
        if target_track not in graph:
            return {"nodes": [], "edges": []}
        keep = {target_track, video_node_id}
        keep.update(graph.successors(target_track))
        keep.update(graph.predecessors(target_track))
        for nbr in list(keep):
            ntype = graph.nodes[nbr].get("node_type")
            if ntype in {"event", "interaction"}:
                keep.update(graph.successors(nbr))
        selected_nodes = keep if selected_nodes is None else (selected_nodes & keep)

    if selected_nodes is not None:
        graph = graph.subgraph(selected_nodes).copy()

    nodes_out: list[dict[str, Any]] = []
    for nid, data in graph.nodes(data=True):
        nodes_out.append(
            {
                "id": nid,
                "node_type": data["node_type"],
                "label": data["label"],
                "subtitle": data.get("subtitle"),
                "timestamp_ms": data.get("timestamp_ms"),
                "evidence_url": data.get("evidence_url"),
                "metadata": data.get("metadata", {}),
            }
        )

    edges_out: list[dict[str, Any]] = []
    for idx, (src, dst, data) in enumerate(graph.edges(data=True), start=1):
        edges_out.append(
            {
                "id": f"edge-{idx}",
                "source": src,
                "target": dst,
                "relationship": data["relationship"],
            }
        )

    return {"nodes": nodes_out, "edges": edges_out}
