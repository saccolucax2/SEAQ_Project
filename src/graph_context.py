import json
import os
from difflib import get_close_matches
from pathlib import Path
from neo4j import GraphDatabase

PKG_DIR = Path("/workspace/replication_package/rego-policy-miner-main")
DATA_CTX_DIR = PKG_DIR / "data_injection" / "data_contexts"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://neo4j:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

# Mappatura dei 6 casi studio: nome_app -> file data_context
APP_CONFIGS = {
    "ecommerce": "data_context_ecommerce.json",
    "employee": "data_context_employee.json",
    "logistics": "data_context_logistics.json",
    "healthcare": "data_context_healthcare.json",
    "social_media": "data_context_social_media.json",
    "education": "data_context_education.json",
}

# Dipendenze inter-servizio note dal paper (es. Fig. 5 per e-commerce)
EXTRA_EDGES = {
    "ecommerce": [
        (
            "Order Service",
            "Payment Service",
            "CALLS",
            {"protocol": "HTTP", "methods": ["POST"], "paths": ["/payment"]},
        ),
        (
            "Order Service",
            "Inventory Service",
            "CALLS",
            {"protocol": "HTTP", "methods": ["POST"], "paths": ["/inventory/update"]},
        ),
        (
            "Payment Service",
            "Shipping Service",
            "CALLS",
            {"protocol": "HTTP", "methods": ["POST"], "paths": ["/ship"]},
        ),
    ],
}


def get_driver():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def populate_all_apps(driver):
    """Popola Neo4j Community con i 6 casi studio separati dalla proprieta `app`."""
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

        for app, filename in APP_CONFIGS.items():
            ctx_path = DATA_CTX_DIR / filename
            with open(ctx_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 1. Gateway e EventBus dell'app
            session.run(
                """
                MERGE (:Gateway {name: 'API Gateway', app: $app})
                MERGE (:EventBus {name: 'Message Queue', app: $app})
                """,
                app=app,
            )

            # 2. Nodi Service
            for svc in data.get("services", []):
                session.run(
                    "MERGE (:Service {name: $name, app: $app})",
                    name=svc,
                    app=app,
                )

            # 3. Nodi Client (ruoli + Web/Mobile Application)
            for role in data.get("roles", []):
                session.run(
                    "MERGE (:Client {name: $name, app: $app})",
                    name=role,
                    app=app,
                )
            for client_app in ["Web Application", "Mobile Application"]:
                session.run(
                    "MERGE (:Client {name: $name, app: $app})",
                    name=client_app,
                    app=app,
                )

            # 4. Aggrega permessi per (role -> Gateway) e (Gateway -> Service)
            role_methods = {}
            svc_meta = {}
            for perm in data.get("permissions", []):
                role = perm.get("role", "")
                svc = perm.get("service", "")
                method = perm.get("method", "GET")
                path = perm.get("path", "/")

                if role:
                    role_methods.setdefault(role, set()).add(method)
                if svc:
                    svc_meta.setdefault(
                        svc, {"methods": set(), "paths": set(), "roles": set()}
                    )
                    svc_meta[svc]["methods"].add(method)
                    svc_meta[svc]["paths"].add(path)
                    if role:
                        svc_meta[svc]["roles"].add(role)

            for role, methods in role_methods.items():
                session.run(
                    """
                    MATCH (c:Client {name: $role, app: $app})
                    MATCH (g:Gateway {name: 'API Gateway', app: $app})
                    MERGE (c)-[r:CALLS]->(g)
                    SET r.protocol = 'HTTP', r.methods = $methods
                    """,
                    role=role,
                    app=app,
                    methods=sorted(methods),
                )

            for svc, meta in svc_meta.items():
                session.run(
                    """
                    MATCH (g:Gateway {name: 'API Gateway', app: $app})
                    MATCH (s:Service {name: $svc, app: $app})
                    MERGE (g)-[r:FORWARDS_TO]->(s)
                    SET r.protocol = 'HTTP',
                        r.methods = $methods,
                        r.paths = $paths,
                        r.auth = 'JWT',
                        r.allowed_roles = $roles
                    """,
                    svc=svc,
                    app=app,
                    methods=sorted(meta["methods"]),
                    paths=sorted(meta["paths"]),
                    roles=sorted(meta["roles"]),
                )

            # 5. Archi inter-servizio noti dal paper
            for src, dst, rel_type, props in EXTRA_EDGES.get(app, []):
                session.run(
                    f"""
                    MATCH (a:Service {{name: $src, app: $app}})
                    MATCH (b:Service {{name: $dst, app: $app}})
                    MERGE (a)-[r:{rel_type}]->(b)
                    SET r.protocol = $protocol, r.methods = $methods, r.paths = $paths
                    """,
                    src=src,
                    dst=dst,
                    app=app,
                    protocol=props["protocol"],
                    methods=props["methods"],
                    paths=props["paths"],
                )

        counts = session.run(
            "MATCH (n) RETURN n.app AS app, count(n) AS nodes ORDER BY app"
        )
        return [(r["app"], r["nodes"]) for r in counts]


def _resolve_names(
    raw_names: list[str], candidates: list[str], cutoff: float = 0.5
) -> list[str]:
    """Fuzzy matching case-insensitive rispetto ai nomi canonici nel grafo."""
    lower_map = {c.lower(): c for c in candidates}
    lower_keys = list(lower_map.keys())
    resolved = []
    for item in raw_names:
        if not item:
            continue
        match = get_close_matches(item.lower().strip(), lower_keys, n=1, cutoff=cutoff)
        if match:
            canonical = lower_map[match[0]]
            if canonical not in resolved:
                resolved.append(canonical)
    return resolved


def get_enriched_graph_context(
    actors: list[str], targets: list[str], driver, app: str
) -> list[tuple[str, str, str]]:
    """Replica fedele di get_enriched_graph_context adattata a Neo4j Community (filtro `app`)."""
    with driver.session() as session:
        all_names = [
            r["name"]
            for r in session.run(
                "MATCH (n {app: $app}) WHERE n.name IS NOT NULL RETURN DISTINCT n.name AS name",
                app=app,
            )
        ]
        service_names = [
            r["name"]
            for r in session.run(
                "MATCH (n:Service {app: $app}) RETURN DISTINCT n.name AS name",
                app=app,
            )
        ]

        if any(t.upper() in ("ALL_SERVICES", "ALL", "*") for t in targets) or not targets:
            resolved_targets = service_names
        else:
            resolved_targets = _resolve_names(targets, service_names) or _resolve_names(
                targets, all_names
            )

        resolved_actors = _resolve_names(actors, all_names)

        if not resolved_targets:
            return []

        enriched_contexts = []
        for target in resolved_targets:
            current_actors = resolved_actors if resolved_actors else [""]
            for actor in current_actors:
                path_lines = [f"Context for actor '{actor}' and target '{target}':"]
                any_path = False

                if actor:
                    query = """
                    MATCH (actor {name: $actor, app: $app})-[r1]->(gateway {app: $app})-[r2]->(target {name: $target, app: $app})
                    RETURN actor.name AS actor, gateway.name AS gateway, target.name AS target,
                           r1.protocol AS proto1, r1.methods AS methods1,
                           r2.protocol AS proto2, r2.methods AS methods2, r2.paths AS paths2, r2.auth AS auth2
                    """
                    result = session.run(query, actor=actor, target=target, app=app)
                    for rec in result:
                        m1 = ", ".join(rec["methods1"] or [])
                        m2 = ", ".join(rec["methods2"] or [])
                        p2 = ", ".join(rec["paths2"] or [])
                        line = (
                            f"{rec['actor']} calls {rec['gateway']} via {rec['proto1']}({m1})"
                            f" -> forwards to {rec['target']} via {rec['proto2']}({m2}) on {p2}"
                        )
                        if rec["auth2"]:
                            line += f" with auth: {rec['auth2']}"
                        path_lines.append(line)
                        any_path = True

                    if not any_path:
                        path_lines.append(
                            f"No direct connection found between '{actor}' and '{target}'"
                        )
                else:
                    query = """
                    MATCH (caller {app: $app})-[r1:CALLS|FORWARDS_TO]->(target {name: $target, app: $app})
                    RETURN caller.name AS caller, r1.protocol AS proto, r1.methods AS methods, r1.paths AS paths, r1.auth AS auth
                    """
                    result = session.run(query, target=target, app=app)
                    found = False
                    for rec in result:
                        methods = ", ".join(rec["methods"] or [])
                        paths = ", ".join(rec["paths"] or [])
                        line = (
                            f"{rec['caller']} calls {target} via "
                            f"{rec['proto']}({methods}) on {paths}"
                        )
                        if rec["auth"]:
                            line += f" with auth: {rec['auth']}"
                        path_lines.append(line)
                        found = True
                    if not found:
                        path_lines.append(
                            f"No direct inbound service call metadata found for target '{target}'"
                        )

                enrich_query = """
                MATCH (target {name: $target, app: $app})
                OPTIONAL MATCH (caller {app: $app})-[:CALLS|FORWARDS_TO]->(target)
                OPTIONAL MATCH (target)-[:FORWARDS_TO|CALLS]->(callee {app: $app})
                OPTIONAL MATCH (target)-[:PUBLISHES_TO|CONSUMES_FROM]->(bus {app: $app})
                RETURN collect(DISTINCT caller.name) AS callers,
                       collect(DISTINCT callee.name) AS callees,
                       collect(DISTINCT bus.name) AS buses
                """
                enrich = session.run(enrich_query, target=target, app=app).single()
                path_lines.append(f"\nAdditional context for '{target}':")
                if enrich["callers"]:
                    path_lines.append(f"Called by: {', '.join(enrich['callers'])}")
                if enrich["callees"]:
                    path_lines.append(f"Calls: {', '.join(enrich['callees'])}")
                if enrich["buses"]:
                    path_lines.append(
                        f"Event bus interactions: {', '.join(enrich['buses'])}"
                    )

                enriched_contexts.append((actor, target, "\n".join(path_lines)))

        return enriched_contexts


if __name__ == "__main__":
    drv = get_driver()
    summary = populate_all_apps(drv)
    print("Neo4j popolato:", summary)
    ctx = get_enriched_graph_context(["customer"], ["order service"], drv, app="ecommerce")
    print("\nEsempio Graph Context:\n", ctx[0][2] if ctx else "VUOTO")
    drv.close()
