"""Halaman eksplorasi basis pengetahuan Wikiz, graf relasi OKF, dan audit lint."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sim_utils import load_knowledge_snapshot, run_hybrid_search

st.caption(
    "Jelajahi halaman wiki terkompilasi dalam Bahasa Indonesia, graf entitas Open Knowledge Format (OKF), "
    "dan hasil audit kesehatan basis pengetahuan."
)


@st.cache_data(ttl=30)
def get_cached_snapshot() -> dict:
    pages, graph_data, report, log_text = load_knowledge_snapshot()
    return {
        "pages": pages,
        "graph_data": graph_data,
        "report": report,
        "log_text": log_text,
    }


snapshot = get_cached_snapshot()
pages = snapshot["pages"]
graph_data = snapshot["graph_data"]
report = snapshot["report"]
log_text = snapshot["log_text"]
edges = graph_data.get("edges", [])

with st.grid(4):
    st.metric("Halaman wiki", str(len(pages)), border=True)
    st.metric("Entitas OKF", str(report.total_entities), border=True)
    st.metric("Sisi relasi graf", str(len(edges)), border=True)
    st.metric(
        "Galat skema / tautan",
        str(sum(1 for issue in report.issues if issue.severity == "error")),
        border=True,
    )

view_mode = st.segmented_control(
    "Pilih mode tampilan",
    ["Pencarian hibrida & graf", "Pembaca halaman wiki", "Audit lint & log"],
    default="Pencarian hibrida & graf",
    key="wiki_explorer_mode",
)

if view_mode == "Pencarian hibrida & graf":
    with st.container(border=True):
        query_col, topk_col = st.columns([4, 1], vertical_alignment="bottom")
        with query_col:
            query_text = st.text_input(
                "Kueri pencarian hibrida (leksikal + ekspansi graf OKF 1-hop)",
                value=st.session_state.get("last_query", ""),
                placeholder="Mis. Bagaimana Joint-ITQ memperbaiki LittleBit?",
                key="wiki_search_input",
            )
        with topk_col:
            top_k = st.number_input(
                "Maks. hasil",
                min_value=1,
                max_value=max(len(pages), 1),
                value=min(5, max(len(pages), 1)),
                key="wiki_search_topk",
            )

        if query_text.strip():
            st.session_state.last_query = query_text
            hits = run_hybrid_search(query_text, top_k=int(top_k))
            if hits:
                hit_rows = [
                    {
                        "Judul": hit.page.frontmatter.title,
                        "Kategori": hit.page.category,
                        "Status": hit.page.frontmatter.status,
                        "Skor total": hit.score,
                        "Skor leksikal": hit.lexical_score,
                        "Skor graf OKF": hit.graph_score,
                        "Istilah cocok": ", ".join(hit.matched_terms) or "-",
                    }
                    for hit in hits
                ]
                st.dataframe(
                    pd.DataFrame(hit_rows),
                    hide_index=True,
                    alt="Peringkat hasil pencarian hibrida Wikiz",
                )
            else:
                st.info("Tidak ada halaman wiki yang cocok dengan kata kunci tersebut.", title="Hasil kosong")

    st.subheader("Graf relasi entitas OKF")
    if pages:
        categories = sorted({p.category for p in pages})
        cat_index = {cat: idx for idx, cat in enumerate(categories)}
        nodes = [
            {
                "id": p.frontmatter.id,
                "name": p.frontmatter.title,
                "symbolSize": 22 + int(p.frontmatter.confidence * 14),
                "category": cat_index[p.category],
                "value": p.frontmatter.id,
            }
            for p in pages
        ]
        node_ids = {p.frontmatter.id for p in pages}
        graph_links = [
            {
                "source": edge["source"],
                "target": edge["target"],
                "name": edge.get("type", "relates_to"),
            }
            for edge in edges
            if edge.get("source") in node_ids and edge.get("target") in node_ids
        ]
        echarts_option = {
            "tooltip": {"trigger": "item"},
            "legend": [{"data": categories}],
            "series": [
                {
                    "type": "graph",
                    "layout": "force",
                    "roam": True,
                    "draggable": True,
                    "label": {"show": True, "position": "right", "fontSize": 11},
                    "edgeSymbol": ["none", "arrow"],
                    "edgeSymbolSize": [4, 8],
                    "force": {"repulsion": 280, "edgeLength": 110},
                    "categories": [{"name": cat} for cat in categories],
                    "data": nodes,
                    "links": graph_links,
                    "lineStyle": {"opacity": 0.75, "curveness": 0.12},
                }
            ],
        }
        st.echarts_chart(
            echarts_option,
            height=460,
            key="okf_knowledge_graph",
            alt="Graf relasi antar-entitas OKF pada basis pengetahuan Wikiz",
        )
    else:
        st.info("Belum ada halaman wiki di knowledge/wiki/.", title="Graf kosong")

elif view_mode == "Pembaca halaman wiki":
    if not pages:
        st.info("Belum ada halaman wiki untuk ditampilkan.", title="Wiki kosong")
    else:
        page_by_label = {f"{p.frontmatter.title} ({p.relative_path})": p for p in pages}
        selected_label = st.selectbox(
            "Pilih halaman wiki",
            list(page_by_label.keys()),
            key="wiki_reader_select",
        )
        selected_page = page_by_label[selected_label]
        fm = selected_page.frontmatter

        with st.grid(4):
            st.metric("ID OKF", fm.id, border=True)
            st.metric("Tipe", fm.type, border=True)
            st.metric("Status", fm.status, border=True)
            st.metric("Confidence", f"{fm.confidence:.2f}", border=True)

        meta_col, body_col = st.columns([1, 2])
        with meta_col:
            with st.container(border=True):
                st.markdown("**Tag & Provenance**")
                if fm.tags:
                    with st.container(horizontal=True):
                        for tag in fm.tags:
                            st.badge(tag, color="blue")
                st.markdown("**Sumber mentah (`sources`)**")
                for src in fm.sources:
                    st.markdown(f"- `{src.path}` (*{src.credibility}*)")
                st.markdown("**Tautan `[[wikilinks]]`**")
                if selected_page.wikilinks:
                    st.markdown(", ".join(f"`[[{w}]]`" for w in selected_page.wikilinks))
                else:
                    st.caption("Tidak ada tautan keluar.")
        with body_col:
            with st.container(border=True):
                st.markdown(selected_page.body)

else:
    st.subheader("Laporan audit kesehatan (`wikiz lint`)")
    if not report.issues:
        st.success("Seluruh pemeriksaan skema OKF, tautan, dan integritas wiki lolos tanpa temuan.", title="Wiki sehat")
    else:
        for issue in report.issues:
            msg = f"**{issue.code}** (`{issue.path}`): {issue.message}"
            if issue.suggestion:
                msg += f"\n\nSaran: {issue.suggestion}"
            if issue.severity == "error":
                st.error(msg, title="Galat")
            elif issue.severity == "warning":
                st.warning(msg, title="Peringatan")
            else:
                st.info(msg, title="Informasi")

    st.subheader("Catatan kronologis (`knowledge/wiki/log.md`)")
    with st.container(border=True):
        st.markdown(log_text or "_Log kronologis masih kosong._")
