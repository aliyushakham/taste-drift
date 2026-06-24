import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Taste Drift",
    page_icon="🎬",
    layout="wide"
)

BASE = Path(__file__).parent.parent / 'data' / 'processed'

@st.cache_data
def load_data():
    df_coords    = pd.read_parquet(BASE / 'umap_coords.parquet')
    drift_scores = pd.read_parquet(BASE / 'drift_scores.parquet')['drift_score']
    ratings      = pd.read_parquet(BASE / 'ratings_filtered.parquet')
    movies       = pd.read_parquet(BASE / 'movies.parquet')

    with open(BASE / 'common_users.pkl', 'rb') as f:
        common_users = pickle.load(f)

    ratings = ratings.merge(movies[['movie_id', 'genres']], on='movie_id')
    ratings['timestamp_rank'] = ratings.groupby('user_id')['timestamp'].rank(pct=True)
    ratings['window'] = pd.cut(
        ratings['timestamp_rank'], bins=4, labels=[0, 1, 2, 3]
    ).astype(int)
    ratings = ratings[ratings['user_id'].isin(common_users)]

    return df_coords, drift_scores, ratings, movies

df_coords, drift_scores, ratings, movies = load_data()

COLORS  = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA']
PERIODS = ['Period 1 (Early)', 'Period 2', 'Period 3', 'Period 4 (Late)']

def get_genre_profile(user_id, window_id, min_rating=4.0):
    udf = ratings[
        (ratings['user_id'] == user_id) &
        (ratings['window']  == window_id) &
        (ratings['rating']  >= min_rating)
    ]
    if len(udf) == 0:
        return {}
    gc = {}
    for gs in udf['genres']:
        for g in gs.split('|'):
            gc[g] = gc.get(g, 0) + 1
    total = sum(gc.values())
    return {g: c / total for g, c in gc.items()}

def build_background(window_id=0):
    bg = df_coords[df_coords['window'] == window_id]
    return go.Scatter(
        x=bg['x'], y=bg['y'],
        mode='markers',
        marker=dict(size=2, color='lightgray', opacity=0.3),
        name='All users',
        hoverinfo='skip'
    )

st.sidebar.title("🎬 Taste Drift")
st.sidebar.markdown("*How movie preferences evolve over time*")
st.sidebar.divider()

mode = st.sidebar.radio("Mode", ["🗺️ Global Map", "👤 User Explorer"])

if mode == "🗺️ Global Map":
    st.title("Taste Drift — Global View")
    st.markdown(
        "Each **line** shows how a user's taste moved through preference space "
        "across 4 time periods. **Larger dots = later period.**"
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        n_users_show = st.slider("Show top N drifters", 5, 50, 20)
    with col_b:
        show_stable = st.checkbox("Also show stable users", value=True)

    top_drifters = drift_scores.nlargest(n_users_show).index.tolist()
    stable_users = drift_scores.nsmallest(10).index.tolist() if show_stable else []

    fig = go.Figure()
    fig.add_trace(build_background())

    for u in stable_users:
        udf = df_coords[df_coords['user_id'] == u].sort_values('window')
        fig.add_trace(go.Scatter(
            x=udf['x'], y=udf['y'],
            mode='lines',
            line=dict(color='rgba(100,100,255,0.25)', width=1),
            showlegend=False, hoverinfo='skip'
        ))

    for u in top_drifters:
        udf = df_coords[df_coords['user_id'] == u].sort_values('window')

        fig.add_trace(go.Scatter(
            x=udf['x'], y=udf['y'],
            mode='lines',
            line=dict(color='rgba(255,80,80,0.35)', width=2),
            showlegend=False, hoverinfo='skip'
        ))

        for _, row in udf.iterrows():
            w = int(row['window'])
            fig.add_trace(go.Scatter(
                x=[row['x']], y=[row['y']],
                mode='markers',
                marker=dict(
                    size=5 + w * 2,
                    color=COLORS[w],
                    line=dict(width=1, color='white')
                ),
                showlegend=False,
                hovertemplate=f"User {u} · {PERIODS[w]}<extra></extra>"
            ))

    for w in range(4):
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode='markers',
            marker=dict(size=10, color=COLORS[w]),
            name=PERIODS[w]
        ))

    fig.update_layout(
        height=580,
        template='plotly_white',
        xaxis_title='UMAP-1',
        yaxis_title='UMAP-2',
        title=f'Taste Trajectories: top {n_users_show} drifters (red) · stable users (blue)',
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Users analyzed",  f"{len(drift_scores):,}")
    col2.metric("Median drift",    f"{drift_scores.median():.2f}")
    col3.metric("Max drift",       f"{drift_scores.max():.2f}")
    col4.metric("High drifters",
                f"{(drift_scores > drift_scores.quantile(0.75)).sum():,}",
                help="Users in top 25% drift")

    fig2 = go.Figure(go.Histogram(
        x=drift_scores.values,
        nbinsx=40,
        marker_color='steelblue',
        opacity=0.8
    ))
    fig2.update_layout(
        title='Distribution of Taste Drift Scores',
        xaxis_title='Drift Score (total path length on UMAP)',
        yaxis_title='Number of users',
        height=300,
        template='plotly_white'
    )
    st.plotly_chart(fig2, use_container_width=True)

else:
    st.title("User Explorer")

    sort_by = st.sidebar.selectbox(
        "Sort users by",
        ["Highest drift", "Lowest drift", "User ID"]
    )

    if sort_by == "Highest drift":
        sorted_users = drift_scores.nlargest(len(drift_scores)).index.tolist()
    elif sort_by == "Lowest drift":
        sorted_users = drift_scores.nsmallest(len(drift_scores)).index.tolist()
    else:
        sorted_users = sorted(drift_scores.index.tolist())

    selected_user = st.sidebar.selectbox(
        "Select User",
        sorted_users,
        format_func=lambda u: f"User {u}  (drift: {drift_scores[u]:.2f})"
    )

    drift_val  = drift_scores[selected_user]
    drift_pctl = (drift_scores < drift_val).mean() * 100
    n_ratings  = len(ratings[ratings['user_id'] == selected_user])

    col1, col2, col3 = st.columns(3)
    col1.metric("Drift Score",  f"{drift_val:.3f}")
    col2.metric("Percentile",   f"{drift_pctl:.0f}th")
    col3.metric("Total ratings", f"{n_ratings:,}")

    st.divider()

    st.subheader("📍 Trajectory on the Taste Map")

    udf = df_coords[df_coords['user_id'] == selected_user].sort_values('window')

    fig3 = go.Figure()
    fig3.add_trace(build_background())

    fig3.add_trace(go.Scatter(
        x=udf['x'], y=udf['y'],
        mode='lines',
        line=dict(color='rgba(220,50,50,0.6)', width=3),
        showlegend=False, hoverinfo='skip'
    ))

    for _, row in udf.iterrows():
        w = int(row['window'])
        fig3.add_trace(go.Scatter(
            x=[row['x']], y=[row['y']],
            mode='markers',
            marker=dict(
                size=10 + w * 3,
                color=COLORS[w],
                line=dict(width=2, color='white')
            ),
            name=PERIODS[w],
            hovertemplate=f"{PERIODS[w]}<extra></extra>"
        ))

    fig3.update_layout(
        height=430,
        template='plotly_white',
        xaxis_title='UMAP-1',
        yaxis_title='UMAP-2',
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    st.subheader("🎭 Genre Profile by Period")

    cols = st.columns(4)
    for w in range(4):
        with cols[w]:
            st.markdown(f"**{PERIODS[w]}**")
            profile = get_genre_profile(selected_user, w)
            if profile:
                top5 = sorted(profile.items(), key=lambda x: -x[1])[:5]
                for genre, share in top5:
                    st.progress(float(share), text=f"{genre} {share:.0%}")
            else:
                st.caption("No highly rated films")

    st.divider()

    st.subheader("🎬 Favorite Movies by Period")

    cols2 = st.columns(4)
    for w in range(4):
        with cols2[w]:
            st.markdown(f"**{PERIODS[w]}**")
            top_movies = (
                ratings[
                    (ratings['user_id'] == selected_user) &
                    (ratings['window']  == w) &
                    (ratings['rating']  >= 4)
                ]
                .merge(movies[['movie_id', 'title']], on='movie_id')
                .nlargest(5, 'rating')[['title', 'rating']]
            )
            if len(top_movies):
                for _, row in top_movies.iterrows():
                    stars = '⭐' * int(row['rating'])
                    title = row['title'][:28] + '…' if len(row['title']) > 28 else row['title']
                    st.markdown(f"{stars}  \n{title}")
            else:
                st.caption("No highly rated films")