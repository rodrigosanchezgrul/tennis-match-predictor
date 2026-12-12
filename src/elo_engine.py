import os
from collections import defaultdict
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client
from src.espn_fetcher import fetch_espn_matches, _norm_name

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

ARCHIVE_BASE = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main"
YEARS = range(2015, 2027)


def load_historical_matches() -> pd.DataFrame:
    frames = []
    for tour in ["atp", "wta"]:
        for year in YEARS:
            url = f"{ARCHIVE_BASE}/{tour}/{tour}_matches_{year}.csv"
            try:
                df = pd.read_csv(url, low_memory=False)
                df["tour"] = tour.upper()
                frames.append(df)
                print(f"Loaded {tour.upper()} {year}: {len(df)} matches")
            except Exception as exc:
                print(f"Skipping {tour.upper()} {year} ({exc})")

    matches = pd.concat(frames, ignore_index=True)

    name_to_id = {}
    for row in matches[["tour", "winner_name", "winner_id", "loser_name", "loser_id"]].dropna().itertuples(index=False):
        name_to_id[(row.tour, _norm_name(str(row.winner_name)))] = int(float(row.winner_id))
        name_to_id[(row.tour, _norm_name(str(row.loser_name)))] = int(float(row.loser_id))

    archive_dates = pd.to_numeric(matches["tourney_date"], errors="coerce").dropna()
    if not archive_dates.empty:
        max_archive_date = int(archive_dates.max())
        espn_df = fetch_espn_matches(min_date_int=max_archive_date, name_to_id=name_to_id)
        if not espn_df.empty:
            matches = pd.concat([matches, espn_df], ignore_index=True)

    matches["tourney_date"] = pd.to_datetime(
        matches["tourney_date"].astype(str).str.split(".").str[0], format="%Y%m%d", errors="coerce"
    )
    matches["winner_id"] = pd.to_numeric(matches["winner_id"], errors="coerce")
    matches["loser_id"] = pd.to_numeric(matches["loser_id"], errors="coerce")
    matches = matches.dropna(subset=["tourney_date", "winner_id", "loser_id"])

    matches["winner_uid"] = matches["tour"].str.lower() + "_" + matches["winner_id"].astype(int).astype(str)
    matches["loser_uid"] = matches["tour"].str.lower() + "_" + matches["loser_id"].astype(int).astype(str)

    matches = matches.sort_values(["tourney_date", "tourney_id", "match_num"]).reset_index(drop=True)
    return matches


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def k_factor(matches_played: int, tourney_level: str) -> float:
    base_k = 32.0 if matches_played < 30 else 24.0
    if tourney_level == "G":
        return base_k * 1.15
    return base_k


def compute_elo_ratings(matches: pd.DataFrame):
    overall_elo = defaultdict(lambda: 1500.0)
    surface_elo = {
        "Hard": defaultdict(lambda: 1500.0),
        "Clay": defaultdict(lambda: 1500.0),
        "Grass": defaultdict(lambda: 1500.0),
    }
    match_counts = defaultdict(int)
    player_meta = {}

    pre_w_elo, pre_l_elo = [], []
    pre_w_surf, pre_l_surf = [], []

    for row in matches.itertuples(index=False):
        w_id, l_id = row.winner_uid, row.loser_uid
        surf = row.surface if row.surface in surface_elo else None
        level = getattr(row, "tourney_level", "")

        w_ov = overall_elo[w_id]
        l_ov = overall_elo[l_id]
        pre_w_elo.append(w_ov)
        pre_l_elo.append(l_ov)

        if surf:
            w_sf = surface_elo[surf][w_id]
            l_sf = surface_elo[surf][l_id]
        else:
            w_sf, l_sf = w_ov, l_ov
        pre_w_surf.append(w_sf)
        pre_l_surf.append(l_sf)

        exp_w = expected_score(w_ov, l_ov)
        k_w = k_factor(match_counts[w_id], level)
        k_l = k_factor(match_counts[l_id], level)
        overall_elo[w_id] = w_ov + k_w * (1.0 - exp_w)
        overall_elo[l_id] = l_ov + k_l * (0.0 - (1.0 - exp_w))

        if surf:
            exp_w_sf = expected_score(w_sf, l_sf)
            surface_elo[surf][w_id] = w_sf + k_w * (1.0 - exp_w_sf)
            surface_elo[surf][l_id] = l_sf + k_l * (0.0 - (1.0 - exp_w_sf))

        match_counts[w_id] += 1
        match_counts[l_id] += 1

        prev_w_hand = player_meta.get(w_id, (None, None, None))[2]
        prev_l_hand = player_meta.get(l_id, (None, None, None))[2]
        w_hand = getattr(row, "winner_hand", None)
        l_hand = getattr(row, "loser_hand", None)
        player_meta[w_id] = (row.tour, row.winner_name, w_hand if pd.notna(w_hand) else prev_w_hand)
        player_meta[l_id] = (row.tour, row.loser_name, l_hand if pd.notna(l_hand) else prev_l_hand)

    matches["w_pre_elo"] = [round(x, 1) for x in pre_w_elo]
    matches["l_pre_elo"] = [round(x, 1) for x in pre_l_elo]
    matches["w_pre_surf_elo"] = [round(x, 1) for x in pre_w_surf]
    matches["l_pre_surf_elo"] = [round(x, 1) for x in pre_l_surf]

    players_rows = []
    for pid, (tour, name, hand) in player_meta.items():
        players_rows.append({
            "player_id": pid,
            "tour": tour,
            "player_name": str(name),
            "hand": str(hand) if pd.notna(hand) else None,
            "matches_played": match_counts[pid],
            "elo_overall": round(overall_elo[pid], 2),
            "elo_hard": round(surface_elo["Hard"][pid], 2),
            "elo_clay": round(surface_elo["Clay"][pid], 2),
            "elo_grass": round(surface_elo["Grass"][pid], 2),
        })

    return matches, pd.DataFrame(players_rows)


def upload_players_to_supabase(players_df: pd.DataFrame, batch_size: int = 500):
    raw_records = players_df.to_dict(orient="records")
    records = [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in raw_records
    ]
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        supabase.table("players").upsert(batch).execute()
    print(f"Successfully upserted {len(records)} players to Supabase.")


def upload_matches_to_supabase(matches_df: pd.DataFrame, batch_size: int = 1000):
    df = matches_df.copy()
    df["tourney_date"] = df["tourney_date"].astype(str).str[:10]
    t_id = df["tourney_id"].fillna("UNK").astype(str).str.strip()
    m_num = pd.to_numeric(df.get("match_num", 0), errors="coerce").fillna(0).astype(int).astype(str)
    df["match_id"] = (
        df["tour"].astype(str) + "_"
        + df["tourney_date"] + "_"
        + t_id + "_"
        + m_num + "_"
        + df["winner_uid"].astype(str) + "_"
        + df["loser_uid"].astype(str)
    )
    df = df.drop_duplicates(subset=["match_id"], keep="last")

    keep_cols = [
        "match_id", "tourney_date", "tour", "tourney_name", "surface", "round",
        "winner_uid", "winner_name", "loser_uid", "loser_name",
        "score", "w_pre_elo", "l_pre_elo",
    ]
    for col in keep_cols:
        if col not in df.columns:
            df[col] = None

    raw_records = df[keep_cols].to_dict(orient="records")
    records = [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in raw_records
    ]
    total_batches = (len(records) + batch_size - 1) // batch_size
    for idx, i in enumerate(range(0, len(records), batch_size), start=1):
        batch = records[i : i + batch_size]
        supabase.table("matches").upsert(batch).execute()
        if idx % 15 == 0 or idx == total_batches:
            print(f"Uploaded matches batch {idx}/{total_batches}...")
    print(f"Successfully upserted {len(records)} matches to Supabase.")


if __name__ == "__main__":
    matches_df = load_historical_matches()
    enriched_matches, players_df = compute_elo_ratings(matches_df)
    upload_players_to_supabase(players_df)
    upload_matches_to_supabase(enriched_matches)

from datetime import datetime, timezone

def build_pair_key(tour: str, tourney_date: str, uid_a: str, uid_b: str) -> str:
    date_clean = str(tourney_date)[:10]
    a, b = sorted([str(uid_a).strip(), str(uid_b).strip()])
    return f"{str(tour).strip()}_{date_clean}_{a}_{b}"

def log_match_prediction(
    match_key: str,
    tour: str,
    tourney_date: str,
    player1: str,
    player2: str,
    player1_uid: str,
    player2_uid: str,
    predicted_winner: str,
    predicted_winner_uid: str,
    win_prob: float,
) -> None:
    pair_key = build_pair_key(tour, tourney_date, player1_uid, player2_uid)
    payload = {
        "match_key": match_key,
        "pair_key": pair_key,
        "tour": tour,
        "tourney_date": str(tourney_date)[:10],
        "player1": player1,
        "player2": player2,
        "player1_uid": str(player1_uid),
        "player2_uid": str(player2_uid),
        "predicted_winner": predicted_winner,
        "predicted_winner_uid": str(predicted_winner_uid),
        "win_prob": float(win_prob),
        "status": "pending",
    }
    supabase.table("match_predictions").upsert(payload, on_conflict="match_key").execute()

def grade_pending_predictions(enriched_matches: pd.DataFrame) -> None:
    if enriched_matches is None or enriched_matches.empty:
        return

    resp = (
        supabase.table("match_predictions")
        .select("*")
        .eq("status", "pending")
        .execute()
    )
    pending_rows = resp.data or []
    if not pending_rows:
        print("No pending match predictions to grade.")
        return

    df = enriched_matches.copy()
    df["tourney_date"] = df["tourney_date"].astype(str).str[:10]
    df["_pair_key"] = [
        build_pair_key(t, d, w, l)
        for t, d, w, l in zip(
            df["tour"], df["tourney_date"], df["winner_uid"], df["loser_uid"]
        )
    ]

    lookup = {}
    for _, row in df.iterrows():
        lookup[row["_pair_key"]] = row

    graded_count = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for pred in pending_rows:
        pkey = pred.get("pair_key") or build_pair_key(
            pred.get("tour", ""),
            pred.get("tourney_date", ""),
            pred.get("player1_uid", ""),
            pred.get("player2_uid", ""),
        )
        match_row = lookup.get(pkey)
        if match_row is None:
            continue

        actual_winner_uid = str(match_row["winner_uid"]).strip()
        actual_winner_name = (
            pred["player1"]
            if actual_winner_uid == str(pred.get("player1_uid", "")).strip()
            else pred["player2"]
            if actual_winner_uid == str(pred.get("player2_uid", "")).strip()
            else actual_winner_uid
        )
        pred_winner_uid = str(pred.get("predicted_winner_uid", "")).strip()
        is_correct = bool(pred_winner_uid and pred_winner_uid == actual_winner_uid)

        supabase.table("match_predictions").update(
            {
                "actual_winner": actual_winner_name,
                "actual_winner_uid": actual_winner_uid,
                "is_correct": is_correct,
                "status": "graded",
                "graded_at": now_iso,
            }
        ).eq("id", pred["id"]).execute()
        graded_count += 1

    print(f"Graded {graded_count} pending match prediction(s).")
