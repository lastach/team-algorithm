
import io
import itertools
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------
# UI CONFIG
# -----------------------------
st.set_page_config(page_title="Team Builder", page_icon="🧩", layout="wide")
st.title("🧩 Evidence‑Informed Team Builder")

st.markdown("""
Upload a roster CSV and tune the project requirements and weights to generate ranked team suggestions.
**Required columns** (case-sensitive):  
`EmpID, Name, Role, Skill_Eng, Skill_Design, Skill_Product, Skill_Data, Skill_Marketing, Skill_Sales, Skill_Ops, Skill_QA, Extraversion, Agreeableness, Conscientiousness, Openness, Neuroticism, Voice_Comfort, Listening_Preference, Cross_Functional_Experience, Reflection_Habit, Facilitation_Tendency, Past_Partners`
""")

# -----------------------------
# SAMPLE DATA (optional)
# -----------------------------
SAMPLE_PATH = "/mnt/data/team_sample.csv"

@st.cache_data
def load_sample():
    try:
        return pd.read_csv(SAMPLE_PATH)
    except Exception:
        return None

uploaded = st.file_uploader("Upload roster CSV", type=["csv"])
use_sample = st.checkbox("Use sample dataset (if no upload)", value=True)

if uploaded:
    df = pd.read_csv(uploaded)
elif use_sample:
    df = load_sample()
else:
    df = None

if df is not None:
    st.success(f"Loaded {len(df)} people.")
    st.dataframe(df.head(10), use_container_width=True)
else:
    st.info("Please upload a CSV or enable the sample dataset to proceed.")
    st.stop()

# -----------------------------
# PARAMS SIDE BAR
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    team_size = st.number_input("Team size", min_value=2, max_value=8, value=4, step=1)

    st.subheader("Project Requirements (sum across team)")
    req_cols = ["Skill_Eng","Skill_Design","Skill_Product","Skill_Data","Skill_Marketing","Skill_Sales","Skill_Ops","Skill_QA"]
    default_reqs = dict(zip(req_cols, [12,6,8,6,6,6,8,6]))
    requirements = {}
    for c in req_cols:
        requirements[c] = st.number_input(c, min_value=0, max_value=40, value=default_reqs.get(c, 0), step=1)

    st.subheader("Project Context")
    structure = st.slider("Project structure level", 1.0, 5.0, 3.5, 0.1)
    complexity = st.selectbox("Complexity", ["routine","moderate","complex"], index=2)

    st.subheader("Weighting")
    w_skill = st.slider("Skill Complementarity", 0.0, 1.0, 0.30, 0.01)
    w_comm  = st.slider("Communication Balance", 0.0, 1.0, 0.20, 0.01)
    w_ps    = st.slider("Psych Safety Potential", 0.0, 1.0, 0.20, 0.01)
    w_smr   = st.slider("Shared Model Readiness", 0.0, 1.0, 0.15, 0.01)
    w_div   = st.slider("Contextual Diversity", 0.0, 1.0, 0.10, 0.01)
    w_ref   = st.slider("Reflexivity Capacity", 0.0, 1.0, 0.05, 0.01)

    # normalize weights to sum 1
    total_w = w_skill + w_comm + w_ps + w_smr + w_div + w_ref
    weights = {
        "SkillComplementarity": w_skill/total_w if total_w else 0,
        "CommBalancePotential": w_comm/total_w if total_w else 0,
        "PsychSafetyPotential": w_ps/total_w if total_w else 0,
        "SharedModelReadiness": w_smr/total_w if total_w else 0,
        "ContextualDiversityBonus": w_div/total_w if total_w else 0,
        "ReflexivityCapacity": w_ref/total_w if total_w else 0
    }

    st.caption("Weights normalized to sum to 1.")

    st.subheader("Search Settings")
    max_candidates = st.number_input("Max candidate teams to evaluate", 1000, 50000, 12000, 1000)

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
def parse_partners(s):
    if isinstance(s, float) and np.isnan(s):
        return set()
    return set([x for x in str(s).split(",") if x])

def team_feature_scores(team_df, project, team_size):
    # Skills coverage vs requirements
    req = project["requirements"]
    totals = team_df[list(req.keys())].sum().to_dict()
    coverage = np.mean([min(1.0, totals[k] / req[k]) if req[k] > 0 else 1.0 for k in req.keys()])
    role_skill_std = team_df[list(req.keys())].std().mean() if len(team_df)>1 else 0.0
    skill_score = max(0.0, min(1.0, coverage - 0.05*role_skill_std))

    # Communication balance (Extraversion + Listening) + facilitation bonus
    talk = team_df["Extraversion"].values
    listen = team_df["Listening_Preference"].values
    variance = np.var((talk + listen)/2.0)
    comm_balance = max(0.0, 1.0 - (variance/4.0))
    facil_bonus = 0.03 if (team_df["Facilitation_Tendency"]>=4.0).any() else 0.0
    comm_score = min(1.0, comm_balance + facil_bonus)

    # Psychological Safety potential
    ps_mean = ((team_df["Agreeableness"] + team_df["Voice_Comfort"]) / 2.0).mean()/5.0
    neuro_pen = team_df["Neuroticism"].max()/5.0 * 0.15
    ps_score = max(0.0, min(1.0, ps_mean - neuro_pen))

    # Shared Model Readiness
    scr = ((team_df["Conscientiousness"] + team_df["Reflection_Habit"] + team_df["Cross_Functional_Experience"])/3.0).mean()/5.0
    ids = team_df["EmpID"].tolist()
    past = [parse_partners(x) for x in team_df["Past_Partners"].tolist()]
    ties = 0
    for i in range(len(ids)):
        for j in range(i+1, len(ids)):
            if ids[j] in past[i] or ids[i] in past[j]:
                ties += 1
    max_ties = team_size*(team_size-1)/2
    fam_bonus = min(0.06, 0.06 * (ties / max_ties))
    shared_model = min(1.0, scr + fam_bonus)

    # Diversity bonus by unique roles (contextual)
    unique_roles = team_df["Role"].nunique()
    diversity = (unique_roles - 1) / (min(team_size, 5) - 1) if team_size>1 else 0.0
    if project["complexity"] in ["complex","moderate"]:
        diversity_bonus = 0.6*diversity
    else:
        diversity_bonus = 0.3*diversity
    diversity_bonus = float(min(1.0, max(0.0, diversity_bonus)))

    # Reflexivity capacity
    reflex = float((team_df["Reflection_Habit"]>=4.0).mean())

    return {
        "SkillComplementarity": float(skill_score),
        "CommBalancePotential": float(comm_score),
        "PsychSafetyPotential": float(ps_score),
        "SharedModelReadiness": float(shared_model),
        "ContextualDiversityBonus": float(diversity_bonus),
        "ReflexivityCapacity": float(reflex)
    }

def team_score(feats, weights):
    return sum(weights[k]*feats[k] for k in weights.keys())

def meets_requirements(team_df, req):
    totals = team_df[list(req.keys())].sum()
    for k,v in req.items():
        if v > 0 and totals[k] < v:
            return False
    return True

def generate_candidate_teams(df, team_size, cap):
    # Randomized sampling of combinations; biased to include critical roles frequently
    all_ids = df["EmpID"].tolist()
    roles = df["Role"].unique().tolist()
    role_groups = {r: df[df["Role"]==r]["EmpID"].tolist() for r in roles}
    used = set()
    combos = []
    attempts = 0
    while len(combos) < cap and attempts < cap*8:
        attempts += 1
        # seed with 2 roles if possible
        if len(roles) >= 2:
            rseed = np.random.choice(roles, size=2, replace=False)
            seeds = []
            for r in rseed:
                if role_groups[r]:
                    seeds.append(np.random.choice(role_groups[r]))
        else:
            seeds = []
        remaining = [x for x in all_ids if x not in seeds]
        if len(remaining) < team_size - len(seeds):
            continue
        add = list(np.random.choice(remaining, size=team_size-len(seeds), replace=False))
        combo = tuple(sorted(seeds + add))
        if len(set(combo))==team_size and combo not in used:
            used.add(combo)
            combos.append(combo)
    return combos

# -----------------------------
# RUN
# -----------------------------
project = {
    "requirements": requirements,
    "project_structure_level": structure,
    "complexity": complexity
}

if st.button("🚀 Generate Teams"):
    # Basic validation
    missing_cols = [c for c in ["EmpID","Name","Role","Listening_Preference","Agreeableness","Voice_Comfort","Neuroticism","Conscientiousness","Reflection_Habit","Cross_Functional_Experience","Facilitation_Tendency","Past_Partners"] if c not in df.columns]
    skill_cols_needed = [c for c in requirements.keys() if c not in df.columns]
    if missing_cols or skill_cols_needed:
        st.error(f"Missing columns: {missing_cols + skill_cols_needed}")
        st.stop()

    combos = generate_candidate_teams(df, team_size, max_candidates)
    rows = []
    for combo in combos:
        team_df = df[df["EmpID"].isin(combo)]
        if not meets_requirements(team_df, requirements):
            continue
        feats = team_feature_scores(team_df, project, team_size)
        score = team_score(feats, weights)
        rows.append({
            "Team": ",".join(combo),
            "Score": round(float(score), 6),
            **{k: round(float(v), 6) for k,v in feats.items()}
        })
    res = pd.DataFrame(rows).sort_values("Score", ascending=False).head(30)

    if res.empty:
        st.warning("No teams met the requirements. Consider reducing thresholds or candidate limit.")
    else:
        st.subheader("Top Teams")
        st.dataframe(res, use_container_width=True)

        # Download
        csv = res.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download results CSV", data=csv, file_name="team_results.csv", mime="text/csv")

        # Team details expander
        st.subheader("Team Detail")
        for _, r in res.head(10).iterrows():
            with st.expander(f"Team {r['Team']} — Score {r['Score']:.3f}"):
                ids = r["Team"].split(",")
                detail = df[df["EmpID"].isin(ids)][["EmpID","Name","Role","Seniority","Availability_hrs","Extraversion","Agreeableness","Conscientiousness","Openness","Neuroticism","Voice_Comfort","Listening_Preference","Reflection_Habit","Facilitation_Tendency"] + list(requirements.keys())]
                st.dataframe(detail, use_container_width=True)

st.caption("Tip: Increase candidate pool and loosen requirements to explore more combinations; tighten later for precision.")
