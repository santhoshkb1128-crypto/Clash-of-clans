from __future__ import annotations

import os
import json
import base64
import urllib.error
import urllib.request
import re
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timedelta
from typing import TypedDict

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="AI War Room", page_icon="⚔️", layout="wide")
screen_capture = components.declare_component("screen_capture", path=str(Path(__file__).parent / "screen_capture"))
analysis_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="warroom-analysis")


class BattleState(TypedDict, total=False):
    image: str
    scout: str
    tactic: str
    critique: str


def detect_army(screenshot_bytes: bytes) -> tuple[str, str]:
    """Read the player's own army bar from a full screenshot using a focused crop."""
    from PIL import Image

    model_name = os.getenv("OLLAMA_MODEL", "gemma3:4b")
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    image = Image.open(BytesIO(screenshot_bytes)).convert("RGB")
    crop = image.crop((0, int(image.height * 0.76), image.width, image.height))
    buffer = BytesIO()
    crop.save(buffer, format="JPEG", quality=92)
    prompt = ("Read only the player's army bar at the bottom of this Clash of Clans screenshot. Return JSON: "
              "{\"items\":[{\"name\":\"exact troop/spell/hero/siege name\",\"count\":integer_or_null}],"
              "\"unclear\":[\"slot descriptions you cannot identify\"]}. Do not include enemy/base units. "
              "Do not guess names or counts. For unreadable slots, put a short visual description in unclear.")
    body = json.dumps({"model": model_name, "stream": False, "format": "json", "keep_alive": "30m",
                       "messages": [{"role": "user", "content": prompt,
                                     "images": [base64.b64encode(buffer.getvalue()).decode("ascii")]}],
                       "options": {"temperature": 0, "num_predict": 180}}).encode("utf-8")
    request = urllib.request.Request(host + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.loads(response.read().decode("utf-8"))
    content = (result.get("message") or {}).get("content", "").strip()
    data = json.loads(content)
    entries = [f"{item['count']} {item['name']}" if item.get("count") is not None else str(item["name"])
               for item in data.get("items", []) if item.get("name")]
    roster = ", ".join(entries)
    uncertain = ", ".join(data.get("unclear", []))
    note = "Check the detected roster before using it." + (f" Unclear slots: {uncertain}." if uncertain else "")
    return roster, note


def sanitize_village_callouts(output: dict[str, str], context: str = "") -> dict[str, str]:
    """Remove unverified village countdowns and hero-upgrade claims from model text."""
    duration = re.compile(
        r"\b(?:\d{1,4}\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?)|"
        r"\d{1,2}:\d{2}|\d{1,2}\s*h\s*\d{1,2}\s*m)\b",
        re.I,
    )
    timer_claim = re.compile(r"\b(timer|countdown|remaining|left|finishes?|completes?|upgrad(?:e|ed|ing))\b", re.I)
    hero = re.compile(r"\b(barbarian king|archer queen|grand warden|royal champion|heroes?)\b", re.I)
    supplied_context = context.casefold()
    cleaned: dict[str, str] = {}
    removed_claim = False

    for key, value in output.items():
        parts = re.split(r"(?<=[.!?;])\s+|\n+", value)
        kept: list[str] = []
        for part in parts:
            claim_has_duration = bool(duration.search(part) and timer_claim.search(part))
            claim_has_hero_status = bool(hero.search(part) and timer_claim.search(part))
            # A player-supplied war date may be repeated, but must never be repurposed
            # as a building or hero timer.
            context_echo = any(match.group(0).casefold() in supplied_context
                               for match in duration.finditer(part))
            if claim_has_hero_status or (claim_has_duration and not context_echo):
                removed_claim = True
                continue
            kept.append(part.strip())
        cleaned[key] = " ".join(part for part in kept if part).strip()

    if not cleaned.get("scout"):
        cleaned["scout"] = "No upgrade countdown or hero-upgrade state could be verified from this screenshot."
    cleaned["scout"] = (cleaned["scout"].rstrip() +
                         " Hero upgrade status is unverified unless the game explicitly shows that hero upgrading.")
    if removed_claim:
        cleaned["critique"] = (cleaned.get("critique", "").rstrip() +
                                " Confirm any countdown directly in-game before setting a reminder.").strip()
    return cleaned


def fallback_attack_plan(deck: str, candidates: list[str]) -> str:
    """Replace empty one-word tactics with a cautious plan based only on confirmed inputs."""
    if not deck.strip():
        return "No deck confirmed. Add your troops, spells, and available heroes before asking for a strategy."

    major_names = ("Eagle Artillery", "Scattershot", "Inferno Tower", "Air Defense", "X-Bow")
    sector_counts = {hour: 0 for hour in range(1, 13)}
    for item in candidates:
        if not item.startswith(major_names):
            continue
        match = re.search(r"near (\d{1,2}) o'clock", item)
        if match:
            sector = int(match.group(1))
            if 1 <= sector <= 12:
                sector_counts[sector] += 1
    entry = min(sector_counts, key=lambda hour: (sector_counts[hour], hour))
    entry_text = f"{entry} o'clock is only a candidate entry (fewest high-impact detections; not verified safe)."

    air_combo = all(re.search(pattern, deck, re.I) for pattern in
                    (r"\bdragons?\b(?!\s+(?:riders?|duke|electro|inferno|super))", r"\bballoons?\b", r"\bdragon riders?\b"))
    if air_combo:
        count_match = re.search(r"(\d+)\s+dragons?\b(?!\s+(?:riders?|duke|electro|inferno|super))", deck, re.I)
        funnel = "Use confirmed Dragons on the outside edges to keep the push together."
        if count_match and int(count_match.group(1)) >= 2:
            funnel = "Use one confirmed Dragon on each outside edge to form a funnel."
        spell_line = ("Save a listed Invisibility Spell for the main group entering concentrated defense fire; "
                      "do not spend it during the funnel." if re.search(r"\binvisibility spells?\b", deck, re.I)
                      else "Use a listed spell only when the main group reaches a verified threat zone.")
        return (f"Best-fit air plan: {entry_text} {funnel} Send the Dragon Riders toward the verified major defenses and keep the Balloons following the same lane. "
                f"{spell_line} Adjust if the live screen shows the chosen lane is covered by Air Defenses or splash.")

    return (f"Provisional plan: {entry_text} Use only units listed in your confirmed deck to clear both edges, then send the main force through one lane toward the core. "
            "Time only listed spells/heroes to a visible threat or ability cue; check the deck and live coverage before committing.")


def analyze(image_data: str, army_context: str = "", mode: str = "battle", context: str = "", phase: str = "auto") -> tuple[str, str, str]:
    """Analyze one uploaded/shared screenshot with one local Ollama vision call."""
    try:
        from langgraph.graph import END, START, StateGraph
        model_name = os.getenv("OLLAMA_MODEL", "gemma3:4b")
        ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat"

        def run_local_model(state: BattleState) -> BattleState:
            from PIL import Image
            if mode == "village":
                role_prompt = ("You are the Upgrade & Economy Agent reviewing a player's own village screenshot. Identify only clearly visible "
                               "builder availability, laboratory status, and upgrade markers. A hero portrait or home-village icon is NOT proof that the hero is upgrading. "
                               "Never invent or convert countdowns, timer values, builder counts, resource totals, idle status, or war dates. If status is not unmistakably visible, say unknown. "
                               "Suggest at most three prioritized, conditional reminders. For each use 'Action — Reason — When': explain the practical benefit and the visible condition that makes it relevant. "
                               "The Laboratory researches troops/spells; it does not reduce building timers. Builders upgrade buildings. Do not recommend starting a building upgrade when no free builder is visibly confirmed. "
                               "Preserve heroes for war only when the player provides a war schedule. If an upgrade is not clearly evidenced, give conditional advice rather than stating it is active or idle. "
                               "Context supplied by player: " + context + ".")
            else:
                from PIL import Image
                full_image = Image.open(BytesIO(base64.b64decode(image_data))).convert("RGB")
                map_image = full_image.crop((0, 0, full_image.width, int(full_image.height * 0.82)))
                detector_candidates: list[str] = []
                detector_available = False
                try:
                    from coc_detector import WEIGHTS, detect_defenses
                    detector_available = WEIGHTS.is_file()
                    if detector_available:
                        detector_candidates = detect_defenses(map_image)
                except Exception:
                    detector_candidates = []
                if detector_available:
                    evidence_prompt = ("Experimental detector evidence (only candidates at confidence >= 0.65, already sorted by attack threat): "
                                       + ("; ".join(detector_candidates) if detector_candidates else "no defense candidates")
                                       + ". Every defense named by Scout must match this list. If empty, say no defense was verified.")
                else:
                    evidence_prompt = "The trained structure detector is unavailable. Any structure identification must be labeled uncertain."
                from troop_knowledge import confirmed_unit_roles
                role_guide = confirmed_unit_roles(army_context)
                phase_instructions = {
                    "auto": "Infer the phase from the HUD. 'Battle starts in' or a Next button means PRE-ATTACK SCOUTING. An active battle timer/End Battle with deployed troops means ACTIVE RAID. If unclear, return unknown and do not issue a time-sensitive command.",
                    "scouting": "The user selected PRE-ATTACK ENEMY-BASE SCOUTING.",
                    "active": "The user selected ACTIVE RAID. Only describe troops actually visible on the battlefield; never infer them from icons."
                }[phase]
                role_prompt = ("You are an ATTACK COACH for a player attacking an enemy base, never a village-defense coach. " + phase_instructions + " " + evidence_prompt + " "
                               "The image has the player's army bar removed. The confirmed deck is supplied as text and is the sole source of available units. "
                               "Treat the base as enemy buildings, not enemy troops. Do not guess Clan Castle contents. Scout: focus first on Eagle Artillery, Scattershots, Inferno Towers, Air Defenses, and X-Bows; mention lower-priority defenses only if none of those were detected. Do not recite the full detector list. "
                               "Tactician: for scouting, produce a best-fit attack strategy, not just the next button press: name the approach sector and why it is preferable against the detected major threats; outline funnel/opening, main-force sequence, and conditional spell/hero ability timing, using only confirmed deck items. If the deck is incomplete, state the limitation and give a provisional plan without inventing units/counts. During an active raid, give one immediate action grounded in visible deployed troops and threats. Never answer only 'Hold' or 'Wait'. "
                               "Critic: red-team the Tactician's specific plan. State a verdict (keep or adjust), identify the most serious concrete failure mode using the detected major threats and the proposed entry/sequence, then give one correction. Check air-defense/splash coverage for air armies, pathing/funnel for ground armies, and flag Clan Castle/traps as unknown when not revealed. Do not give a generic congestion comment. "
                               "Never recommend deploying buildings, repairing defenses, or prioritizing defense. Never claim a strategy is guaranteed or mathematically optimal. "
                               "Use only these confirmed-unit role notes; never introduce a new troop type or infer troop counts: " + role_guide + ". "
                               "Confirmed deck: " + (army_context or "not supplied") + ". Player context: " + context)
            if mode == "village":
                prompt = (role_prompt + "\nReturn JSON only with string fields scout, tactic, critique. "
                          "Scout: summarize only reliable visible village state; never provide numeric timers or claim a hero is upgrading. "
                          "Tactic: give up to three conditional recommendations in Action — Reason — When format, grounded in visible evidence or clearly labeled as general advice. "
                          "Critique: list what the screenshot cannot establish and what the player should verify. "
                          "Do not fabricate details to fill the response.")
            else:
                prompt = (role_prompt + "\nReturn JSON only with string fields phase, scout, tactic, critique. phase must be scouting, active, or unknown. Tactic must be a concrete imperative with a sector, "
                          "direction, or explicit hold instruction. Keep each concise and evidence-based. "
                          "If evidence is insufficient, say what is missing rather than guessing. Never recommend Cannons/buildings as deployable troops. "
                          "Do not treat defending troops as the player's army. During scouting, do not report troops as visible on the enemy base.")
            if mode == "battle":
                # The original bottom HUD shows the attacker's deck and was misread as enemy units.
                image = map_image
            else:
                image = Image.open(BytesIO(base64.b64decode(image_data))).convert("RGB")
            image_buffer = BytesIO()
            image.save(image_buffer, format="JPEG", quality=88)
            battlefield_b64 = base64.b64encode(image_buffer.getvalue()).decode("ascii")
            payload = json.dumps({
                "model": model_name,
                "stream": False,
                "format": "json",
                "keep_alive": "30m",
                "messages": [{"role": "user", "content": prompt, "images": [battlefield_b64]}],
                "options": {"temperature": 0.1, "num_predict": 360},
            }).encode("utf-8")
            request = urllib.request.Request(ollama_url, data=payload, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    result = json.loads(response.read().decode("utf-8"))
            except urllib.error.URLError as exc:
                raise RuntimeError("Cannot reach Ollama. Make sure Ollama is running and gemma3:4b is installed.") from exc
            message = (result.get("message") or {}).get("content", "").strip()
            if not message:
                raise RuntimeError(f"{model_name} returned an empty answer. Verify it with `ollama run {model_name}`.")
            if message.startswith("```"):
                message = message.strip("`").strip()
                if message.lower().startswith("json"):
                    message = message[4:].strip()
            try:
                parsed = json.loads(message)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Model returned non-JSON text: {message[:120]}") from exc
            output = {key: str(parsed.get(key, "No callout returned.")) for key in ("scout", "tactic", "critique")}
            if mode == "village":
                output = sanitize_village_callouts(output, context)
            detected_phase = str(parsed.get("phase", "unknown")).casefold()
            effective_phase = phase if phase in ("scouting", "active") else detected_phase
            if effective_phase not in ("scouting", "active"):
                effective_phase = "unknown"
            if mode == "battle" and effective_phase in ("scouting", "unknown"):
                impossible_scout_units = re.compile(r"\b(wizards?|archers?|barbarians?|goblins?|giants?|witches?|minions?|hog riders?|valkyries?|dragons?|balloons?|dragon riders?|ice golems?|yetis?|pekka|electro dragons?|root riders?|super minions?|archer queen|barbarian king|grand warden|royal champion|heroes?|troops?|enemy units?)\b", re.I)
                def mentions_enemy_unit(text: str) -> bool:
                    text = re.sub(r"\b(?:wizard towers?|air defenses?|air sweepers?|bomb towers?|inferno towers?|scattershots?|mortars?|x[- ]?bows?)\b", "", text, flags=re.I)
                    return bool(impossible_scout_units.search(text))
                if mentions_enemy_unit(output["scout"]):
                    output["scout"] = "Enemy troops are not confirmed in this frame. Review visible defensive buildings only."
                if mentions_enemy_unit(output["critique"]):
                    output["critique"] = "Do not assume Clan Castle troops or hidden traps; verify them during the raid."
            if mode == "battle" and effective_phase == "unknown":
                output["tactic"] = "Phase unclear. Confirm pre-attack scouting or active raid before following a deployment callout."
            if mode == "battle" and detector_available:
                major_names = ("Eagle Artillery", "Scattershot", "Inferno Tower", "Air Defense", "X-Bow")
                major_candidates = [item for item in detector_candidates if item.startswith(major_names)]
                scout_candidates = major_candidates or detector_candidates[:4]
                if major_candidates:
                    output["scout"] = "High-impact defenses: " + "; ".join(major_candidates[:5]) + "."
                elif scout_candidates:
                    output["scout"] = "No high-impact defense cleared the detector threshold. Other candidates: " + "; ".join(scout_candidates) + "."
                else:
                    output["scout"] = "No high-impact defense was verified by the detector in this frame. Check the base image manually."
                labels = " ".join(detector_candidates).casefold()
                defense_patterns = {
                    "air defense": r"\bair defenses?\b", "air sweeper": r"\bair sweepers?\b",
                    "bomb tower": r"\bbomb towers?\b", "cannon": r"\bcannons?\b",
                    "clan castle": r"\bclan castles?\b", "eagle artillery": r"\beagle artillery\b",
                    "inferno tower": r"\binferno towers?\b", "mortar": r"\bmortars?\b",
                    "scattershot": r"\bscattershots?\b", "wizard tower": r"\bwizard towers?\b",
                    "x-bow": r"\bx[- ]?bows?\b",
                }
                for field in ("scout", "tactic", "critique"):
                    if any(re.search(pattern, output[field], re.I) and name not in labels
                           for name, pattern in defense_patterns.items()):
                        output[field] = ("The detector could not verify the named defense. Use only its listed candidates and "
                                         "check the screenshot manually.")
            if mode == "battle":
                enemy_unit_patterns = [r"\bwizards?\b", r"\barchers?\b(?!\s+queen)", r"\bbarbarians?\b(?!\s+king)", r"\bgoblins?\b(?!\s+prince)", r"\bgiants?\b(?!\s+super)", r"\bwitches?\b(?!\s+super)", r"\bminions?\b(?!\s+super)", r"\bhog riders?\b(?!\s+super)", r"\bvalkyries?\b(?!\s+super)", r"(?<!electro )(?<!baby )(?<!super )\bdragons?\b(?!\s+(?:riders?|duke|electro|inferno|super))", r"\bballoons?\b(?!\s+rocket)", r"\bdragon riders?\b", r"\bice golems?\b", r"\byetis?\b(?!\s+super)", r"\bpekka\b", r"\broot riders?\b", r"\belectro dragons?\b", r"\barcher queen\b", r"\bbarbarian king\b", r"\bgrand warden\b", r"\broyal champion\b", r"\bwarden\b", r"\bking\b", r"\bqueen\b", r"\b(?:invisibility|freeze|rage|heal|healing|jump|haste|clone|lightning|poison|earthquake|overgrowth|recall|revive|bat|skeleton) spells?\b", r"\b(?:battle blimp|stone slammer|siege barracks|wall wrecker|log launcher|flame flinger|battle drill)\b"]
                army_lower = army_context.casefold()
                tactic_unit_text = re.sub(r"\b(?:wizard towers?|air defenses?|air sweepers?|bomb towers?|inferno towers?|scattershots?|mortars?|x[- ]?bows?)\b", "", output["tactic"], flags=re.I)
                if any(re.search(pattern, tactic_unit_text, re.I) and not re.search(pattern, army_lower, re.I) for pattern in enemy_unit_patterns):
                    output["tactic"] = "No deployment command: the suggested troop is not in your confirmed deck. Use only a listed unit."
            if mode == "battle" and re.search(r"\b(deploy|place|build|train)\b.{0,35}\b(cannons?|mortars?|towers?|defen[cs]es|buildings?)\b|prioriti[sz]e\s+defen[cs]e", output["tactic"], re.I):
                output["tactic"] = "No valid attack command returned. Use only your listed troops; ignore this tactic."
            if mode == "battle" and re.fullmatch(r"\s*(hold|wait|no action|no tactic|no deployment command)[.!\s]*", output["tactic"], re.I):
                output["tactic"] = fallback_attack_plan(army_context, detector_candidates if detector_available else [])
            return output

        def tactics(state: BattleState) -> BattleState:
            return {"tactic": state["tactic"]}

        def critic(state: BattleState) -> BattleState:
            return {"critique": state["critique"]}

        graph = StateGraph(BattleState)
        graph.add_node("scout", run_local_model)
        graph.add_node("tactics", tactics)
        graph.add_node("critic", critic)
        graph.add_edge(START, "scout")
        graph.add_edge("scout", "tactics")
        graph.add_edge("tactics", "critic")
        graph.add_edge("critic", END)
        result = graph.compile().invoke({"image": image_data})
        return result["scout"], result["tactic"], result["critique"]
    except Exception as exc:
        message = str(exc)
        if "Cannot reach Ollama" in message:
            return ("Ollama is not running or reachable.", "Start Ollama and load the vision model.", "Setup: install Ollama, then run `ollama pull gemma3:4b`.")
        return ("Local analysis failed.", "No tactic generated for this frame.", f"Ollama error: {message[:180]}")


st.markdown("<style>.stApp{background:#101820;color:#f3f1e8}.block-container{max-width:1400px;padding-top:1.5rem}.war-card{background:#182630;border:1px solid #334550;border-radius:12px;padding:16px;margin:8px 0}.tag{color:#f4b942;font-size:.78rem;font-weight:700;letter-spacing:.08em}</style>", unsafe_allow_html=True)
st.title("⚔️ AI War Room")
st.caption("Live battle callouts • Scout → Tactician → Critic • Village upgrade reminders")

battle_tab, village_tab = st.tabs(["LIVE BATTLE", "VILLAGE PLANNER"])
with battle_tab:
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Analyze an enemy base")
        uploaded = st.file_uploader("Upload a scouting screenshot", type=["png", "jpg", "jpeg"], key="battle_upload")
        if uploaded and st.button("Read my deck from this screenshot", key="read_army_bar"):
            try:
                with st.spinner("Reading troop, spell, siege, and hero slots…"):
                    detected_roster, detection_note = detect_army(uploaded.getvalue())
                st.session_state.army_roster = detected_roster
                st.session_state.army_detection_note = detection_note
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read the army bar: {str(exc)[:200]}")
        army_context = st.text_input("Detected army — review and correct if needed", key="army_roster", placeholder="Use Read my deck from this screenshot")
        if st.session_state.get("army_detection_note"):
            st.caption(st.session_state.army_detection_note)
        battle_context = st.text_input("War context (optional)", placeholder="e.g. Need a safe 2-star plan; war day tomorrow")
        phase_label = st.radio("Screenshot phase", ["Auto-detect from game screen", "Enemy base scouting (before deploying)", "Active raid"], horizontal=True, key="battle_phase_v2")
        battle_phase = {"Auto-detect from game screen": "auto", "Enemy base scouting (before deploying)": "scouting", "Active raid": "active"}[phase_label]
        try:
            from coc_detector import WEIGHTS
            if WEIGHTS.is_file():
                st.caption("Structure detector active · trained on a small 2022 set · held-out test mAP@0.5: 0.88 · verify candidate labels")
            else:
                st.caption("Structure detector weights are missing; visual structure labels may be uncertain.")
        except ImportError:
            st.caption("Install the project requirements to enable the trained structure detector.")
        if uploaded and st.button("Analyze screenshot", type="primary", key="analyze_battle_image"):
            encoded = base64.b64encode(uploaded.getvalue()).decode("ascii")
            with st.spinner("Scout, Tactician, and Critic are reviewing the screenshot…"):
                st.session_state.analysis = analyze(encoded, army_context, "battle", battle_context, battle_phase)
                st.session_state.analysis_at = datetime.now().strftime("%H:%M:%S")
                st.session_state.analysis_mode = "battle"
            st.rerun()
        if uploaded:
            st.image(uploaded, caption="Screenshot submitted for analysis", use_container_width=True)
        with st.expander("Optional: share screen for periodic live callouts"):
            interval = st.select_slider("Sample every", options=[5, 10, 15, 30], value=10, format_func=lambda n: f"{n} seconds")
            latest_action = st.session_state.get("analysis", ("", "", ""))[1]
            notice_id = st.session_state.get("analysis_at", "")
            frame_b64 = screen_capture(interval=interval, notification=latest_action, notification_id=notice_id, key="live_screen_capture", default=None)
            if frame_b64 and frame_b64 != st.session_state.get("last_frame"):
                st.session_state.last_frame = frame_b64
                st.session_state.pending_frame = frame_b64
        future = st.session_state.get("analysis_future")
        if future and future.done():
            try:
                st.session_state.analysis = future.result()
                st.session_state.analysis_at = datetime.now().strftime("%H:%M:%S")
                st.session_state.analysis_mode = "battle"
                st.session_state.analysis_error = None
            except Exception as exc:
                st.session_state.analysis_error = str(exc)
            st.session_state.analysis_future = None
        if st.session_state.get("pending_frame") and not st.session_state.get("analysis_future"):
            st.session_state.analysis_future = analysis_pool.submit(analyze, st.session_state.pop("pending_frame"), army_context)
        st.caption("Auto-detect reads the game HUD. The army bar is removed before base analysis so your own deck cannot be mistaken for enemy troops. Optional sharing samples still frames; it never controls the game.")
    with right:
        st.subheader("Battle callouts")
        result = st.session_state.get("analysis")
        if result:
            st.caption(f"Latest review · {st.session_state.get('analysis_at','')}")
            if st.session_state.get("analysis_future"):
                st.caption("Reviewing the latest frame… previous callouts remain visible.")
            for label, body in zip(["SCOUT", "TACTICIAN", "CRITIC"], result):
                st.markdown(f"<div class='war-card'><div class='tag'>{label}</div><div>{body}</div></div>", unsafe_allow_html=True)
        else:
            if st.session_state.get("analysis_future"):
                st.info("Analyzing the latest frame locally…")
            else:
                st.info("Upload a base screenshot to start. For troop-specific tactics, include your exact army list.")

with village_tab:
    st.subheader("Village reminders")
    st.caption("Upload your village screen for a visual review. The app cannot read private account data or your war calendar automatically.")
    st.caption("Timer text is easy for image models to misread. Confirm countdowns and hero upgrade status in-game before acting.")
    village_image = st.file_uploader("Upload village screenshot", type=["png", "jpg", "jpeg"], key="village_upload")
    war_schedule = st.text_input("Next war start / hero constraints (optional)", placeholder="e.g. War starts in 2 days; keep Archer Queen available")
    if village_image and st.button("Review village screenshot", type="primary", key="analyze_village_image"):
        encoded_village = base64.b64encode(village_image.getvalue()).decode("ascii")
        with st.spinner("Upgrade & Economy Agent is reviewing the village…"):
            st.session_state.village_analysis = analyze(encoded_village, mode="village", context=war_schedule)
            st.session_state.village_analysis_at = datetime.now().strftime("%H:%M:%S")
        st.rerun()
    if village_image:
        st.image(village_image, caption="Village screenshot", use_container_width=True)
    if st.session_state.get("village_analysis"):
        st.caption(f"Village review · {st.session_state.get('village_analysis_at','')}")
        for label, body in zip(["VISIBLE STATE", "UPGRADE PLAN", "REVIEW / UNCERTAINTY"], st.session_state.village_analysis):
            st.markdown(f"<div class='war-card'><div class='tag'>{label}</div><div>{body}</div></div>", unsafe_allow_html=True)
    st.divider()
    st.caption("Add editable reminders below; these are saved only in this app session.")
    with st.form("reminder_form", clear_on_submit=True):
        name = st.text_input("Upgrade or task", placeholder="Laboratory upgrade")
        hours = st.number_input("Remind me in (hours)", min_value=0, max_value=720, value=3)
        priority = st.selectbox("Priority", ["High", "Normal", "Low"])
        submitted = st.form_submit_button("Add reminder", type="primary")
    if submitted and name.strip():
        st.session_state.setdefault("reminders", []).append({"name": name.strip(), "when": datetime.now()+timedelta(hours=hours), "priority": priority})
    reminders = st.session_state.get("reminders", [])
    if reminders:
        for i, item in enumerate(sorted(reminders, key=lambda x: (x["when"], {"High":0,"Normal":1,"Low":2}[x["priority"]]))):
            c1,c2,c3=st.columns([3,2,1]); c1.write(f"**{item['name']}** · {item['priority']}"); c2.write(item["when"].strftime("%b %d, %H:%M"))
            if c3.button("Done", key=f"done_{i}"):
                reminders.remove(item); st.rerun()
    else:
        st.info("No reminders yet. Add a builder, laboratory, hero, or war-prep timer.")

st.divider()
st.caption("Advice can be wrong or delayed. Verify the battlefield yourself and make every in-game decision manually.")
