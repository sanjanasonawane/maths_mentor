import json
import os
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv

from agents.explainer_agent import explain_answer
from agents.parser_agent import ParsedProblem, parse_problem
from agents.router_agent import route_topic
from agents.solver_agent import solve_problem
from agents.verifier_agent import verify_solution
from memory.store import log_interaction, search_similar
from multimodal.handlers import handle_text_input, run_asr, run_ocr
from rag.pipeline import retrieve_context

load_dotenv()

st.set_page_config(page_title="AI Planet Math Mentor", layout="wide")


def init_state():
    defaults = {
        "clean_text": "",
        "parser_output": None,
        "retrieved_chunks": [],
        "solver_output": None,
        "verified": None,
        "explanation": "",
        "agent_trace": [],
        "needs_hitl": False,
        "user_feedback": "",
        "final_answer": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def log_trace(event: str):
    st.session_state.agent_trace.append(event)


def hitl_ui():
    st.subheader("Human-in-the-Loop (HITL)")
    edited_answer = st.text_area("Edit/approve answer", value=st.session_state.get("final_answer", ""), height=120)
    comment = st.text_area("Comment (optional)", value=st.session_state.get("user_feedback", ""), height=80)
    cols = st.columns(2)
    with cols[0]:
        approved = st.button("Approve answer ✅")
    with cols[1]:
        rejected = st.button("Reject and request rerun ❌")
    if approved:
        st.session_state.final_answer = edited_answer
        st.session_state.user_feedback = comment
        st.session_state.needs_hitl = False
        st.success("Answer approved by human.")
    if rejected:
        st.session_state.needs_hitl = True
        st.warning("Answer rejected. Please adjust inputs or rerun.")


def main():
    init_state()
    st.title("AI Planet Math Mentor")
    st.caption("Multimodal math helper with RAG, agents, HITL, and memory.")

    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        st.error("Missing OPENAI_API_KEY. Set it in .env before running.")
        st.stop()

    # Input selection
    mode = st.radio("Choose input type", ["Text", "Image", "Audio"], horizontal=True)
    text_result = None

    if mode == "Text":
        raw = st.text_area("Enter math problem", height=150)
        if st.button("Use text"):
            text_result = handle_text_input(raw)
            st.session_state.clean_text = text_result.text
            st.session_state.needs_hitl = text_result.needs_hitl
            log_trace(f"Text input captured (conf={text_result.confidence:.2f})")
    elif mode == "Image":
        file = st.file_uploader("Upload image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if file and st.button("Run OCR"):
            text_result = run_ocr(file.read())
            st.session_state.clean_text = text_result.text
            st.session_state.needs_hitl = text_result.needs_hitl
            st.info(f"OCR confidence: {text_result.confidence:.2f}")
            st.text_area("Extracted text (editable)", value=text_result.text, height=120, key="ocr_edit")
            if st.button("Save OCR text"):
                st.session_state.clean_text = st.session_state.ocr_edit
            log_trace(f"OCR processed (conf={text_result.confidence:.2f})")
    else:
        file = st.file_uploader("Upload audio (wav/mp3/m4a)", type=["wav", "mp3", "m4a"])
        if file and st.button("Run ASR"):
            text_result = run_asr(file.read())
            st.session_state.clean_text = text_result.text
            st.session_state.needs_hitl = text_result.needs_hitl
            st.info(f"ASR confidence: {text_result.confidence:.2f}")
            st.text_area("Transcript (editable)", value=text_result.text, height=120, key="asr_edit")
            if st.button("Save transcript"):
                st.session_state.clean_text = st.session_state.asr_edit
            log_trace(f"ASR processed (conf={text_result.confidence:.2f})")

    if st.session_state.needs_hitl and st.session_state.clean_text:
        st.warning("Low confidence on input. Please review or edit before proceeding.")

    st.divider()

    # Parser
    if st.button("Parse problem"):
        parsed: ParsedProblem = parse_problem(st.session_state.clean_text)
        st.session_state.parser_output = parsed.model_dump()
        st.session_state.needs_hitl = parsed.needs_clarification
        log_trace("Parser agent executed")

    if st.session_state.parser_output:
        st.subheader("Structured problem JSON")
        st.json(st.session_state.parser_output)
        if st.session_state.parser_output.get("needs_clarification"):
            st.warning("Parser requests clarification. Please edit problem text.")
            clarified = st.text_area(
                "Clarify missing info", value=st.session_state.clean_text, height=120, key="clarify_text"
            )
            if st.button("Apply clarification"):
                st.session_state.clean_text = clarified
                st.session_state.parser_output["problem_text"] = clarified
                st.session_state.parser_output["needs_clarification"] = False
                st.session_state.needs_hitl = False
                log_trace("Clarification applied")

    st.divider()

    # Memory lookup
    if st.session_state.parser_output:
        st.subheader("Similar past problems (memory)")
        sims = search_similar(st.session_state.parser_output.get("problem_text", ""))
        if sims:
            for item in sims:
                st.markdown(f"- Sim={item['similarity']:.2f} • {item['input_text']} → {item['final_answer']}")
        else:
            st.caption("No similar problems logged yet.")

    # RAG retrieval
    if st.session_state.parser_output and st.button("Retrieve context"):
        st.session_state.retrieved_chunks = retrieve_context(st.session_state.parser_output["problem_text"])
        log_trace("RAG retriever executed")

    if st.session_state.retrieved_chunks:
        st.subheader("Retrieved context")
        for i, chunk in enumerate(st.session_state.retrieved_chunks, 1):
            st.code(f"[{i}] {chunk}")

    # Router
    topic = None
    if st.session_state.parser_output:
        topic = route_topic(st.session_state.parser_output)
        st.info(f"Intent router topic: {topic}")
        log_trace(f"Router classified topic={topic}")

    st.divider()

    # Solve + verify
    if st.session_state.parser_output and st.button("Solve"):
        solver_out = solve_problem(st.session_state.parser_output, st.session_state.retrieved_chunks)
        st.session_state.solver_output = solver_out
        log_trace("Solver agent executed")

        verified = verify_solution(st.session_state.parser_output, solver_out)
        st.session_state.verified = verified
        st.session_state.final_answer = verified.get("verified_answer", "")
        st.session_state.needs_hitl = st.session_state.needs_hitl or verified.get("needs_hitl", False)
        log_trace(f"Verifier agent executed (conf={verified.get('confidence', 0):.2f})")

        st.session_state.explanation = explain_answer(st.session_state.parser_output, verified)
        log_trace("Explainer agent executed")

    if st.session_state.solver_output:
        st.subheader("Solution")
        st.write(st.session_state.final_answer)
        st.caption(st.session_state.solver_output.get("reasoning", ""))

    if st.session_state.verified:
        st.subheader("Verifier")
        st.write(f"Confidence: {st.session_state.verified.get('confidence', 0):.2f}")
        issues = st.session_state.verified.get("issues", [])
        if issues:
            st.markdown("Issues noted:")
            for issue in issues:
                st.markdown(f"- {issue}")
        if st.session_state.verified.get("needs_hitl"):
            st.warning("Verifier flagged low confidence → HITL suggested.")

    if st.session_state.explanation:
        st.subheader("Explanation")
        st.write(st.session_state.explanation)

    if st.session_state.final_answer and st.button("Request recheck (HITL)"):
        st.session_state.needs_hitl = True
        log_trace("User requested HITL recheck")

    # HITL handling
    if st.session_state.needs_hitl:
        hitl_ui()

    # Feedback buttons
    if st.session_state.final_answer:
        cols = st.columns(2)
        with cols[0]:
            if st.button("✅ Correct"):
                st.session_state.user_feedback = "correct"
        with cols[1]:
            if st.button("❌ Incorrect (add comment below)"):
                st.session_state.user_feedback = st.text_input("Comment", key="fb_comment")

    # Trace panel
    with st.expander("Agent trace"):
        for step in st.session_state.agent_trace:
            st.markdown(f"- {step}")

    # Persist memory when we have a final answer
    if st.session_state.final_answer and st.button("Save to memory"):
        log_interaction(
            input_text=st.session_state.clean_text,
            parsed_json=st.session_state.parser_output or {},
            retrieved_docs=st.session_state.retrieved_chunks,
            final_answer=st.session_state.final_answer,
            verifier_confidence=st.session_state.verified.get("confidence", 0) if st.session_state.verified else 0,
            needs_hitl=st.session_state.needs_hitl,
            user_feedback=st.session_state.user_feedback,
        )
        st.success("Interaction saved to memory.")
        log_trace("Memory updated")


if __name__ == "__main__":
    main()