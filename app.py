# ShifaGuard AI — app.py

# IMPORTANT:
# This version fixes the "ModuleNotFoundError: No module named 'streamlit'"
# issue by safely handling missing packages.
#
# If Streamlit is not installed, the code will show a clear message instead
# of crashing immediately.
#
# To install required packages locally, run:
# pip install -r requirements.txt

# ============================================================
# SAFE IMPORTS
# ============================================================

try:
    import streamlit as st
except ModuleNotFoundError:
    print("ERROR: streamlit is not installed.")
    print("Run this command first:")
    print("pip install streamlit")
    raise

try:
    from groq import Groq
except ModuleNotFoundError:
    print("ERROR: groq is not installed.")
    print("Run this command first:")
    print("pip install groq")
    raise

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    print("ERROR: python-dotenv is not installed.")
    print("Run this command first:")
    print("pip install python-dotenv")
    raise

try:
    from PyPDF2 import PdfReader
except ModuleNotFoundError:
    print("ERROR: PyPDF2 is not installed.")
    print("Run this command first:")
    print("pip install PyPDF2")
    raise

from io import BytesIO
import os


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="ShifaGuard AI",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("GROQ_API_KEY not found. Create a .env file and add your API key.")
    st.stop()

client = Groq(api_key=api_key)


# ============================================================
# RULE-BASED EMERGENCY CHECK
# ============================================================


def pre_risk_check(symptoms_text):
    emergency_keywords = [
        "chest pain",
        "breathing difficulty",
        "shortness of breath",
        "stroke",
        "unconscious",
        "seizure",
        "severe bleeding",
        "fainting",
        "severe allergic reaction"
    ]

    symptoms_lower = symptoms_text.lower()

    for keyword in emergency_keywords:
        if keyword in symptoms_lower:
            return {
                "risk": "EMERGENCY",
                "reason": f"Critical symptom detected: {keyword}"
            }

    return None


def parse_agent2_output(output_text):
    risk_level = ""
    reason_lines = []
    action_lines = []
    current_section = None

    for raw_line in output_text.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        upper_line = line.upper()

        if upper_line.startswith("RISK LEVEL:"):
            risk_level = line.split(":", 1)[1].strip()
            current_section = None
        elif upper_line.startswith("REASON:"):
            current_section = "reason"
        elif upper_line.startswith("WHAT TO DO NOW:"):
            current_section = "actions"
        elif current_section == "reason":
            reason_lines.append(line)
        elif current_section == "actions":
            action_lines.append(line)

    return {
        "risk_level": risk_level,
        "reason": " ".join(reason_lines).strip(),
        "actions": action_lines,
    }


def extract_text_from_pdf(uploaded_pdf):
    try:
        pdf_reader = PdfReader(BytesIO(uploaded_pdf.getvalue()))
        pages = []

        for page in pdf_reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())

        return "\n\n".join(pages).strip()
    except Exception as error:
        st.error(f"Could not read the uploaded PDF: {error}")
        return ""


# ============================================================
# AGENT 1 — MEDICAL ANALYZER
# ============================================================


def agent1_analyze(symptoms, age, gender):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": f"""
You are Agent 1 — Medical Symptom Analyzer.

Patient:
- Age: {age}
- Gender: {gender}
- Symptoms: {symptoms}

Tasks:
1. Predict top 2–3 possible conditions
2. Identify red flag symptoms
3. Mention warning signs
4. Give brief severity assessment

Keep the response medically safe, simple, and clear.
"""
            }
        ]
    )

    return response.choices[0].message.content


# ============================================================
# AGENT 2 — RISK ASSESSOR
# ============================================================


def agent2_risk(agent1_result, symptoms, age, gender):
    emergency = pre_risk_check(symptoms)

    if emergency:
        return f"""
RISK LEVEL: EMERGENCY

REASON:
{emergency['reason']}

WHAT TO DO NOW:
1. Go to the nearest hospital immediately
2. Do not delay treatment
3. Inform the doctor about all symptoms clearly
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": f"""
You are Agent 2 — Medical Risk Assessor.

Agent 1 Analysis:
{agent1_result}

Patient:
- Age: {age}
- Gender: {gender}
- Symptoms: {symptoms}

Tasks:
1. Verify Agent 1 output
2. Check if any critical issue was missed
3. Classify ONLY one final result:
   - EMERGENCY
   - URGENT
   - MILD
4. Give reason
5. Give 3 immediate next steps

STRICT FORMAT:

RISK LEVEL: <EMERGENCY / URGENT / MILD>

REASON:
...

WHAT TO DO NOW:
1. ...
2. ...
3. ...
"""
            }
        ]
    )

    return response.choices[0].message.content


# ============================================================
# REPORT EXPLAINER
# ============================================================


def agent_report(report_text, language):
    lang_map = {
        "Simple English": "Explain in very simple English.",
        "Roman Urdu": "Explain in Roman Urdu using English letters.",
        "Both": "First English, then Roman Urdu."
    }

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": f"""
You are a medical report explainer.

Report:
{report_text}

Language:
{lang_map[language]}

Explain:
1. What this means
2. How serious it is
3. What to do next
4. Questions to ask the doctor
5. Any positive signs

Keep it simple and patient-friendly.
"""
            }
        ]
    )

    return response.choices[0].message.content


# ============================================================
# UI HEADER
# ============================================================

st.title("🏥 ShifaGuard AI")
st.caption("Dual-Agent Medical Triage + Medical Report Explainer")
st.write("Safe medical guidance before hospital visits — English + Roman Urdu")

mode = st.radio(
    "Choose Service",
    ["Symptom Triage", "Medical Report Explainer"],
    horizontal=True
)


# ============================================================
# SYMPTOM TRIAGE SECTION
# ============================================================

if mode == "Symptom Triage":
    st.subheader("Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=110, value=25)

    with col2:
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])

    symptoms = st.text_area(
        "Describe Symptoms",
        placeholder="Example: chest pain, breathing difficulty, fever"
    )

    if st.button("Analyze Symptoms"):
        if not symptoms.strip():
            st.error("Please enter symptoms first.")
        else:
            with st.spinner("Agent 1 analyzing symptoms..."):
                result1 = agent1_analyze(symptoms, age, gender)

            st.subheader("Agent 1 Result")
            st.write(result1)

            with st.spinner("Agent 2 assessing risk..."):
                result2 = agent2_risk(result1, symptoms, age, gender)

            parsed_result2 = parse_agent2_output(result2)

            st.subheader("Agent 2 Result")
            if parsed_result2["risk_level"]:
                risk_level = parsed_result2["risk_level"].upper()

                if risk_level == "EMERGENCY":
                    st.error(f"Final Risk Level: {risk_level}")
                elif risk_level == "URGENT":
                    st.warning(f"Final Risk Level: {risk_level}")
                else:
                    st.success(f"Final Risk Level: {risk_level}")

                details_col1, details_col2 = st.columns([1, 2])

                with details_col1:
                    st.metric("Risk Level", risk_level)

                with details_col2:
                    if parsed_result2["reason"]:
                        st.markdown(f"**Reason:** {parsed_result2['reason']}")

                if parsed_result2["actions"]:
                    st.markdown("**Immediate Next Steps:**")
                    for action in parsed_result2["actions"]:
                        st.write(action)
            else:
                st.info("Agent 2 returned a response, but the risk level could not be parsed cleanly.")

            with st.expander("Show full Agent 2 output"):
                st.code(result2, language="text")


# ============================================================
# REPORT EXPLAINER SECTION
# ============================================================

else:
    st.subheader("Medical Report Explainer")

    uploaded_report = st.file_uploader(
        "Upload Medical Report PDF (optional)",
        type=["pdf"]
    )

    report_text = st.text_area(
        "Paste Medical Report",
        placeholder="Paste CBC, blood report, X-ray findings, etc."
    )

    language = st.selectbox(
        "Explain In",
        ["Simple English", "Roman Urdu", "Both"]
    )

    if st.button("Explain Report"):
        extracted_pdf_text = ""

        if uploaded_report is not None:
            extracted_pdf_text = extract_text_from_pdf(uploaded_report)

        combined_report_text = report_text.strip()

        if extracted_pdf_text:
            combined_report_text = f"{combined_report_text}\n\n{extracted_pdf_text}".strip()

        if not combined_report_text:
            st.error("Please paste report text or upload a PDF first.")
        else:
            with st.spinner("Analyzing report..."):
                explanation = agent_report(combined_report_text, language)

            st.subheader("Report Explanation")
            st.write(explanation)

            if extracted_pdf_text:
                with st.expander("Show extracted PDF text"):
                    st.text(extracted_pdf_text)


# ============================================================
# DISCLAIMER
# ============================================================

st.markdown("---")
st.info(
    "Medical Disclaimer: ShifaGuard AI provides general guidance only and does not replace professional doctors."
)


# ============================================================
# TEST CASES (REFERENCE)
# ============================================================
# 1. chest pain + breathing difficulty → EMERGENCY
# 2. high fever + vomiting → URGENT
# 3. mild cough + headache → MILD
# 4. severe bleeding → EMERGENCY
# 5. seasonal allergy → MILD
# 6. seizure → EMERGENCY
# 7. common cold → MILD
