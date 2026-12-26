
import os
import sys
import re
import time
import subprocess
from urllib.parse import quote_plus, quote

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# =====================================================
# PLAYWRIGHT BROWSER CONFIGURATION
# =====================================================

os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/tmp/ms-playwright"

from playwright.sync_api import sync_playwright
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Google Maps Lead Scraper",
    page_icon="📍",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #101827;
    color: white;
}
section[data-testid="stSidebar"] {
    background: #172337;
}
h1, h2, h3 {
    color: #ffffff;
}
.stButton button {
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# CHROMIUM INSTALLATION
# =====================================================

@st.cache_resource(show_spinner=False)
def install_chromium():

    try:
        browser_path = os.environ["PLAYWRIGHT_BROWSERS_PATH"]
        os.makedirs(browser_path, exist_ok=True)

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "playwright",
                "install",
                "chromium"
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env=os.environ.copy()
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr or result.stdout
            )

        return True

    except Exception as e:
        st.error("Chromium installation failed.")
        st.code(str(e))
        return False


# =====================================================
# GROQ CONFIGURATION
# =====================================================

def get_llm():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Add it in Streamlit Secrets."
            )

    model = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

    return ChatGroq(
        model=model,
        temperature=0.7,
        api_key=api_key
    )


# =====================================================
# AI MESSAGE GENERATOR
# =====================================================

def generate_business_message(name, website, address):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template("""
You are a professional business outreach assistant.

Write a personalized WhatsApp introduction.

Business Name: {name}
Website: {website}
Address: {address}

Our Services:
- Website Development
- Python Programming
- Web Application Development

Instructions:
1. Write a professional greeting.
2. Introduce our development services.
3. Explain how our services could help.
4. Keep the message friendly and professional.
5. Include a call to action.
6. Never invent business information.
7. Maximum 120 words.

Return only the message.
""")

    chain = prompt | llm

    response = chain.invoke({
        "name": name,
        "website": website,
        "address": address
    })

    return response.content


# =====================================================
# WHATSAPP PHONE NUMBER CLEANER
# =====================================================

def clean_phone(phone, country_code="92"):

    if not phone or str(phone).upper() in ["N/A", "NONE"]:
        return ""

    number = re.sub(r"\D", "", str(phone))

    if number.startswith("00"):
        number = number[2:]

    if number.startswith("0"):
        number = country_code + number[1:]

    elif len(number) == 10 and number.startswith("3"):
        number = country_code + number

    if not 8 <= len(number) <= 15:
        return ""

    return number


def whatsapp_link(phone, message="", country_code="92"):

    number = clean_phone(phone, country_code)

    if not number:
        return ""

    url = f"https://wa.me/{number}"

    if message:
        url += "?text=" + quote(message)

    return url


# =====================================================
# GOOGLE MAPS SCRAPER
# =====================================================

def scrape_leads(
    query,
    max_results,
    scroll_pause,
    progress_cb,
    status_cb,
    country_code
):

    leads = []

    if not install_chromium():
        raise RuntimeError(
            "Could not install Chromium. Check logs."
        )

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=True,
            args=["--no-sandbox"]
        )

        context = browser.new_context(
            locale="en-US"
        )

        page = context.new_page()

        try:

            search_url = (
                "https://www.google.com/maps/search/"
                + quote_plus(query)
            )

            status_cb("Opening Google Maps...")

            page.goto(
                search_url,
                wait_until="domcontentloaded",
                timeout=60000
            )

            # Cookie consent
            try:
                page.get_by_role(
                    "button",
                    name="Accept all"
                ).click(timeout=3000)
            except Exception:
                pass

            page.wait_for_selector(
                'div[role="feed"]',
                timeout=30000
            )

            feed = page.locator(
                'div[role="feed"]'
            )

            place_links = feed.locator(
                'a[href*="/maps/place/"]'
            )

            # Scroll Google Maps results
            last_count = 0
            stalls = 0

            while True:

                count = place_links.count()

                status_cb(
                    f"Loading businesses: {count}"
                )

                if count >= max_results:
                    break

                stalls = (
                    stalls + 1
                    if count == last_count
                    else 0
                )

                if stalls >= 5:
                    break

                last_count = count

                feed.evaluate(
                    "el => el.scrollTop = el.scrollHeight"
                )

                time.sleep(scroll_pause)

            # Collect unique URLs
            urls = []
            seen = set()

            for item in place_links.all():

                href = item.get_attribute("href")

                if href and href not in seen:

                    seen.add(href)
                    urls.append(href)

                if len(urls) >= max_results:
                    break

            total = len(urls)

            status_cb(
                f"Found {total} businesses."
            )

            # Extract business details
            for idx, url in enumerate(urls, 1):

                try:

                    page.goto(
                        url,
                        wait_until="domcontentloaded",
                        timeout=30000
                    )

                    page.wait_for_selector(
                        "h1",
                        timeout=15000
                    )

                    name = page.locator(
                        "h1"
                    ).first.inner_text()

                    # Website
                    website_loc = page.locator(
                        'a[data-item-id="authority"]'
                    )

                    website = (
                        website_loc.first.get_attribute("href")
                        if website_loc.count()
                        else "No Website"
                    )

                    # Phone
                    phone_loc = page.locator(
                        'button[data-item-id*="phone:tel:"]'
                    )

                    phone = (
                        phone_loc.first.get_attribute(
                            "aria-label"
                        ).replace("Phone:", "").strip()
                        if phone_loc.count()
                        else "N/A"
                    )

                    # Address
                    address_loc = page.locator(
                        'button[data-item-id="address"]'
                    )

                    address = (
                        address_loc.first.get_attribute(
                            "aria-label"
                        ).replace("Address:", "").strip()
                        if address_loc.count()
                        else "N/A"
                    )

                    leads.append({
                        "Business Name": name,
                        "Phone": phone,
                        "Website": website,
                        "Address": address,
                        "Google Maps URL": url
                    })

                except Exception as e:

                    status_cb(
                        f"Skipping {idx}: {str(e)[:60]}"
                    )

                progress_cb(
                    idx / total if total else 1,
                    f"[{idx}/{total}] Scraped {len(leads)}"
                )

                time.sleep(1)

        finally:
            browser.close()

    return pd.DataFrame(leads)


# =====================================================
# SESSION STATE
# =====================================================

if "df" not in st.session_state:
    st.session_state.df = None

if "ai_messages" not in st.session_state:
    st.session_state.ai_messages = {}


# =====================================================
# DASHBOARD HEADER
# =====================================================

st.title("📍 AI Google Maps Lead Scraper")

st.caption(
    "Google Maps + Playwright + LangChain + Groq AI + WhatsApp"
)

st.divider()


# =====================================================
# SIDEBAR SETTINGS
# =====================================================

with st.sidebar:

    st.header("⚙️ Settings")

    query = st.text_input(
        "Search Business",
        value="GYM in Karachi, DHA"
    )

    max_results = st.slider(
        "Maximum Results",
        10,
        100,
        50,
        step=10
    )

    scroll_pause = st.slider(
        "Scroll Delay",
        1.0,
        5.0,
        2.0,
        step=0.5
    )

    country_code = st.text_input(
        "WhatsApp Country Code",
        value="92"
    )

    st.caption(
        "Pakistan = 92, India = 91, USA = 1"
    )

    run = st.button(
        "🚀 Start Scraping",
        type="primary",
        use_container_width=True
    )

    st.divider()

    st.info(
        "Find business leads and generate "
        "personalized AI outreach messages."
    )


# =====================================================
# START SCRAPING
# =====================================================

if run:

    if not query.strip():

        st.error("Please enter a search query.")

    else:

        bar = st.progress(0.0)
        status = st.empty()

        try:

            with st.spinner("Scraping Google Maps..."):

                df = scrape_leads(
                    query=query,
                    max_results=max_results,
                    scroll_pause=scroll_pause,
                    progress_cb=lambda frac, msg: (
                        bar.progress(min(frac, 1.0)),
                        status.text(msg)
                    ),
                    status_cb=status.text,
                    country_code=country_code
                )

            st.session_state.df = df
            st.session_state.ai_messages = {}

            bar.progress(1.0)

            status.success(
                f"Collected {len(df)} businesses!"
            )

        except Exception as e:

            status.error(
                f"Scraping failed: {str(e)}"
            )


# =====================================================
# DISPLAY LEADS
# =====================================================

df = st.session_state.df

if df is not None:

    if df.empty:

        st.warning("No businesses found.")

    else:

        st.divider()

        st.subheader("📊 Lead Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Leads",
            len(df)
        )

        col2.metric(
            "Businesses With Website",
            int((df["Website"] != "No Website").sum())
        )

        col3.metric(
            "Businesses With Phone",
            int((df["Phone"] != "N/A").sum())
        )

        st.divider()

        st.subheader("🔎 Business Leads")

        only_no_site = st.checkbox(
            "Show businesses without websites"
        )

        view = (
            df[df["Website"] == "No Website"]
            if only_no_site
            else df
        )

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # =================================================
        # WHATSAPP CONTACT BUTTONS
        # =================================================

        st.subheader("💬 WhatsApp Business Contacts")

        for index, row in df.iterrows():

            with st.expander(
                f"📍 {row['Business Name']}"
            ):

                st.write("Phone:", row["Phone"])

                link = whatsapp_link(
                    row["Phone"],
                    country_code=country_code
                )

                if link:

                    st.link_button(
                        "💬 Open WhatsApp",
                        link,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "Valid WhatsApp number not available."
                    )

        st.divider()

        # =================================================
        # GROQ AI MESSAGE GENERATION
        # =================================================

        st.subheader("🤖 Groq AI Message Generator")

        st.write(
            "Generate personalized business outreach messages."
        )

        if st.button(
            "✨ Generate AI Messages",
            type="primary"
        ):

            try:

                get_llm()

                progress = st.progress(0.0)
                status = st.empty()

                messages = {}

                for index, row in df.iterrows():

                    status.text(
                        f"Generating message {index + 1}/{len(df)}"
                    )

                    try:

                        message = generate_business_message(
                            row["Business Name"],
                            row["Website"],
                            row["Address"]
                        )

                    except Exception as e:

                        message = (
                            f"Error generating message: {str(e)}"
                        )

                    messages[index] = message

                    progress.progress(
                        (index + 1) / len(df)
                    )

                    time.sleep(0.3)

                st.session_state.ai_messages = messages

                status.success(
                    "AI messages generated!"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"Groq API Error: {str(e)}"
                )

        # =================================================
        # AI MESSAGE PREVIEW AND WHATSAPP
        # =================================================

        if st.session_state.ai_messages:

            st.divider()

            st.subheader("📝 AI Generated Messages")

            for index, row in df.iterrows():

                message = st.session_state.ai_messages.get(
                    index,
                    ""
                )

                with st.expander(
                    f"✉️ {row['Business Name']}"
                ):

                    if message.startswith(
                        "Error generating message:"
                    ):

                        st.error(message)
                        continue

                    edited_message = st.text_area(
                        "Edit your message before sending",
                        value=message,
                        key=f"message_{index}",
                        height=150
                    )

                    link = whatsapp_link(
                        row["Phone"],
                        edited_message,
                        country_code
                    )

                    if link:

                        st.link_button(
                            "💬 Open WhatsApp with AI Message",
                            link,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "No valid WhatsApp number available."
                        )

        # =================================================
        # CSV EXPORT
        # =================================================

        st.divider()

        st.subheader("📥 Export Leads")

        export_df = df.copy()

        if st.session_state.ai_messages:

            export_df["AI Message"] = [
                st.session_state.ai_messages.get(i, "")
                for i in df.index
            ]

        csv_data = export_df.to_csv(
            index=False,
            encoding="utf-8-sig"
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download Leads CSV",
            data=csv_data,
            file_name="ai_google_maps_leads.csv",
            mime="text/csv",
            type="primary"
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Google Maps Lead Scraper | "
    "Powered by Python, Streamlit, Playwright, LangChain and Groq"
)
