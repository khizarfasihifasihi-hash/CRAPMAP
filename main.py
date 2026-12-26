
import os
import sys
import time
import asyncio
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st

from playwright.sync_api import sync_playwright
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Google Maps Lead Scraper",
    page_icon="📍",
    layout="wide"
)

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(
        asyncio.WindowsProactorEventLoopPolicy()
    )


# =====================================================
# GROQ + LANGCHAIN CONFIGURATION
# =====================================================
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

def get_llm():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found in .env file."
        )

    return ChatGroq(
        model="openai/gpt-oss-20b",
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

Create a personalized business introduction message.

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
3. Explain how our services could help the business.
4. Keep the tone friendly and professional.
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
# GOOGLE MAPS LEAD SCRAPER
# =====================================================

def scrape_leads(
    query,
    max_results,
    headless,
    scroll_pause,
    progress_cb,
    status_cb
):

    leads = []

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=headless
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

            status_cb(f"Searching: {query}")

            page.goto(
                search_url,
                wait_until="domcontentloaded",
                timeout=30000
            )

            # Cookie consent
            try:
                page.get_by_role(
                    "button",
                    name="Accept all"
                ).click(timeout=3000)

            except Exception:
                pass

            # Wait for results
            page.wait_for_selector(
                'div[role="feed"]',
                timeout=15000
            )

            feed = page.locator(
                'div[role="feed"]'
            )

            place_links = feed.locator(
                'a[href*="/maps/place/"]'
            )

            # Scroll results
            last_count = 0
            stalls = 0

            while True:

                count = place_links.count()

                status_cb(
                    f"Loading results: {count}"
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
                        timeout=20000
                    )

                    page.wait_for_selector(
                        "h1",
                        timeout=10000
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
                        f"Skipping listing {idx}: {str(e)[:60]}"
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
# STREAMLIT USER INTERFACE
# =====================================================

st.title("📍 AI Google Maps Lead Scraper")

st.caption(
    "Google Maps Business Research + "
    "LangChain + Groq AI Message Generator"
)

# Sidebar settings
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

    headless = st.checkbox(
        "Headless Browser",
        value=True
    )

    run = st.button(
        "🚀 Start Scraping",
        type="primary",
        use_container_width=True
    )


# =====================================================
# SESSION STATE
# =====================================================

if "df" not in st.session_state:
    st.session_state.df = None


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

            with st.spinner("Scraping businesses..."):

                df = scrape_leads(
                    query=query,
                    max_results=max_results,
                    headless=headless,
                    scroll_pause=scroll_pause,
                    progress_cb=lambda frac, msg: (
                        bar.progress(min(frac, 1.0)),
                        status.text(msg)
                    ),
                    status_cb=status.text
                )

            st.session_state.df = df

            bar.progress(1.0)

            status.success(
                f"Successfully collected {len(df)} leads."
            )

        except Exception as e:

            status.error(
                f"Scraping failed: {str(e)}"
            )


# =====================================================
# DISPLAY RESULTS
# =====================================================

df = st.session_state.df

if df is not None:

    if df.empty:

        st.warning("No business leads found.")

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
            int(
                (df["Website"] != "No Website").sum()
            )
        )

        col3.metric(
            "Businesses With Phone",
            int(
                (df["Phone"] != "N/A").sum()
            )
        )

        st.divider()

        # Filters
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
        # GROQ AI MESSAGE GENERATION
        # =================================================

        st.subheader("🤖 Groq AI Message Generator")

        st.write(
            "Generate professional website development "
            "messages using LangChain and Groq."
        )

        if st.button(
            "✨ Generate AI Messages",
            type="primary"
        ):

            try:

                # Initialize model once
                llm = get_llm()

                progress = st.progress(0.0)

                status = st.empty()

                messages = []

                for index, row in df.iterrows():

                    status.text(
                        f"Generating message "
                        f"{index + 1}/{len(df)}"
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

                    messages.append(message)

                    progress.progress(
                        (index + 1) / len(df)
                    )

                    time.sleep(0.5)

                df["AI Message"] = messages

                st.session_state.df = df

                status.success(
                    "AI messages generated successfully!"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"Groq API Error: {str(e)}"
                )

        # =================================================
        # AI MESSAGE PREVIEW
        # =================================================

        if "AI Message" in df.columns:

            st.divider()

            st.subheader("📝 AI Generated Messages")

            for index, row in df.iterrows():

                with st.expander(
                    row["Business Name"]
                ):

                    st.write(
                        row["AI Message"]
                    )

                    if not str(row["AI Message"]).startswith(
                        "Error generating message:"
                    ):

                        st.button(
                            "📋 Copy Message",
                            key=f"copy_{index}",
                            on_click=lambda msg=row["AI Message"]: (
                                st.session_state.update(
                                    {"copied_message": msg}
                                )
                            )
                        )

                        if st.session_state.get(
                            "copied_message"
                        ) == row["AI Message"]:

                            st.code(
                                row["AI Message"],
                                language="text"
                            )

        # =================================================
        # DOWNLOAD CSV
        # =================================================

        st.divider()

        st.subheader("📥 Export Leads")

        csv_data = df.to_csv(
            index=False,
            encoding="utf-8-sig"
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download Leads CSV",
            data=csv_data,
            file_name="groq_ai_business_leads.csv",
            mime="text/csv",
            type="primary"
        )

