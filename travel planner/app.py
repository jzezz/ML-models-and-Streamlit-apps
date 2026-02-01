import streamlit as st
import pandas as pd
from datetime import datetime




# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="AI Travel Planner",
    layout="wide"
)

st.title("🧭 Agentic AI Travel Planner (Offline)")
st.caption("Mock Agent • No API • Explainable Decisions")

# -----------------------------------
# LOAD DATA
# -----------------------------------
@st.cache_data
def load_data():
    flights = pd.read_json("flights.json")
    hotels = pd.read_json("hotels.json")
    places = pd.read_json("places.json")

    flights.columns = flights.columns.str.lower().str.strip()
    hotels.columns = hotels.columns.str.lower().str.strip()
    places.columns = places.columns.str.lower().str.strip()

    return flights, hotels, places

flights, hotels, places = load_data()

# -----------------------------------
# FEATURE ENGINEERING
# -----------------------------------
flights["departure_time"] = pd.to_datetime(flights["departure_time"])
flights["arrival_time"] = pd.to_datetime(flights["arrival_time"])
flights["duration_hours"] = (
    flights["arrival_time"] - flights["departure_time"]
).dt.total_seconds() / 3600

# -----------------------------------
# AVAILABLE ROUTES
# -----------------------------------
st.subheader("✈️ Available Flight Routes")

routes = flights[["from", "to"]].drop_duplicates()
routes["route"] = routes["from"] + " → " + routes["to"]

selected_route = st.selectbox(
    "Select a route",
    routes["route"].tolist()
)

source_city, destination_city = selected_route.split(" → ")

# -----------------------------------
# USER INPUTS
# -----------------------------------
st.subheader("🧳 Trip Details")

days = st.slider("Trip duration (days)", 1, 7, 3)
food_per_day = st.number_input(
    "Daily food & local travel budget (₹)",
    min_value=500,
    max_value=5000,
    value=1000,
    step=100
)

# -----------------------------------
# MOCK AGENT LOGIC
# -----------------------------------
def select_flight(src, dst):
    df = flights.copy()
    df["from"] = df["from"].str.lower()
    df["to"] = df["to"].str.lower()

    direct = df[
        (df["from"] == src.lower()) &
        (df["to"] == dst.lower())
    ]

    if not direct.empty:
        flight = direct.sort_values(["price"]).iloc[0]
        note = "Direct flight selected"
        return flight, note

    fallback = df[df["from"] == src.lower()]
    if not fallback.empty:
        flight = fallback.sort_values("price").iloc[0]
        note = "No direct flight – cheapest from source selected"
        return flight, note

    flight = df.sort_values("price").iloc[0]
    note = "Route unavailable – cheapest overall flight selected"
    return flight, note


def select_hotel(city):
    df = hotels[hotels["city"].str.lower() == city.lower()]
    df["value_score"] = df["stars"] / df["price_per_night"]
    return df.sort_values("value_score", ascending=False).iloc[0]


def select_places(city, n=5):
    df = places[places["city"].str.lower() == city.lower()]
    return df.sort_values("rating", ascending=False).head(n)


# -----------------------------------
# GENERATE PLAN
# -----------------------------------
if st.button("🚀 Generate Travel Plan"):
    st.divider()

    flight, flight_note = select_flight(source_city, destination_city)
    hotel = select_hotel(destination_city)
    top_places = select_places(destination_city)

    total_cost = (
        flight["price"] +
        hotel["price_per_night"] * days +
        food_per_day * days
    )

    # -----------------------------------
    # OUTPUT
    # -----------------------------------
    st.subheader("✈️ Selected Flight")
    st.write(f"**Airline:** {flight['airline']}")
    st.write(f"**Route:** {flight['from']} → {flight['to']}")
    st.write(f"**Price:** ₹{flight['price']}")
    st.info(flight_note)

    st.subheader("🏨 Recommended Hotel")
    st.write(f"**Name:** {hotel['name']}")
    st.write(f"**Rating:** ⭐ {hotel['stars']}")
    st.write(f"**Price/Night:** ₹{hotel['price_per_night']}")

    st.subheader("📍 Day-wise Itinerary")
    places_list = top_places["name"].tolist()
    for d in range(days):
        st.write(f"**Day {d+1}:** {', '.join(places_list[d::days])}")

    st.subheader("💰 Budget Breakdown")
    st.write(f"Flight: ₹{flight['price']}")
    st.write(f"Hotel: ₹{hotel['price_per_night'] * days}")
    st.write(f"Food & Travel: ₹{food_per_day * days}")
    st.success(f"**Total Estimated Cost: ₹{total_cost}**")
