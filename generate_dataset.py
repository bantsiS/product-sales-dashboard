import pandas as pd
import numpy as np
import random
from faker import Faker
from datetime import datetime, timedelta
import os

fake = Faker()

np.random.seed(42)
random.seed(42)

NUM_RECORDS = 8000

pages = {
    "/index.html": "Homepage Visit",
    "/scheduledemo.php": "Schedule Demo",
    "/event.php": "Promotional Event",
    "/prototype.php": "Prototype Inquiry",
    "/aiassistant.php": "AI Assistant Request",
    "/jobs.php": "Job/Service Request",
    "/consultation.php": "Consultation Request",
    "/pricing.php": "Pricing Page Visit",
    "/whitepaper.php": "Whitepaper Download"
}

countries = [
    "Botswana", "South Africa", "Namibia", "Zimbabwe",
    "Kenya", "Nigeria", "United Kingdom", "United States", "Germany"
]

campaigns = [
    "Google Ads", "LinkedIn", "Facebook", "Email Campaign",
    "Direct Visit", "Referral", "Cyber Awareness Webinar"
]

products = [
    "AI Cyber Assistant",
    "Network Security Audit",
    "Penetration Testing",
    "Digital Transformation Advisory",
    "Predictive Maintenance Tool"
]

devices = ["Desktop", "Mobile", "Tablet"]
browsers = ["Chrome", "Edge", "Firefox", "Safari"]

status_codes = [200, 200, 200, 200, 304, 404, 500]

start_date = datetime.now() - timedelta(days=90)

records = []

for _ in range(NUM_RECORDS):
    date_time = start_date + timedelta(
        days=random.randint(0, 90),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59)
    )

    page = random.choice(list(pages.keys()))
    request_type = pages[page]

    session_duration = random.randint(10, 900)
    response_time = random.randint(80, 3000)

    demo_request = 1 if request_type == "Schedule Demo" else 0
    webinar_request = 1 if request_type == "Promotional Event" else 0
    ai_assistant_request = 1 if request_type == "AI Assistant Request" else 0

    conversion_probability = 0.05

    if request_type in ["Schedule Demo", "Consultation Request"]:
        conversion_probability = 0.55
    elif request_type in ["Pricing Page Visit", "Prototype Inquiry"]:
        conversion_probability = 0.35
    elif request_type in ["AI Assistant Request", "Whitepaper Download"]:
        conversion_probability = 0.25

    if session_duration > 400:
        conversion_probability += 0.10

    lead_converted = 1 if random.random() < conversion_probability else 0

    records.append({
        "Date": date_time.date(),
        "Time": date_time.time().strftime("%H:%M:%S"),
        "IP_Address": fake.ipv4(),
        "HTTP_Method": random.choice(["GET", "GET", "GET", "POST"]),
        "Requested_Page": page,
        "Status_Code": random.choice(status_codes),
        "Country": random.choice(countries),
        "Device_Type": random.choice(devices),
        "Browser": random.choice(browsers),
        "Campaign_Source": random.choice(campaigns),
        "Product_Viewed": random.choice(products),
        "Request_Type": request_type,
        "Response_Time_ms": response_time,
        "Session_Duration_seconds": session_duration,
        "Demo_Request": demo_request,
        "Webinar_Request": webinar_request,
        "AI_Assistant_Request": ai_assistant_request,
        "Lead_Converted": lead_converted
    })

df = pd.DataFrame(records)

os.makedirs("data", exist_ok=True)

df.to_csv("data/web_server_logs.csv", index=False)
df.to_excel("data/web_server_logs.xlsx", index=False)

print("Dataset generated successfully.")
print("Files saved in the data folder.")
print(df.head())