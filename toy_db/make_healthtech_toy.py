#!/usr/bin/env python3
"""Build the `healthtech_toy` demo database for the ABISS live demo (ICDE 2027).

A fictional mid-size Italian health-tech company ("Nexora") that sells software
modules and connected devices to clinics and hospitals. Customers are
organisations, employees are fictional; there is no patient or health data.

Deterministic (fixed seed, no clock reads). Run:

    uv run --no-project --with openpyxl python toy_db/make_healthtech_toy.py

Outputs, relative to this file (only these files are deleted and rewritten;
the bikeshare_toy files in the same folders are left alone):
    healthtech_toy/healthtech_toy.sqlite
    healthtech_toy/database_description/<table>.csv   (BIRD format)
    exports/healthtech_toy.sql
    exports/healthtech_toy_csv.zip
    exports/healthtech_toy.xlsx
    exports/healthtech_toy.zip

Status columns describe the company at the snapshot date 2025-12-15.
"""

import csv
import io
import random
import re
import shutil
import sqlite3
import sys
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

SEED = 2027
DB_ID = "healthtech_toy"
HERE = Path(__file__).resolve().parent
DB_DIR = HERE / DB_ID
DB_PATH = DB_DIR / f"{DB_ID}.sqlite"
DESC_DIR = DB_DIR / "database_description"
EXPORT_DIR = HERE / "exports"
EXPORT_FILES = [EXPORT_DIR / f"{DB_ID}{suffix}" for suffix in (".sql", "_csv.zip", ".xlsx", ".zip")]
FIXED_ZIP_TIME = (2025, 12, 31, 12, 0, 0)
SNAPSHOT = date(2025, 12, 15)
EMAIL_DOMAIN = "nexora-health.example"

# --------------------------------------------------------------------------
# Schema (parent tables first; managers always have a lower employee_id)
# --------------------------------------------------------------------------

SCHEMA = [
    """CREATE TABLE departments (
    department_id  INTEGER PRIMARY KEY,
    name           TEXT    NOT NULL,
    function       TEXT    NOT NULL,
    office_city    TEXT    NOT NULL,
    region         TEXT    NOT NULL,
    cost_center    TEXT    NOT NULL UNIQUE,
    annual_budget  REAL    NOT NULL
)""",
    """CREATE TABLE employees (
    employee_id    INTEGER PRIMARY KEY,
    first_name     TEXT    NOT NULL,
    last_name      TEXT    NOT NULL,
    email          TEXT    NOT NULL UNIQUE,
    department_id  INTEGER NOT NULL,
    manager_id     INTEGER,
    job_title      TEXT    NOT NULL,
    job_level      INTEGER NOT NULL,
    birth_year     INTEGER NOT NULL,
    hire_date      TEXT    NOT NULL,
    salary         REAL    NOT NULL,
    status         TEXT    NOT NULL,
    FOREIGN KEY (department_id) REFERENCES departments(department_id),
    FOREIGN KEY (manager_id)    REFERENCES employees(employee_id)
)""",
    """CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    sku           TEXT    NOT NULL UNIQUE,
    name          TEXT    NOT NULL,
    product_type  TEXT    NOT NULL,
    category      TEXT    NOT NULL,
    version       TEXT    NOT NULL,
    release_date  TEXT    NOT NULL,
    list_price    REAL    NOT NULL,
    monthly_fee   REAL,
    status        TEXT    NOT NULL
)""",
    """CREATE TABLE customers (
    customer_id       INTEGER PRIMARY KEY,
    name              TEXT    NOT NULL,
    customer_type     TEXT    NOT NULL,
    ownership         TEXT    NOT NULL,
    city              TEXT    NOT NULL,
    region            TEXT    NOT NULL,
    beds              INTEGER,
    account_owner_id  INTEGER NOT NULL,
    status            TEXT    NOT NULL,
    FOREIGN KEY (account_owner_id) REFERENCES employees(employee_id)
)""",
    """CREATE TABLE contracts (
    contract_id        INTEGER PRIMARY KEY,
    contract_code      TEXT    NOT NULL UNIQUE,
    customer_id        INTEGER NOT NULL,
    product_id         INTEGER NOT NULL,
    signed_by_id       INTEGER NOT NULL,
    quantity           INTEGER NOT NULL,
    discount_pct       REAL    NOT NULL,
    unit_price         REAL    NOT NULL,
    monthly_fee        REAL    NOT NULL,
    total_value        REAL    NOT NULL,
    billing_frequency  TEXT    NOT NULL,
    signed_date        TEXT    NOT NULL,
    start_date         TEXT    NOT NULL,
    end_date           TEXT    NOT NULL,
    status             TEXT    NOT NULL,
    FOREIGN KEY (customer_id)  REFERENCES customers(customer_id),
    FOREIGN KEY (product_id)   REFERENCES products(product_id),
    FOREIGN KEY (signed_by_id) REFERENCES employees(employee_id)
)""",
    """CREATE TABLE device_deployments (
    deployment_id     INTEGER PRIMARY KEY,
    device_serial     TEXT    NOT NULL UNIQUE,
    contract_id       INTEGER NOT NULL,
    installed_by_id   INTEGER NOT NULL,
    install_date      TEXT    NOT NULL,
    site_department   TEXT    NOT NULL,
    firmware_version  TEXT    NOT NULL,
    status            TEXT    NOT NULL,
    FOREIGN KEY (contract_id)     REFERENCES contracts(contract_id),
    FOREIGN KEY (installed_by_id) REFERENCES employees(employee_id)
)""",
    """CREATE TABLE invoices (
    invoice_id      INTEGER PRIMARY KEY,
    invoice_number  TEXT    NOT NULL UNIQUE,
    contract_id     INTEGER NOT NULL,
    invoice_type    TEXT    NOT NULL,
    issue_date      TEXT    NOT NULL,
    due_date        TEXT    NOT NULL,
    paid_date       TEXT,
    amount          REAL    NOT NULL,
    vat_amount      REAL    NOT NULL,
    status          TEXT    NOT NULL,
    FOREIGN KEY (contract_id) REFERENCES contracts(contract_id)
)""",
    """CREATE TABLE support_tickets (
    ticket_id       INTEGER PRIMARY KEY,
    customer_id     INTEGER NOT NULL,
    product_id      INTEGER NOT NULL,
    deployment_id   INTEGER,
    assigned_to_id  INTEGER NOT NULL,
    opened_at       TEXT    NOT NULL,
    closed_at       TEXT,
    priority        TEXT    NOT NULL,
    category        TEXT    NOT NULL,
    subject         TEXT    NOT NULL,
    status          TEXT    NOT NULL,
    FOREIGN KEY (customer_id)    REFERENCES customers(customer_id),
    FOREIGN KEY (product_id)     REFERENCES products(product_id),
    FOREIGN KEY (deployment_id)  REFERENCES device_deployments(deployment_id),
    FOREIGN KEY (assigned_to_id) REFERENCES employees(employee_id)
)""",
]
TABLES = ["departments", "employees", "products", "customers", "contracts",
          "device_deployments", "invoices", "support_tickets"]

SNAP = "status at the snapshot date 2025-12-15"
DESCRIPTIONS = {
    "departments": [
        ("department_id", "department id", "unique identifier of the department (team)", "integer", ""),
        ("name", "department name", "name of the department", "text", ""),
        ("function", "function", "business function the department belongs to", "text",
         "Executive, Engineering, Product, Sales, Customer Support, Field Service, Regulatory & Quality, Corporate"),
        ("office_city", "office city", "city of the company office where the department sits", "text",
         "Milano, Bologna, Roma, Napoli"),
        ("region", "office region", "Italian region of the company office", "text",
         "same vocabulary as customers.region"),
        ("cost_center", "cost center", "accounting cost center code", "text", "format: CC-NNN"),
        ("annual_budget", "annual budget", "operating budget assigned to the department for 2025, in EUR", "real", ""),
    ],
    "employees": [
        ("employee_id", "employee id", "unique identifier of the employee", "integer", ""),
        ("first_name", "first name", "first name of the employee (fictional)", "text", ""),
        ("last_name", "last name", "last name of the employee (fictional)", "text", ""),
        ("email", "email", "corporate email address", "text", "fictional domain nexora-health.example"),
        ("department_id", "department id", "department the employee works in", "integer", ""),
        ("manager_id", "manager id", "employee_id of the direct line manager", "integer",
         "NULL only for the CEO; not related to customers.account_owner_id"),
        ("job_title", "job title", "job title", "text", "titles include Junior, Senior, Lead, Head of"),
        ("job_level", "job level", "grade in the company career ladder", "integer",
         "1 = junior, 2 = professional, 3 = senior, 4 = lead, 5 = head of department, 6 = CEO"),
        ("birth_year", "birth year", "year of birth of the employee", "integer", "only the year is stored"),
        ("hire_date", "hire date", "date the employee joined the company", "date", "format: YYYY-MM-DD; from 2010"),
        ("salary", "salary", "current gross annual salary in EUR", "real", "only the current value is stored"),
        ("status", "status", f"employment status ({SNAP})", "text", "active, on_leave, terminated"),
    ],
    "products": [
        ("product_id", "product id", "unique identifier of the product", "integer", ""),
        ("sku", "sku", "stock keeping unit code", "text", "SW-NNN for software, HW-NNN for devices"),
        ("name", "product name", "commercial name of the product", "text", ""),
        ("product_type", "product type", "type of product", "text", "software (module) or device (connected hardware)"),
        ("category", "category", "product category", "text", ""),
        ("version", "version", "current version of the product", "text",
         "software: release number such as 5.4.2; device: hardware revision such as HW rev B. "
         "Device firmware is in device_deployments.firmware_version"),
        ("release_date", "release date", "release date of the current version", "date", "format: YYYY-MM-DD"),
        ("list_price", "list price", "list price per unit (software licence or device) in EUR, before discount",
         "real", "one-off amount"),
        ("monthly_fee", "monthly fee", "list subscription or service fee per unit per month in EUR", "real",
         "NULL when the product has no recurring fee"),
        ("status", "status", f"lifecycle status ({SNAP})", "text", "active, beta, discontinued"),
    ],
    "customers": [
        ("customer_id", "customer id", "unique identifier of the customer organisation", "integer", ""),
        ("name", "customer name", "name of the hospital, clinic, diagnostic center or laboratory (fictional)",
         "text", ""),
        ("customer_type", "customer type", "kind of organisation", "text", "hospital, clinic, diagnostic_center, lab"),
        ("ownership", "ownership", "public (national health service) or private organisation", "text",
         "public, private"),
        ("city", "city", "city where the customer is located", "text", ""),
        ("region", "region", "Italian region where the customer is located", "text",
         "same vocabulary as departments.region"),
        ("beds", "beds", "number of beds of the organisation", "integer",
         "NULL for diagnostic centers and laboratories"),
        ("account_owner_id", "account owner id", "sales employee currently responsible for the customer", "integer",
         "may differ from contracts.signed_by_id"),
        ("status", "status", f"customer status in the CRM ({SNAP})", "text",
         "active = has a contract that is active or signed; churned = only expired or terminated contracts; "
         "prospect = no contract yet"),
    ],
    "contracts": [
        ("contract_id", "contract id", "unique identifier of the contract", "integer", ""),
        ("contract_code", "contract code", "contract reference code", "text", "format: CT-2025-NNNN"),
        ("customer_id", "customer id", "customer that signed the contract", "integer", ""),
        ("product_id", "product id", "product covered by the contract (one product per contract)", "integer", ""),
        ("signed_by_id", "signed by", "sales employee who signed the contract", "integer",
         "may differ from the current account owner of the customer"),
        ("quantity", "quantity", "number of licences (software) or devices", "integer", ""),
        ("discount_pct", "discount", "discount on the list price, in percent", "real", ""),
        ("unit_price", "unit price", "discounted one-off price per unit, in EUR", "real",
         "list_price * (1 - discount_pct / 100)"),
        ("monthly_fee", "monthly fee", "recurring fee for the whole contract per month, in EUR, after discount",
         "real", "0 when the product has no recurring fee; products.monthly_fee is per unit"),
        ("total_value", "total value", "expected value of the whole contract over its term, in EUR, VAT excluded",
         "real", "quantity * unit_price + monthly_fee * term in months"),
        ("billing_frequency", "billing frequency", "how often the recurring fee is invoiced", "text",
         "monthly, quarterly, annual"),
        ("signed_date", "signed date", "date the contract was signed", "date", "format: YYYY-MM-DD"),
        ("start_date", "start date", "date the service starts", "date", "format: YYYY-MM-DD"),
        ("end_date", "end date", "planned end date of the contract term", "date",
         "format: YYYY-MM-DD; may be after 2025; not updated when a contract is terminated early"),
        ("status", "status", f"contract status ({SNAP})", "text",
         "signed = not started yet; active; expired; terminated = ended early"),
    ],
    "device_deployments": [
        ("deployment_id", "deployment id", "unique identifier of an installed device unit", "integer", ""),
        ("device_serial", "device serial", "serial number of the device unit", "text", ""),
        ("contract_id", "contract id", "contract under which the device was supplied", "integer", ""),
        ("installed_by_id", "installed by", "field service employee who installed the device", "integer", ""),
        ("install_date", "install date", "date the device was installed at the customer site", "date",
         "format: YYYY-MM-DD"),
        ("site_department", "site department", "ward or unit of the customer organisation where the device is used",
         "text", "a hospital ward, not a company department"),
        ("firmware_version", "firmware version", "firmware version installed on the unit", "text",
         "not the product version"),
        ("status", "status", f"status of the unit ({SNAP})", "text", "active, faulty, returned"),
    ],
    "invoices": [
        ("invoice_id", "invoice id", "unique identifier of the invoice", "integer", ""),
        ("invoice_number", "invoice number", "fiscal invoice number", "text", "format: FT-2025-NNNN"),
        ("contract_id", "contract id", "contract being invoiced", "integer", ""),
        ("invoice_type", "invoice type", "what is invoiced", "text",
         "one_off = licences or devices; recurring = monthly fee for one billing period"),
        ("issue_date", "issue date", "date the invoice was issued", "date", "format: YYYY-MM-DD"),
        ("due_date", "due date", "payment due date", "date", "format: YYYY-MM-DD; 30 days private, 60 days public"),
        ("paid_date", "paid date", "date the payment was received", "date", "format: YYYY-MM-DD; NULL if unpaid"),
        ("amount", "amount", "invoice amount in EUR, VAT excluded", "real", ""),
        ("vat_amount", "VAT amount", "VAT charged on the invoice in EUR (22%)", "real", "amount + vat_amount = gross total"),
        ("status", "status", f"payment status ({SNAP})", "text",
         "paid, pending (not yet due), overdue, cancelled"),
    ],
    "support_tickets": [
        ("ticket_id", "ticket id", "unique identifier of the support ticket", "integer", ""),
        ("customer_id", "customer id", "customer that opened the ticket", "integer", ""),
        ("product_id", "product id", "product the ticket is about", "integer", ""),
        ("deployment_id", "deployment id", "device unit concerned, when known", "integer",
         "NULL for software tickets and for device tickets not tied to one unit"),
        ("assigned_to_id", "assigned to", "employee handling the ticket", "integer", ""),
        ("opened_at", "opened at", "date and time the ticket was opened", "datetime", "format: YYYY-MM-DD HH:MM:SS"),
        ("closed_at", "closed at", "date and time the ticket was resolved or closed", "datetime",
         "format: YYYY-MM-DD HH:MM:SS; NULL while open"),
        ("priority", "priority", "priority of the ticket", "text", "low, medium, high, critical"),
        ("category", "category", "kind of request", "text",
         "bug, integration, training, feature_request, access_request, hardware_fault, installation, "
         "connectivity, firmware"),
        ("subject", "subject", "short subject line of the ticket", "text", ""),
        ("status", "status", f"ticket status ({SNAP})", "text",
         "open, in_progress, resolved (fix delivered, waiting for confirmation), closed"),
    ],
}

# --------------------------------------------------------------------------
# Reference data (all names are fictional)
# --------------------------------------------------------------------------

OFFICES = {"Milano": "Lombardia", "Bologna": "Emilia-Romagna", "Roma": "Lazio", "Napoli": "Campania"}

# (name, function, office_city, staff headcount excluding the head)
DEPARTMENTS = [
    ("Executive Office", "Executive", "Milano", 1),
    ("Platform Engineering", "Engineering", "Milano", 4),
    ("EHR Development", "Engineering", "Milano", 5),
    ("Imaging Software", "Engineering", "Milano", 3),
    ("Mobile Apps", "Engineering", "Roma", 2),
    ("Data & Analytics", "Engineering", "Milano", 3),
    ("Integration & Interoperability", "Engineering", "Roma", 3),
    ("Embedded Firmware", "Engineering", "Bologna", 3),
    ("Hardware Design", "Engineering", "Bologna", 3),
    ("QA & Testing", "Engineering", "Bologna", 3),
    ("DevOps & Cloud", "Engineering", "Milano", 2),
    ("Product Management", "Product", "Milano", 3),
    ("UX Design", "Product", "Milano", 2),
    ("Sales Nord-Ovest", "Sales", "Milano", 3),
    ("Sales Nord-Est", "Sales", "Bologna", 3),
    ("Sales Centro", "Sales", "Roma", 3),
    ("Sales Sud e Isole", "Sales", "Napoli", 3),
    ("Public Tenders", "Sales", "Roma", 2),
    ("Key Accounts", "Sales", "Milano", 2),
    ("Support Level 1", "Customer Support", "Napoli", 5),
    ("Support Level 2", "Customer Support", "Roma", 4),
    ("Customer Success", "Customer Support", "Milano", 3),
    ("Field Service Nord", "Field Service", "Bologna", 4),
    ("Field Service Centro-Sud", "Field Service", "Napoli", 4),
    ("Regulatory Affairs", "Regulatory & Quality", "Roma", 2),
    ("Quality Management", "Regulatory & Quality", "Bologna", 2),
    ("Information Security & Privacy", "Regulatory & Quality", "Milano", 2),
    ("Finance & Administration", "Corporate", "Milano", 3),
    ("Human Resources", "Corporate", "Milano", 2),
    ("Marketing & Communication", "Corporate", "Roma", 2),
]
ROLE = {
    "Platform Engineering": "Software Engineer", "EHR Development": "Software Engineer",
    "Imaging Software": "Software Engineer", "Mobile Apps": "Mobile Developer", "Data & Analytics": "Data Analyst",
    "Integration & Interoperability": "Integration Engineer", "Embedded Firmware": "Firmware Engineer",
    "Hardware Design": "Hardware Engineer", "QA & Testing": "QA Engineer", "DevOps & Cloud": "DevOps Engineer",
    "Product Management": "Product Manager", "UX Design": "UX Designer", "Support Level 1": "Support Specialist",
    "Support Level 2": "Support Engineer", "Customer Success": "Customer Success Manager",
    "Field Service Nord": "Field Technician", "Field Service Centro-Sud": "Field Technician",
    "Regulatory Affairs": "Regulatory Specialist", "Quality Management": "Quality Specialist",
    "Information Security & Privacy": "Security Analyst", "Finance & Administration": "Accountant",
    "Human Resources": "HR Specialist", "Marketing & Communication": "Marketing Specialist",
    "Executive Office": "Executive Assistant", "Sales Nord-Ovest": "Account Manager",
    "Sales Nord-Est": "Account Manager", "Sales Centro": "Account Manager", "Sales Sud e Isole": "Account Manager",
    "Public Tenders": "Tender Specialist", "Key Accounts": "Key Account Manager",
}
LEVEL_PREFIX = {1: "Junior ", 2: "", 3: "Senior ", 4: "Lead "}
BASE_SALARY = {1: 29000, 2: 37000, 3: 47000, 4: 57000, 5: 76000, 6: 165000}

FIRST_NAMES = ["Alessandro", "Andrea", "Matteo", "Lorenzo", "Davide", "Simone", "Federico", "Riccardo",
               "Stefano", "Paolo", "Giorgio", "Fabio", "Nicola", "Tommaso", "Emanuele", "Pietro",
               "Giulia", "Chiara", "Francesca", "Sara", "Elena", "Martina", "Valentina", "Silvia",
               "Laura", "Federica", "Alessia", "Irene", "Beatrice", "Camilla", "Noemi", "Elisa"]
LAST_NAMES = ["Bianchi", "Colombo", "Ferrari", "Galli", "Conti", "Moretti", "Fontana", "Rinaldi",
              "Barbieri", "Ricci", "Marchetti", "Villa", "Fabbri", "Bellini", "Testa", "Cattaneo",
              "Longo", "Gentile", "Martinelli", "Serra", "Pellegrini", "Mariani", "Ferri", "Sala",
              "De Luca", "Orlando", "Monti", "Gatti", "Basile", "D'Angelo", "Neri", "Riva"]

# (name, type, category, version, release_date, list_price, monthly_fee, status)
PRODUCTS = [
    ("Nexora Cartella Clinica Core", "software", "ehr", "5.4.2", "2025-03-10", 900, 35.0, "active"),
    ("Nexora Cartella Clinica Mobile", "software", "ehr", "2.1.0", "2025-05-05", 250, 12.0, "active"),
    ("Nexora Agenda", "software", "scheduling", "3.8.1", "2025-02-17", 300, 18.0, "active"),
    ("Nexora Agenda Self-Service", "software", "scheduling", "1.2.0", "2025-09-01", 180, 9.0, "beta"),
    ("Nexora PACS Viewer", "software", "imaging", "7.0.3", "2025-04-14", 1200, 45.0, "active"),
    ("Nexora RIS", "software", "imaging", "4.3.0", "2025-01-20", 700, 30.0, "active"),
    ("Nexora LIS", "software", "laboratory", "6.1.4", "2025-06-09", 800, 32.0, "active"),
    ("Nexora Farmacia", "software", "pharmacy", "2.9.0", "2025-03-24", 450, 22.0, "active"),
    ("Nexora Billing SSN", "software", "billing", "3.3.2", "2025-02-03", 500, 25.0, "active"),
    ("Nexora Analytics", "software", "analytics", "2.0.1", "2025-07-07", 600, 40.0, "active"),
    ("Nexora Dashboard Direzione", "software", "analytics", "1.4.0", "2025-05-19", 350, 20.0, "active"),
    ("Nexora FHIR Gateway", "software", "interoperability", "1.9.3", "2025-04-28", 1500, 60.0, "active"),
    ("Nexora HL7 Connector", "software", "interoperability", "4.6.0", "2025-01-13", 400, 15.0, "active"),
    ("Nexora Telemonitoraggio", "software", "telemonitoring", "3.0.0", "2025-06-23", 650, 28.0, "active"),
    ("Nexora Televisita", "software", "telemonitoring", "2.2.5", "2025-03-03", 400, 19.0, "active"),
    ("Nexora Sale Operatorie", "software", "surgery_planning", "1.7.2", "2025-08-25", 950, 38.0, "active"),
    ("Nexora Triage PS", "software", "emergency", "2.5.0", "2025-02-24", 1000, 42.0, "active"),
    ("Nexora Cold Chain", "software", "logistics", "1.1.0", "2025-04-07", 200, 10.0, "active"),
    ("Nexora Cartella Clinica Classic", "software", "ehr", "4.9.9", "2025-01-08", 700, 30.0, "discontinued"),
    ("Nexora Audit & Privacy", "software", "compliance", "1.3.1", "2025-10-06", 300, 14.0, "active"),
    ("NX-Monitor 300", "device", "vital_signs_monitor", "HW rev B", "2025-02-10", 3200, 15.0, "active"),
    ("NX-Monitor 500", "device", "vital_signs_monitor", "HW rev A", "2025-06-16", 4800, 20.0, "active"),
    ("NX-ECG 12", "device", "ecg", "HW rev C", "2025-03-17", 2900, 12.0, "active"),
    ("NX-Holter 24", "device", "ecg", "HW rev A", "2025-05-12", 1800, 8.0, "active"),
    ("NX-Spiro", "device", "spirometer", "HW rev B", "2025-01-27", 1500, 6.0, "active"),
    ("NX-Oxi Band", "device", "pulse_oximeter", "HW rev D", "2025-04-22", 220, 3.0, "active"),
    ("NX-Pressione Home", "device", "blood_pressure_monitor", "HW rev B", "2025-02-03", 180, None, "active"),
    ("NX-Bilancia Smart", "device", "smart_scale", "HW rev A", "2025-07-14", 150, None, "active"),
    ("NX-Gateway IoT", "device", "gateway", "HW rev C", "2025-01-15", 650, 5.0, "active"),
    ("NX-Gateway IoT Pro", "device", "gateway", "HW rev A", "2025-09-08", 1200, 9.0, "beta"),
    ("NX-Infuse 2", "device", "infusion_pump", "HW rev B", "2025-03-31", 5200, 18.0, "active"),
    ("NX-Temp Sensor", "device", "temperature_sensor", "HW rev E", "2025-02-24", 90, 1.5, "active"),
    ("NX-Bed Sensor", "device", "bed_sensor", "HW rev A", "2025-10-13", 750, 6.0, "beta"),
    ("NX-Glucose Link", "device", "glucometer", "HW rev B", "2025-05-26", 120, None, "active"),
    ("NX-Kiosk Accettazione", "device", "kiosk", "HW rev A", "2025-06-30", 6500, 25.0, "active"),
    ("NX-Monitor 200", "device", "vital_signs_monitor", "HW rev F", "2025-01-06", 2100, 10.0, "discontinued"),
]
# firmware versions per device category: older ones are found on units installed earlier in the year
FIRMWARE = ["3.2.0", "3.2.4", "3.3.1"]

CUSTOMER_CITIES = [("Milano", "Lombardia"), ("Bergamo", "Lombardia"), ("Brescia", "Lombardia"),
                   ("Torino", "Piemonte"), ("Novara", "Piemonte"), ("Verona", "Veneto"), ("Padova", "Veneto"),
                   ("Bologna", "Emilia-Romagna"), ("Modena", "Emilia-Romagna"), ("Parma", "Emilia-Romagna"),
                   ("Firenze", "Toscana"), ("Pisa", "Toscana"), ("Roma", "Lazio"), ("Latina", "Lazio"),
                   ("Napoli", "Campania"), ("Salerno", "Campania"), ("Bari", "Puglia"), ("Lecce", "Puglia"),
                   ("Palermo", "Sicilia"), ("Catania", "Sicilia")]
SALES_BY_REGION = {"Lombardia": "Sales Nord-Ovest", "Piemonte": "Sales Nord-Ovest",
                   "Veneto": "Sales Nord-Est", "Emilia-Romagna": "Sales Nord-Est",
                   "Toscana": "Sales Centro", "Lazio": "Sales Centro",
                   "Campania": "Sales Sud e Isole", "Puglia": "Sales Sud e Isole", "Sicilia": "Sales Sud e Isole"}
NAME_PREFIX = ["Fonte", "Colle", "Borgo", "Pian", "Sasso", "Riva", "Poggio", "Selva", "Lago", "Rocca"]
NAME_SUFFIX = ["luce", "sereno", "chiaro", "fiorito", "dolce", "quieto", "limpido", "sole", "aurora", "gentile"]
CUSTOMER_PREFIX = {"hospital": ["Ospedale", "Policlinico"], "clinic": ["Clinica", "Casa di Cura"],
                   "diagnostic_center": ["Centro Diagnostico"], "lab": ["Laboratorio Analisi"]}
ALLOWED_CATEGORIES = {
    "lab": {"laboratory", "analytics", "logistics", "temperature_sensor", "compliance", "billing", "gateway"},
    "diagnostic_center": {"imaging", "scheduling", "ecg", "spirometer", "billing", "kiosk", "analytics",
                          "compliance", "interoperability"},
}
WARDS = {"hospital": ["Cardiologia", "Pronto Soccorso", "Terapia Intensiva", "Medicina Interna", "Pneumologia",
                      "Chirurgia Generale", "Farmacia Ospedaliera"],
         "clinic": ["Ambulatorio", "Degenza", "Riabilitazione", "Cardiologia"],
         "diagnostic_center": ["Ambulatorio", "Accettazione", "Sala Diagnostica"],
         "lab": ["Laboratorio", "Magazzino Reagenti"]}

TICKET_SUBJECTS = {
    "bug": ["Report export fails with a timeout", "Calendar view does not refresh", "Error 500 when saving a form",
            "Wrong totals in the monthly report", "Search returns no results after the update"],
    "integration": ["HL7 messages rejected by the hospital information system", "FHIR endpoint returns 401",
                    "Duplicate records after the nightly import", "Interface queue stuck since this morning"],
    "training": ["Training session requested for new staff", "Question on user role configuration",
                 "How to configure a new report template"],
    "feature_request": ["Request: export to PDF", "Request: larger fonts on wall displays",
                        "Request: bulk user import from CSV"],
    "access_request": ["New user accounts needed", "Password reset for the site administrator",
                       "Single sign-on login fails for one ward"],
    "hardware_fault": ["Device does not power on", "Display flickering", "Battery drains too quickly",
                       "Sensor reports error E12", "Charging cradle not working"],
    "installation": ["Installation requested in the new wing", "Wall mount missing from the delivery",
                     "Devices to be moved to another ward"],
    "connectivity": ["Device not syncing with the gateway", "Wi-Fi connection drops at night",
                     "Gateway shows offline in the console"],
    "firmware": ["Firmware update stuck at 80%", "Firmware rollback requested", "Release notes for new firmware"],
}
SW_CATEGORIES = ["bug", "bug", "integration", "training", "feature_request", "access_request"]
HW_CATEGORIES = ["hardware_fault", "hardware_fault", "installation", "connectivity", "firmware", "training"]


def iso(d):
    return d.isoformat()


def rand_date(rng, lo, hi):
    return lo + timedelta(days=rng.randint(0, (hi - lo).days))


def add_months(d, months):
    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)).day
    return date(y, m, min(d.day, last))


def slug(s):
    return re.sub(r"[^a-z]", "", s.lower())


# --------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------

def generate(rng):
    # departments -----------------------------------------------------------
    departments = []
    for i, (name, func, city, _) in enumerate(DEPARTMENTS, start=1):
        staff = DEPARTMENTS[i - 1][3] + 1
        budget = round(staff * rng.uniform(55000, 90000) + rng.choice([0, 50000, 120000, 250000]), -3)
        departments.append((i, name, func, city, OFFICES[city], f"CC-{100 + i}", budget))
    dept_by_name = {d[1]: d for d in departments}

    # employees -------------------------------------------------------------
    employees = []
    used_emails = set()

    def person(dept_id, manager_id, title, level, hire_lo):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        base = f"{slug(first)}.{slug(last)}"
        email, n = f"{base}@{EMAIL_DOMAIN}", 2
        while email in used_emails:
            email, n = f"{base}{n}@{EMAIL_DOMAIN}", n + 1
        used_emails.add(email)
        hire = rand_date(rng, hire_lo, date(2025, 11, 3))
        oldest, youngest = 1962, min(2002, hire.year - 22)
        birth_year = rng.randint(oldest, youngest)
        salary = round(BASE_SALARY[level] * rng.uniform(0.92, 1.12), -2)
        return [len(employees) + 1, first, last, email, dept_id, manager_id, title, level, birth_year,
                iso(hire), salary, "active"]

    ceo = person(1, None, "Chief Executive Officer", 6, date(2010, 1, 1))
    ceo[9] = "2010-03-01"
    employees.append(ceo)
    heads = {1: 1}
    for d in departments[1:]:
        e = person(d[0], 1, f"Head of {d[1]}", 5, date(2010, 6, 1))
        employees.append(e)
        heads[d[0]] = e[0]
    for d, spec in zip(departments, DEPARTMENTS):
        for _ in range(spec[3]):
            level = rng.choices([1, 2, 3, 4], weights=[2, 4, 3, 1])[0]
            title = LEVEL_PREFIX[level] + ROLE[d[1]]
            employees.append(person(d[0], heads[d[0]], title, level, date(2012, 1, 1)))
    staff_ids = [e[0] for e in employees if e[7] <= 4]
    for eid in rng.sample(staff_ids, 4):
        employees[eid - 1][11] = "on_leave"
    for eid in rng.sample([x for x in staff_ids if employees[x - 1][11] == "active"], 5):
        employees[eid - 1][11] = "terminated"
    for e in employees:
        if e[7] >= 5:
            e[8] = min(e[8], 1986)  # heads of department and the CEO are at least 39
    employees = [tuple(e) for e in employees]

    def members_of(dept_names, active_only=True):
        ids = {dept_by_name[n][0] for n in dept_names}
        return [e for e in employees if e[4] in ids and (e[11] == "active" or not active_only)]

    # products --------------------------------------------------------------
    products = []
    sw = hw = 0
    for i, (name, ptype, cat, ver, rel, price, fee, status) in enumerate(PRODUCTS, start=1):
        if ptype == "software":
            sw += 1
            sku = f"SW-{100 + sw}"
        else:
            hw += 1
            sku = f"HW-{200 + hw}"
        products.append((i, sku, name, ptype, cat, ver, rel, float(price), fee, status))

    # customers -------------------------------------------------------------
    names = [p + s for p in NAME_PREFIX for s in NAME_SUFFIX]
    rng.shuffle(names)
    customers = []
    for i in range(1, 61):
        ctype = rng.choices(["hospital", "clinic", "diagnostic_center", "lab"], weights=[15, 25, 12, 8])[0]
        public_share = {"hospital": 0.8, "clinic": 0.1, "diagnostic_center": 0.2, "lab": 0.3}[ctype]
        ownership = "public" if rng.random() < public_share else "private"
        city, region = rng.choice(CUSTOMER_CITIES)
        beds = {"hospital": rng.randint(15, 90) * 10, "clinic": rng.randint(2, 14) * 10}.get(ctype)
        if ctype == "hospital" and rng.random() < 0.35:
            sales_dept = "Public Tenders" if ownership == "public" else "Key Accounts"
        else:
            sales_dept = SALES_BY_REGION[region]
        owner = rng.choice([e for e in members_of([sales_dept]) if e[7] <= 4] or members_of([sales_dept]))
        customers.append([i, f"{rng.choice(CUSTOMER_PREFIX[ctype])} {names[i - 1]}", ctype, ownership,
                          city, region, beds, owner[0], None])
    sales_people = members_of([d[1] for d in departments if d[2] == "Sales"], active_only=False)

    # contracts -------------------------------------------------------------
    prospects = set(rng.sample(range(1, 61), 7))
    buyers = [c for c in customers if c[0] not in prospects]
    contracts = []
    while len(contracts) < 105:
        c = rng.choice(buyers)
        allowed = ALLOWED_CATEGORIES.get(c[2])
        pool = [p for p in products if (allowed is None or p[4] in allowed)
                and (p[9] != "discontinued" or rng.random() < 0.3)]
        p = rng.choice(pool)
        if p[3] == "software":
            if p[4] == "interoperability":
                qty = rng.randint(1, 4)
            else:
                qty = rng.randint(20, 150) if c[2] == "hospital" else rng.randint(3, 40)
        else:
            qty = rng.choice([1, 1, 2, 2, 3, 4, 5, 6])
        discount = rng.choice([0, 5, 10, 10, 15, 15, 20, 25]) + (5 if c[3] == "public" else 0)
        unit_price = round(p[7] * (1 - discount / 100), 2)
        monthly = round(qty * (p[8] or 0) * (1 - discount / 100), 2)
        term = rng.choice([6, 6, 9, 12, 12, 24, 36])
        signed = rand_date(rng, date(2025, 1, 7), date(2025, 11, 28))
        start = min(signed + timedelta(days=rng.randint(1, 40)), date(2025, 12, 31))
        end = add_months(start, term) - timedelta(days=1)
        signer = c[7] if rng.random() < 0.7 else rng.choice(sales_people)[0]
        if start > SNAPSHOT:
            status = "signed"
        elif end < SNAPSHOT:
            status = "expired"
        else:
            status = "active"
        billing = rng.choices(["monthly", "quarterly", "annual"], weights=[10, 35, 55])[0]
        total = round(qty * unit_price + monthly * term, 2)
        contracts.append([len(contracts) + 1, f"CT-2025-{len(contracts) + 1:04d}", c[0], p[0], signer, qty,
                          float(discount), unit_price, monthly, total, billing, signed, start, end, status,
                          term])
    contracts.sort(key=lambda k: (k[11], k[2]))
    for i, k in enumerate(contracts, start=1):
        k[0], k[1] = i, f"CT-2025-{i:04d}"
    active_ids = [k[0] for k in contracts if k[14] == "active"]
    for cid in rng.sample(active_ids, 8):
        contracts[cid - 1][14] = "terminated"
    # terminations happened sometime after the start; stop billing at a hidden date
    stop_billing = {k[0]: (rand_date(rng, k[12], SNAPSHOT) if k[14] == "terminated" else k[13]) for k in contracts}

    for c in customers:
        st = [k[14] for k in contracts if k[2] == c[0]]
        c[8] = "prospect" if not st else ("active" if {"active", "signed"} & set(st) else "churned")
    customers = [tuple(c) for c in customers]
    cust = {c[0]: c for c in customers}
    prod = {p[0]: p for p in products}

    # device deployments ----------------------------------------------------
    deployments = []
    tech_north = members_of(["Field Service Nord"])
    tech_south = members_of(["Field Service Centro-Sud"])
    north = {"Lombardia", "Piemonte", "Veneto", "Emilia-Romagna"}
    for k in contracts:
        p, c = prod[k[3]], cust[k[2]]
        if p[3] != "device" or k[12] > SNAPSHOT:
            continue
        for _ in range(k[5]):
            inst = k[12] + timedelta(days=rng.randint(0, 21))
            if inst > SNAPSHOT:
                continue
            tech = rng.choice(tech_north if c[5] in north else tech_south)
            fw = FIRMWARE[0] if inst < date(2025, 4, 1) else FIRMWARE[1] if inst < date(2025, 9, 1) else FIRMWARE[2]
            if rng.random() < 0.15:
                fw = FIRMWARE[min(FIRMWARE.index(fw) + 1, 2)]  # updated in the field
            if k[14] in ("expired", "terminated"):
                status = "returned"
            else:
                status = "faulty" if rng.random() < 0.08 else "active"
            deployments.append([None, None, k[0], tech[0], inst, rng.choice(WARDS[c[2]]), fw, status])
    deployments.sort(key=lambda d: (d[4], d[2]))
    for i, d in enumerate(deployments, start=1):
        d[0] = i
        d[1] = f"NX{prod[contracts[d[2] - 1][3]][0]:02d}-{24000 + i * 7:05d}"
    deploy_by_contract = {}
    for d in deployments:
        deploy_by_contract.setdefault(d[2], []).append(d)

    # invoices --------------------------------------------------------------
    invoices = []
    period = {"monthly": 1, "quarterly": 3, "annual": 12}
    for k in contracts:
        c = cust[k[2]]
        terms = 60 if c[3] == "public" else 30
        last_issue = date(2025, 12, 31) - timedelta(days=terms)

        def add(kind, issue, amount):
            if issue > last_issue or issue > SNAPSHOT:
                return
            invoices.append([None, None, k[0], kind, issue, issue + timedelta(days=terms), amount, c[3]])

        add("one_off", k[12], round(k[5] * k[7], 2))
        if k[8] > 0:
            n, issue, elapsed = period[k[10]], k[12], 0
            while issue <= stop_billing[k[0]]:
                months = min(n, k[15] - elapsed)  # last period may be shorter than the billing period
                add("recurring", issue, round(k[8] * months, 2))
                issue, elapsed = add_months(issue, n), elapsed + n
    invoices.sort(key=lambda v: (v[4], v[2], v[3]))
    rows = []
    for i, (_, _, cid, kind, issue, due, amount, ownership) in enumerate(invoices, start=1):
        pay_prob = 0.78 if ownership == "public" else 0.9
        if rng.random() < pay_prob:
            on_time = rng.random() < 0.65
            paid = issue + timedelta(days=rng.randint(5, (due - issue).days)) if on_time \
                else due + timedelta(days=rng.randint(1, 45))
        else:
            paid = None
        if paid is not None and paid > SNAPSHOT:
            paid = None
        status = "paid" if paid else ("overdue" if due < SNAPSHOT else "pending")
        rows.append([i, f"FT-2025-{i:04d}", cid, kind, iso(issue), iso(due), iso(paid) if paid else None,
                     amount, round(amount * 0.22, 2), status])
    for r in rng.sample([r for r in rows if r[9] != "paid"], 4):
        r[9] = "cancelled"
    invoices = [tuple(r) for r in rows]

    # support tickets -------------------------------------------------------
    tickets = []
    started = [k for k in contracts if k[12] <= SNAPSHOT - timedelta(days=3)]
    support = members_of(["Support Level 1", "Support Level 2"])
    success = members_of(["Customer Success"])
    resolve_hours = {"critical": (2, 30), "high": (4, 96), "medium": (8, 240), "low": (24, 480)}
    while len(tickets) < 200:
        k = rng.choice(started)
        p, c = prod[k[3]], cust[k[2]]
        hi = min(stop_billing[k[0]], SNAPSHOT - timedelta(days=1))
        day = rand_date(rng, k[12], hi)
        opened = datetime(day.year, day.month, day.day, rng.randint(7, 19), rng.randint(0, 59), rng.randint(0, 59))
        category = rng.choice(SW_CATEGORIES if p[3] == "software" else HW_CATEGORIES)
        priority = rng.choices(["low", "medium", "high", "critical"], weights=[3, 5, 3, 1])[0]
        if category == "training":
            assignee = rng.choice(success)
        elif category in ("hardware_fault", "installation"):
            assignee = rng.choice(tech_north if c[5] in north else tech_south)
        else:
            assignee = rng.choice(support)
        deployment = None
        if p[3] == "device":
            units = [d for d in deploy_by_contract.get(k[0], []) if d[4] <= day]
            if units and category != "installation" and rng.random() < 0.8:
                deployment = rng.choice(units)[0]
        lo, hi_h = resolve_hours[priority]
        closed = opened + timedelta(hours=rng.uniform(lo, hi_h))
        closed = closed.replace(microsecond=0)
        if closed.date() >= SNAPSHOT:
            closed, status = None, rng.choice(["open", "in_progress"])
        else:
            status = "closed" if (SNAPSHOT - closed.date()).days > 10 or rng.random() < 0.5 else "resolved"
        tickets.append([None, c[0], p[0], deployment, assignee[0], opened, closed, priority, category,
                        rng.choice(TICKET_SUBJECTS[category]), status])
    tickets.sort(key=lambda t: (t[5], t[1]))
    fmt = "%Y-%m-%d %H:%M:%S"
    tickets = [(i, t[1], t[2], t[3], t[4], t[5].strftime(fmt), t[6].strftime(fmt) if t[6] else None) + tuple(t[7:])
               for i, t in enumerate(tickets, start=1)]

    contracts = [tuple(k[:11]) + (iso(k[11]), iso(k[12]), iso(k[13]), k[14]) for k in contracts]
    deployments = [tuple(d[:4]) + (iso(d[4]),) + tuple(d[5:]) for d in deployments]
    data = dict(zip(TABLES, [departments, employees, products, customers, contracts, deployments, invoices,
                             tickets]))
    for t, rows in data.items():
        assert 30 <= len(rows) <= 300, f"{t}: {len(rows)} rows, outside 30-300"
    return data


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------

def write_zip(path, entries):
    """entries: list of (arcname, bytes). Fixed timestamps keep the archive reproducible."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)


def csv_bytes(header, rows):
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else v for v in r])
    return buf.getvalue().encode("utf-8")


def build():
    data = generate(random.Random(SEED))

    # clean rebuild of this database's files only
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)
    for f in EXPORT_FILES:
        f.unlink(missing_ok=True)
    DESC_DIR.mkdir(parents=True)
    EXPORT_DIR.mkdir(exist_ok=True)

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    for ddl in SCHEMA:
        con.execute(ddl)
    for t in TABLES:
        rows = data[t]
        con.executemany(f"INSERT INTO {t} VALUES ({','.join('?' * len(rows[0]))})", rows)
    con.commit()
    con.execute("VACUUM")
    con.close()

    header = ["original_column_name", "column_name", "column_description", "data_format", "value_description"]
    for t in TABLES:
        (DESC_DIR / f"{t}.csv").write_bytes(csv_bytes(header, DESCRIPTIONS[t]))

    con = sqlite3.connect(DB_PATH)
    # SQL dump: iterdump() emits tables alphabetically; regroup parent-first so it loads with FKs on
    per_table = {t: [] for t in TABLES}
    for stmt in con.iterdump():
        m = re.match(r'(?:CREATE TABLE "?|INSERT INTO ")(\w+)', stmt)
        if m and m.group(1) in per_table:
            per_table[m.group(1)].append(stmt)
        elif stmt not in ("BEGIN TRANSACTION;", "COMMIT;"):
            raise RuntimeError(f"unexpected dump statement: {stmt[:60]}")
    dump = ["BEGIN TRANSACTION;"] + [s for t in TABLES for s in per_table[t]] + ["COMMIT;"]
    (EXPORT_DIR / f"{DB_ID}.sql").write_text("\n".join(dump) + "\n", encoding="utf-8")
    tables = {}
    for t in TABLES:
        cur = con.execute(f"SELECT * FROM {t} ORDER BY rowid")
        tables[t] = ([d[0] for d in cur.description], cur.fetchall())
    con.close()
    write_zip(EXPORT_DIR / f"{DB_ID}_csv.zip", [(f"{t}.csv", csv_bytes(*tables[t])) for t in TABLES])
    entries = [(f"{DB_ID}.sqlite", DB_PATH.read_bytes())]
    entries += [(f"database_description/{t}.csv", (DESC_DIR / f"{t}.csv").read_bytes()) for t in TABLES]
    write_zip(EXPORT_DIR / f"{DB_ID}.zip", entries)
    write_xlsx(EXPORT_DIR / f"{DB_ID}.xlsx", tables)


def write_xlsx(path, tables):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        print("WARNING: openpyxl not available, xlsx skipped. "
              "Run with: uv run --no-project --with openpyxl python make_healthtech_toy.py", file=sys.stderr)
        return
    wb = Workbook()
    wb.remove(wb.active)
    for t in TABLES:
        cols, rows = tables[t]
        ws = wb.create_sheet(t)
        ws.append(cols)
        for c in ws[1]:
            c.font = Font(bold=True)
        for r in rows:
            ws.append(list(r))
        ws.freeze_panes = "A2"
        for i, col in enumerate(cols, start=1):
            width = max(len(str(col)), *(len(str(r[i - 1])) for r in rows if r[i - 1] is not None))
            ws.column_dimensions[ws.cell(1, i).column_letter].width = min(width + 2, 45)
    fixed = datetime(*FIXED_ZIP_TIME)
    wb.properties.created = fixed
    wb.properties.modified = fixed
    wb.properties.creator = "make_healthtech_toy.py"
    buf = io.BytesIO()
    wb.save(buf)
    stamp = fixed.strftime("%Y-%m-%dT%H:%M:%SZ").encode()
    entries = []
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as src:
        for n in src.namelist():
            data = src.read(n)
            if n == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)",
                              rb"\g<1>" + stamp + rb"\g<2>", data)
            entries.append((n, data))
    write_zip(path, entries)


# --------------------------------------------------------------------------
# Verification (fresh read-only connection on the final file)
# --------------------------------------------------------------------------

def verify():
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK   " if cond else "  FAIL ") + msg)

    def one(sql):
        return con.execute(sql).fetchone()[0]

    print(f"Verifying {DB_PATH}")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    check(one("PRAGMA integrity_check") == "ok", "PRAGMA integrity_check = ok")
    fkc = con.execute("PRAGMA foreign_key_check").fetchall()
    check(fkc == [], f"PRAGMA foreign_key_check returned {len(fkc)} rows")

    counts = {}
    for t in TABLES:
        counts[t] = one(f"SELECT COUNT(*) FROM {t}")
        check(30 <= counts[t] <= 300, f"{t}: {counts[t]} rows")
        for fk in con.execute(f"PRAGMA foreign_key_list({t})"):
            ref, frm, to = fk[2], fk[3], fk[4]
            orphans = one(f"SELECT COUNT(*) FROM {t} c LEFT JOIN {ref} p ON c.{frm} = p.{to} "
                          f"WHERE c.{frm} IS NOT NULL AND p.{to} IS NULL")
            check(orphans == 0, f"FK {t}.{frm} -> {ref}.{to}: {orphans} orphans")
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        with open(DESC_DIR / f"{t}.csv", newline="", encoding="utf-8") as f:
            desc = list(csv.reader(f))
        check(desc[0] == ["original_column_name", "column_name", "column_description", "data_format",
                          "value_description"] and [r[0] for r in desc[1:]] == cols,
              f"database_description/{t}.csv matches table_info ({len(cols)} columns)")

    # dates: every event date is in 2025; two documented exceptions
    in_2025 = [("products", "release_date"), ("contracts", "signed_date"), ("contracts", "start_date"),
               ("device_deployments", "install_date"), ("invoices", "issue_date"), ("invoices", "due_date"),
               ("invoices", "paid_date"), ("support_tickets", "opened_at"), ("support_tickets", "closed_at")]
    bad = sum(one(f"SELECT COUNT(*) FROM {t} WHERE {c} IS NOT NULL AND {c} NOT LIKE '2025-%'") for t, c in in_2025)
    check(bad == 0, f"all event dates are in 2025 ({bad} outside)")
    check(one("SELECT COUNT(*) FROM employees WHERE hire_date NOT BETWEEN '2010-01-01' AND '2025-12-31'") == 0,
          "exception: employees.hire_date spans " + " to ".join(
              con.execute("SELECT MIN(hire_date), MAX(hire_date) FROM employees").fetchone()))
    check(one("SELECT COUNT(*) FROM contracts WHERE end_date < '2025-01-01' OR end_date > '2028-12-31'") == 0,
          "exception: contracts.end_date spans " + " to ".join(
              con.execute("SELECT MIN(end_date), MAX(end_date) FROM contracts").fetchone()))
    check(one("SELECT COUNT(*) FROM contracts WHERE NOT (signed_date < start_date AND start_date < end_date)") == 0,
          "signed_date < start_date < end_date for every contract")
    check(one("SELECT COUNT(*) FROM invoices i JOIN contracts k USING(contract_id) "
              "WHERE i.issue_date < k.start_date OR i.due_date <= i.issue_date "
              "OR (i.paid_date IS NOT NULL AND i.paid_date < i.issue_date)") == 0,
          "invoice dates ordered (start <= issue < due, paid >= issue)")
    check(one("SELECT COUNT(*) FROM device_deployments d JOIN contracts k USING(contract_id) "
              "JOIN products p USING(product_id) WHERE d.install_date < k.start_date OR p.product_type <> 'device'")
          == 0, "deployments only for device contracts, installed after start_date")
    check(one("SELECT COUNT(*) FROM support_tickets WHERE closed_at IS NOT NULL AND closed_at <= opened_at") == 0,
          "closed_at > opened_at for every closed ticket")
    check(one("SELECT COUNT(*) FROM support_tickets WHERE (closed_at IS NULL) <> (status IN ('open','in_progress'))")
          == 0, "closed_at NULL exactly for open / in_progress tickets")
    check(one("SELECT COUNT(*) FROM support_tickets t JOIN device_deployments d USING(deployment_id) "
              "JOIN contracts k ON k.contract_id = d.contract_id "
              "WHERE k.customer_id <> t.customer_id OR k.product_id <> t.product_id") == 0,
          "ticket deployment belongs to the same customer and product")
    reached = one("WITH RECURSIVE tree(id) AS (SELECT employee_id FROM employees WHERE manager_id IS NULL "
                  "UNION ALL SELECT e.employee_id FROM employees e JOIN tree ON e.manager_id = tree.id) "
                  "SELECT COUNT(*) FROM tree")
    check(one("SELECT COUNT(*) FROM employees WHERE manager_id IS NULL") == 1 and reached == counts["employees"],
          f"one root (CEO); recursive CTE from the root reaches {reached} of {counts['employees']} employees")
    check(one("SELECT COUNT(*) FROM (SELECT k.contract_id FROM contracts k JOIN invoices i USING(contract_id) "
              "WHERE i.status <> 'cancelled' GROUP BY 1 HAVING SUM(i.amount) > MAX(k.total_value) + 0.05)") == 0,
          "invoiced amount per contract never exceeds total_value")
    check(one("SELECT COUNT(*) FROM employees WHERE manager_id >= employee_id") == 0,
          "every manager has a lower employee_id than the report")

    # no patient / personal health wording anywhere
    hits = 0
    for t in TABLES:
        for col, typ in [(r[1], r[2]) for r in con.execute(f"PRAGMA table_info({t})")]:
            if typ == "TEXT":
                hits += one(f"SELECT COUNT(*) FROM {t} WHERE lower({col}) LIKE '%patient%' "
                            f"OR lower({col}) LIKE '%pazient%'")
    check(hits == 0, f"no 'patient'/'paziente' wording in any text column ({hits} hits)")

    # hooks disagree in the data (informational)
    print("  ..   hook stats:")
    stats = {
        "contracts with discount > 0": "SELECT COUNT(*) FROM contracts WHERE discount_pct > 0",
        "contracts signed_by <> current account owner":
            "SELECT COUNT(*) FROM contracts k JOIN customers c USING(customer_id) "
            "WHERE k.signed_by_id <> c.account_owner_id",
        "customers whose owner's office region <> customer region":
            "SELECT COUNT(*) FROM customers c JOIN employees e ON e.employee_id = c.account_owner_id "
            "JOIN departments d ON d.department_id = e.department_id WHERE d.region <> c.region",
        "invoices paid after due_date": "SELECT COUNT(*) FROM invoices WHERE paid_date > due_date",
        "invoices unpaid (pending/overdue/cancelled)": "SELECT COUNT(*) FROM invoices WHERE paid_date IS NULL",
        "customers with status 'active'": "SELECT COUNT(*) FROM customers WHERE status = 'active'",
        "customers with a contract active at the snapshot (by dates)":
            "SELECT COUNT(DISTINCT customer_id) FROM contracts "
            "WHERE start_date <= '2025-12-15' AND end_date >= '2025-12-15'",
        "customers with a ticket in the last 3 months":
            "SELECT COUNT(DISTINCT customer_id) FROM support_tickets WHERE opened_at >= '2025-09-15'",
        "customers active by contract status but no ticket in last 3 months":
            "SELECT COUNT(*) FROM customers WHERE status = 'active' AND customer_id NOT IN "
            "(SELECT customer_id FROM support_tickets WHERE opened_at >= '2025-09-15')",
        "employees with 'Senior' in title": "SELECT COUNT(*) FROM employees WHERE job_title LIKE '%Senior%'",
        "employees with job_level >= 3": "SELECT COUNT(*) FROM employees WHERE job_level >= 3",
        "employees hired before 2018": "SELECT COUNT(*) FROM employees WHERE hire_date < '2018-01-01'",
        "employees born before 1980": "SELECT COUNT(*) FROM employees WHERE birth_year < 1980",
        "level>=3 employees hired 2022 or later":
            "SELECT COUNT(*) FROM employees WHERE job_level >= 3 AND hire_date >= '2022-01-01'",
        "contracts without any invoice (start too late for a 2025 due date)":
            "SELECT COUNT(*) FROM contracts WHERE contract_id NOT IN (SELECT contract_id FROM invoices)",
        "tickets on device units (deployment_id not NULL)":
            "SELECT COUNT(*) FROM support_tickets WHERE deployment_id IS NOT NULL",
    }
    for label, sql in stats.items():
        print(f"         {label}: {one(sql)}")
    for t, c in [("contracts", "status"), ("invoices", "status"), ("customers", "status"),
                 ("support_tickets", "status"), ("device_deployments", "status"), ("employees", "status")]:
        vals = ", ".join(f"{v}={n}" for v, n in con.execute(f"SELECT {c}, COUNT(*) FROM {t} GROUP BY 1 ORDER BY 1"))
        print(f"         {t}.{c}: {vals}")
    con.close()

    size = DB_PATH.stat().st_size
    check(size < 1_000_000, f"sqlite size {size} bytes < 1 MB")

    # exports
    mem = sqlite3.connect(":memory:")
    mem.execute("PRAGMA foreign_keys = ON")
    mem.executescript((EXPORT_DIR / f"{DB_ID}.sql").read_text(encoding="utf-8"))
    check(all(mem.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == counts[t] for t in TABLES),
          f"{DB_ID}.sql reloads with FKs on and identical row counts")
    check(mem.execute("PRAGMA foreign_key_check").fetchall() == [], "reloaded dump passes foreign_key_check")
    mem.close()
    with zipfile.ZipFile(EXPORT_DIR / f"{DB_ID}_csv.zip") as z:
        names = z.namelist()
        same = all(len(list(csv.reader(io.StringIO(z.read(f"{t}.csv").decode())))) == counts[t] + 1 for t in TABLES)
        check(names == [f"{t}.csv" for t in TABLES] and same, f"{DB_ID}_csv.zip: {names}")
    with zipfile.ZipFile(EXPORT_DIR / f"{DB_ID}.zip") as z:
        print(f"  ..   {DB_ID}.zip: {z.namelist()}")
    xlsx = EXPORT_DIR / f"{DB_ID}.xlsx"
    if xlsx.exists():
        try:
            from openpyxl import load_workbook
            wb = load_workbook(xlsx, read_only=True)
            check(wb.sheetnames == TABLES and all(wb[t].max_row == counts[t] + 1 for t in TABLES),
                  f"{DB_ID}.xlsx sheets {wb.sheetnames} with matching row counts")
            wb.close()
        except ImportError:
            print("  ..   openpyxl not available, xlsx not re-read")
    else:
        check(False, f"{DB_ID}.xlsx missing")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    build()
    sys.exit(0 if verify() else 1)
