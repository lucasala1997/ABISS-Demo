#!/usr/bin/env python3
"""Build the `manufacturing_toy` demo database for the ABISS live demo (ICDE 2027).

The manufacturing / supply-chain side of the same fictional Italian health-tech company ("Nexora") that
`make_healthtech_toy.py` describes: suppliers, components, bill of materials, purchase orders, production batches,
quality checks and warehouse stock. The finished devices carry the SAME sku and name as the 16 devices of
`healthtech_toy.products` (read from its sqlite, which must exist), but there is no foreign key between the two
databases. No patient or health data, no real company or person names.

Deterministic (fixed seed, no clock reads). Run (after make_healthtech_toy.py):

    uv run --no-project --with openpyxl python toy_db/make_manufacturing_toy.py

Outputs, relative to this file (only these files are deleted and rewritten; every other export is left alone):
    manufacturing_toy/manufacturing_toy.sqlite
    manufacturing_toy/database_description/<table>.csv   (BIRD format)
    exports/manufacturing_toy.sql, manufacturing_toy_csv.zip, manufacturing_toy.xlsx, manufacturing_toy.zip
    exports/nexora.zip   (the video upload: healthtech.sqlite + manufacturing.sqlite, copies of the two toy databases)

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
DB_ID = "manufacturing_toy"
HERE = Path(__file__).resolve().parent
DB_DIR = HERE / DB_ID
DB_PATH = DB_DIR / f"{DB_ID}.sqlite"
DESC_DIR = DB_DIR / "database_description"
EXPORT_DIR = HERE / "exports"
HEALTH_PATH = HERE / "healthtech_toy" / "healthtech_toy.sqlite"
NEXORA_ZIP = EXPORT_DIR / "nexora.zip"
EXPORT_FILES = [EXPORT_DIR / f"{DB_ID}{suffix}" for suffix in (".sql", "_csv.zip", ".xlsx", ".zip")] + [NEXORA_ZIP]
FIXED_ZIP_TIME = (2025, 12, 31, 12, 0, 0)
SNAPSHOT = date(2025, 12, 15)
YEAR_END = date(2025, 12, 31)

SCHEMA = [
    """CREATE TABLE suppliers (
    supplier_id         INTEGER PRIMARY KEY,
    name                TEXT    NOT NULL UNIQUE,
    country             TEXT    NOT NULL,
    city                TEXT    NOT NULL,
    supplier_type       TEXT    NOT NULL,
    main_category       TEXT    NOT NULL,
    payment_terms_days  INTEGER NOT NULL,
    quality_rating      REAL    NOT NULL,
    qualified_since     TEXT    NOT NULL,
    status              TEXT    NOT NULL
)""",
    """CREATE TABLE components (
    component_id           INTEGER PRIMARY KEY,
    part_number            TEXT    NOT NULL UNIQUE,
    name                   TEXT    NOT NULL,
    category               TEXT    NOT NULL,
    unit_of_measure        TEXT    NOT NULL,
    standard_cost          REAL    NOT NULL,
    last_purchase_price    REAL,
    preferred_supplier_id  INTEGER NOT NULL,
    lead_time_days         INTEGER NOT NULL,
    min_order_quantity     INTEGER NOT NULL,
    status                 TEXT    NOT NULL,
    FOREIGN KEY (preferred_supplier_id) REFERENCES suppliers(supplier_id)
)""",
    """CREATE TABLE bill_of_materials (
    bom_id            INTEGER PRIMARY KEY,
    product_sku       TEXT    NOT NULL,
    product_name      TEXT    NOT NULL,
    component_id      INTEGER NOT NULL,
    quantity_per_unit REAL    NOT NULL,
    revision          TEXT    NOT NULL,
    status            TEXT    NOT NULL,
    FOREIGN KEY (component_id) REFERENCES components(component_id)
)""",
    """CREATE TABLE purchase_orders (
    purchase_order_id  INTEGER PRIMARY KEY,
    po_number          TEXT    NOT NULL UNIQUE,
    supplier_id        INTEGER NOT NULL,
    component_id       INTEGER NOT NULL,
    order_date         TEXT    NOT NULL,
    expected_date      TEXT    NOT NULL,
    received_date      TEXT,
    quantity_ordered   INTEGER NOT NULL,
    quantity_received  INTEGER NOT NULL,
    unit_price         REAL    NOT NULL,
    total_amount       REAL    NOT NULL,
    status             TEXT    NOT NULL,
    FOREIGN KEY (supplier_id)  REFERENCES suppliers(supplier_id),
    FOREIGN KEY (component_id) REFERENCES components(component_id)
)""",
    """CREATE TABLE production_batches (
    batch_id           INTEGER PRIMARY KEY,
    batch_code         TEXT    NOT NULL UNIQUE,
    product_sku        TEXT    NOT NULL,
    product_name       TEXT    NOT NULL,
    production_line    TEXT    NOT NULL,
    start_date         TEXT    NOT NULL,
    expected_end_date  TEXT    NOT NULL,
    end_date           TEXT,
    units_planned      INTEGER NOT NULL,
    units_produced     INTEGER,
    units_scrapped     INTEGER,
    status             TEXT    NOT NULL
)""",
    """CREATE TABLE quality_checks (
    check_id           INTEGER PRIMARY KEY,
    batch_id           INTEGER,
    purchase_order_id  INTEGER,
    check_type         TEXT    NOT NULL,
    check_date         TEXT    NOT NULL,
    units_sampled      INTEGER NOT NULL,
    units_failed       INTEGER NOT NULL,
    result             TEXT    NOT NULL,
    inspector_code     TEXT    NOT NULL,
    FOREIGN KEY (batch_id)          REFERENCES production_batches(batch_id),
    FOREIGN KEY (purchase_order_id) REFERENCES purchase_orders(purchase_order_id)
)""",
    """CREATE TABLE warehouse_stock (
    stock_id            INTEGER PRIMARY KEY,
    component_id        INTEGER NOT NULL,
    warehouse           TEXT    NOT NULL,
    quantity_on_hand    INTEGER NOT NULL,
    quantity_reserved   INTEGER NOT NULL,
    reorder_level       INTEGER NOT NULL,
    last_movement_date  TEXT    NOT NULL,
    status              TEXT    NOT NULL,
    FOREIGN KEY (component_id) REFERENCES components(component_id)
)""",
]
TABLES = ["suppliers", "components", "bill_of_materials", "purchase_orders", "production_batches",
          "quality_checks", "warehouse_stock"]

SNAP = "status at the snapshot date 2025-12-15"
DESCRIPTIONS = {
    "suppliers": [
        ("supplier_id", "supplier id", "unique identifier of the supplier", "integer", ""),
        ("name", "supplier name", "name of the supplier company (fictional)", "text", ""),
        ("country", "country", "country of the supplier head office", "text", ""),
        ("city", "city", "city of the supplier head office", "text", ""),
        ("supplier_type", "supplier type", "kind of supplier", "text", "manufacturer, distributor, contract_manufacturer"),
        ("main_category", "main category", "component category the supplier mainly provides", "text",
         "same vocabulary as components.category, or multi_category for distributors"),
        ("payment_terms_days", "payment terms", "days allowed to pay the supplier after delivery", "integer", ""),
        ("quality_rating", "quality rating", "rating from 1 to 5 assigned by procurement", "real",
         "a single judgement, not computed from quality_checks"),
        ("qualified_since", "qualified since", "date the supplier was approved", "date", "format: YYYY-MM-DD; from 2015"),
        ("status", "status", f"supplier status ({SNAP})", "text", "approved, probation, blocked"),
    ],
    "components": [
        ("component_id", "component id", "unique identifier of the component", "integer", ""),
        ("part_number", "part number", "internal part number", "text", "format: CP-NNNN"),
        ("name", "component name", "name of the component", "text", ""),
        ("category", "category", "kind of component", "text",
         "pcb, semiconductor, sensor, display, battery, enclosure, connector_cable, packaging, mechanical"),
        ("unit_of_measure", "unit of measure", "unit in which quantities of this component are counted", "text",
         "pcs, set, m"),
        ("standard_cost", "standard cost", "planning cost per unit in EUR, set at the start of 2025", "real",
         "not updated during the year"),
        ("last_purchase_price", "last purchase price", "unit price in EUR of the most recent non-cancelled purchase order",
         "real", "NULL when the component was never ordered in 2025"),
        ("preferred_supplier_id", "preferred supplier id", "supplier normally used for this component", "integer",
         "purchase_orders.supplier_id can differ"),
        ("lead_time_days", "lead time", "usual days between order and delivery", "integer", ""),
        ("min_order_quantity", "minimum order quantity", "smallest quantity the supplier accepts per order", "integer", ""),
        ("status", "status", f"lifecycle status ({SNAP})", "text", "active, phase_out, obsolete"),
    ],
    "bill_of_materials": [
        ("bom_id", "bom line id", "unique identifier of one bill-of-materials line", "integer", ""),
        ("product_sku", "product sku", "sku of the finished device", "text",
         "same codes as the device skus HW-201 to HW-216 in the healthtech database; no foreign key"),
        ("product_name", "product name", "name of the finished device", "text", "same names as the healthtech products"),
        ("component_id", "component id", "component used by the device", "integer", ""),
        ("quantity_per_unit", "quantity per unit", "quantity of the component needed for one device", "real",
         "in the unit of components.unit_of_measure"),
        ("revision", "revision", "revision of the bill of materials the line belongs to", "text", "A, B, C"),
        ("status", "status", f"line status ({SNAP})", "text", "released, superseded"),
    ],
    "purchase_orders": [
        ("purchase_order_id", "purchase order id", "unique identifier of the purchase order", "integer", ""),
        ("po_number", "po number", "purchase order reference", "text", "format: PO-2025-NNNN"),
        ("supplier_id", "supplier id", "supplier the order was placed with", "integer", ""),
        ("component_id", "component id", "component ordered (one component per order)", "integer", ""),
        ("order_date", "order date", "date the order was placed", "date", "format: YYYY-MM-DD"),
        ("expected_date", "expected date", "delivery date promised by the supplier", "date", "format: YYYY-MM-DD"),
        ("received_date", "received date", "date the goods arrived in the warehouse", "date",
         "format: YYYY-MM-DD; NULL if nothing arrived; for partially_received orders it is the first delivery"),
        ("quantity_ordered", "quantity ordered", "units ordered", "integer", ""),
        ("quantity_received", "quantity received", "units that actually arrived", "integer",
         "0 if nothing arrived; may be lower or slightly higher than quantity_ordered"),
        ("unit_price", "unit price", "price per unit agreed on the order, in EUR", "real", "not the standard cost"),
        ("total_amount", "total amount", "quantity_ordered * unit_price, in EUR, VAT excluded", "real",
         "based on the quantity ordered, not on the quantity received; shipping not included"),
        ("status", "status", f"order status ({SNAP})", "text", "open, partially_received, received, cancelled"),
    ],
    "production_batches": [
        ("batch_id", "batch id", "unique identifier of the production batch", "integer", ""),
        ("batch_code", "batch code", "batch reference", "text", "format: PB-2025-NNN"),
        ("product_sku", "product sku", "sku of the device produced", "text", "same codes as the healthtech devices"),
        ("product_name", "product name", "name of the device produced", "text", "same names as the healthtech products"),
        ("production_line", "production line", "line of the Nexora plant that ran the batch", "text", "Linea A, Linea B, Linea C"),
        ("start_date", "start date", "date production started or is scheduled to start", "date", "format: YYYY-MM-DD"),
        ("expected_end_date", "expected end date", "planned end date", "date", "format: YYYY-MM-DD"),
        ("end_date", "end date", "date production actually finished", "date", "format: YYYY-MM-DD; NULL if not finished"),
        ("units_planned", "units planned", "units the batch was planned for", "integer", ""),
        ("units_produced", "units produced", "units that came off the line, scrapped ones included", "integer",
         "NULL for planned batches; good units = units_produced - units_scrapped"),
        ("units_scrapped", "units scrapped", "units thrown away for defects", "integer", "NULL for planned batches"),
        ("status", "status", f"batch status ({SNAP})", "text", "planned, in_progress, completed, on_hold, cancelled"),
    ],
    "quality_checks": [
        ("check_id", "check id", "unique identifier of the quality check", "integer", ""),
        ("batch_id", "batch id", "production batch inspected", "integer", "NULL for incoming checks"),
        ("purchase_order_id", "purchase order id", "purchase order inspected on arrival", "integer",
         "NULL for checks on production batches"),
        ("check_type", "check type", "kind of inspection", "text",
         "incoming, in_process, final_test, electrical_safety, packaging_audit"),
        ("check_date", "check date", "date of the inspection", "date", "format: YYYY-MM-DD"),
        ("units_sampled", "units sampled", "units inspected", "integer", ""),
        ("units_failed", "units failed", "inspected units found out of specification", "integer",
         "can be above 0 even when result is pass (within tolerance)"),
        ("result", "result", "outcome of the inspection", "text", "pass, conditional, fail"),
        ("inspector_code", "inspector code", "code of the quality inspector", "text", "format: QC-NN; no names"),
    ],
    "warehouse_stock": [
        ("stock_id", "stock id", "unique identifier of the stock record", "integer", ""),
        ("component_id", "component id", "component stored", "integer", "a component can be in two warehouses"),
        ("warehouse", "warehouse", "warehouse holding the stock", "text", "Magazzino Bologna, Magazzino Napoli, Magazzino Milano"),
        ("quantity_on_hand", "quantity on hand", "units physically in the warehouse", "integer", ""),
        ("quantity_reserved", "quantity reserved", "units already assigned to planned batches", "integer",
         "available = on hand - reserved"),
        ("reorder_level", "reorder level", "on-hand quantity below which procurement should reorder", "integer", ""),
        ("last_movement_date", "last movement date", "date of the last stock movement", "date", "format: YYYY-MM-DD"),
        ("status", "status", f"stock status as set by the nightly job ({SNAP})", "text", "ok, low, out_of_stock"),
    ],
}

# --------------------------------------------------------------------------
# Reference data (all names are fictional)
# --------------------------------------------------------------------------

CATEGORY_COMPONENTS = {
    "pcb": ["PCB main board", "PCB power board", "PCB sensor interface board", "PCB display driver board",
            "PCB radio board", "PCB charging board", "PCB gateway carrier board", "PCB analog front-end board",
            "PCB keypad board", "PCB expansion board"],
    "semiconductor": ["MCU ARM Cortex-M4", "MCU ARM Cortex-M0+", "Wi-Fi module 2.4 GHz", "BLE 5 module",
                      "LTE-M modem", "ADC 24 bit", "ADC 16 bit", "Voltage regulator 3V3", "Voltage regulator 5V",
                      "Flash memory 16 MB", "Flash memory 64 MB", "Accelerometer 3-axis", "Temperature sensor IC",
                      "Real-time clock IC"],
    "sensor": ["SpO2 optical sensor", "ECG electrodes front-end", "Pressure transducer", "Flow sensor",
               "Load cell 200 kg", "Load cell 5 kg", "Infrared thermopile", "Occupancy capacitive sensor",
               "Test strip reader", "Respiration belt sensor"],
    "display": ["LCD 4.3 in", "LCD 7 in touch", "LCD 10 in touch", "OLED 1.3 in", "E-ink 2.9 in",
                "LED segment display", "Touch controller"],
    "battery": ["Li-ion cell 2000 mAh", "Li-ion pack 5200 mAh", "Li-Po cell 500 mAh", "Li-ion pack 8000 mAh",
                "Battery protection IC", "Charger IC", "Coin cell backup", "Power supply 12V"],
    "enclosure": ["Housing ABS shell", "Housing polycarbonate", "Antimicrobial front panel", "Rear cover",
                  "Wall mount bracket", "Rubber bumper", "Silicone wristband", "Display window", "Handle grip",
                  "Battery door", "Stand base", "Cuff housing"],
    "connector_cable": ["USB-C connector", "Power connector", "ECG lead cable 5-wire", "ECG lead cable 10-wire",
                        "SpO2 cable", "Ethernet connector RJ45", "Antenna 2.4 GHz", "Antenna LTE", "Ribbon cable",
                        "Pressure hose", "Silicone tubing", "Cable harness"],
    "packaging": ["Carton box small", "Carton box large", "Foam insert", "Anti-static bag", "User manual printed",
                  "Quick start guide", "Label set", "Pallet wrap film", "Carry case"],
    "mechanical": ["Screw M3 set", "Screw M4 set", "Gasket seal", "Pump motor", "Pump valve", "Piezo buzzer",
                   "Speaker 8 ohm", "Vibration motor"],
}
COST_RANGE = {"pcb": (8, 60), "semiconductor": (1.5, 22), "sensor": (4, 45), "display": (6, 70), "battery": (3, 35),
              "enclosure": (0.8, 14), "connector_cable": (0.4, 9), "packaging": (0.2, 6), "mechanical": (0.3, 18)}
UNIT_OVERRIDE = {"Silicone tubing": "m", "Ribbon cable": "m", "Pressure hose": "m", "Pallet wrap film": "m",
                 "Screw M3 set": "set", "Screw M4 set": "set", "Label set": "set"}
LEAD_RANGE = {"pcb": (21, 45), "semiconductor": (28, 84), "sensor": (21, 56), "display": (21, 56), "battery": (14, 42),
              "enclosure": (14, 35), "connector_cable": (7, 28), "packaging": (5, 14), "mechanical": (10, 30)}
QTY_RANGE = {"pcb": (100, 800), "semiconductor": (200, 3000), "sensor": (100, 1000), "display": (100, 600),
             "battery": (100, 1200), "enclosure": (200, 2000), "connector_cable": (300, 4000),
             "packaging": (500, 6000), "mechanical": (300, 5000)}

NAME_ROOTS = ["Orvanta", "Brenzio", "Valtek", "Lumeris", "Cavelli", "Norvik", "Tessaro", "Altamar", "Pellico", "Quarzo",
              "Meridia", "Solvik", "Ferrano", "Kordell", "Vantis", "Zeltro", "Arvena", "Belmora", "Corvino", "Drexil",
              "Evarta", "Fylmer", "Gallora", "Hexen", "Ilvara", "Jorvik", "Kalmar", "Lorvena", "Mintra", "Nuvola",
              "Ostrel", "Pavion", "Quentra", "Rivalto", "Sorvana", "Tarsen", "Umbrel", "Velzor", "Wexmar", "Zafiro"]
SECTORS = ["Elettronica", "Components", "Plastics", "Sensors", "Precision", "Micro", "Energy", "Systems", "Packaging",
           "Metalli", "Optics", "Cables"]
# (country, legal form, cities, number of suppliers)
COUNTRIES = [("Italia", "S.r.l.", ["Torino", "Brescia", "Padova", "Modena", "Ancona", "Catania"], 14),
             ("Germania", "GmbH", ["Stuttgart", "Nuremberg", "Dresden"], 6),
             ("Polonia", "Sp. z o.o.", ["Wroclaw", "Poznan"], 4),
             ("Repubblica Ceca", "s.r.o.", ["Brno", "Plzen"], 3),
             ("Spagna", "S.L.", ["Valencia", "Zaragoza"], 3),
             ("Portogallo", "Lda", ["Porto"], 2),
             ("Romania", "S.R.L.", ["Cluj-Napoca"], 2),
             ("Taiwan", "Co. Ltd", ["Taichung", "Hsinchu"], 2)]
WAREHOUSES = ["Magazzino Bologna", "Magazzino Napoli", "Magazzino Milano"]
LINES = ["Linea A", "Linea B", "Linea C"]

# components that must appear in the bill of materials of each device (by device name)
MUST = {
    "NX-Monitor 300": ["SpO2 optical sensor", "ECG electrodes front-end", "Pressure transducer", "LCD 7 in touch", "SpO2 cable"],
    "NX-Monitor 500": ["SpO2 optical sensor", "ECG electrodes front-end", "Pressure transducer", "LCD 10 in touch",
                       "Wi-Fi module 2.4 GHz", "ECG lead cable 5-wire"],
    "NX-ECG 12": ["ECG electrodes front-end", "ECG lead cable 10-wire", "LCD 4.3 in", "PCB analog front-end board"],
    "NX-Holter 24": ["ECG electrodes front-end", "ECG lead cable 5-wire", "Flash memory 64 MB", "OLED 1.3 in", "Silicone wristband"],
    "NX-Spiro": ["Flow sensor", "Silicone tubing", "OLED 1.3 in", "BLE 5 module"],
    "NX-Oxi Band": ["SpO2 optical sensor", "Silicone wristband", "OLED 1.3 in", "BLE 5 module", "Li-Po cell 500 mAh"],
    "NX-Pressione Home": ["Pressure transducer", "Pump motor", "Pump valve", "Cuff housing", "Pressure hose", "LED segment display"],
    "NX-Bilancia Smart": ["Load cell 200 kg", "BLE 5 module", "LED segment display", "Stand base"],
    "NX-Gateway IoT": ["PCB gateway carrier board", "Wi-Fi module 2.4 GHz", "Ethernet connector RJ45", "Antenna 2.4 GHz"],
    "NX-Gateway IoT Pro": ["PCB gateway carrier board", "LTE-M modem", "Antenna LTE", "Ethernet connector RJ45", "Flash memory 64 MB"],
    "NX-Infuse 2": ["Pump motor", "Pump valve", "Flow sensor", "Silicone tubing", "LCD 4.3 in", "Piezo buzzer"],
    "NX-Temp Sensor": ["Infrared thermopile", "Temperature sensor IC", "BLE 5 module", "Coin cell backup"],
    "NX-Bed Sensor": ["Occupancy capacitive sensor", "Load cell 5 kg", "Wi-Fi module 2.4 GHz", "Power supply 12V"],
    "NX-Glucose Link": ["Test strip reader", "BLE 5 module", "OLED 1.3 in", "Coin cell backup"],
    "NX-Kiosk Accettazione": ["LCD 10 in touch", "Touch controller", "Power supply 12V", "Ethernet connector RJ45", "Wall mount bracket"],
    "NX-Monitor 200": ["SpO2 optical sensor", "LCD 4.3 in", "SpO2 cable", "PCB sensor interface board"],
}
BASE_BOM = ["PCB main board", "MCU ARM Cortex-M4", "Voltage regulator 3V3", "Housing ABS shell", "USB-C connector",
            "Carton box small", "User manual printed", "Label set"]
EXTRA_POOL = ["Screw M3 set", "Screw M4 set", "Gasket seal", "Rear cover", "Foam insert", "Anti-static bag",
              "Quick start guide", "Rubber bumper", "Battery door", "Power connector", "Cable harness",
              "Flash memory 16 MB", "Real-time clock IC", "Li-ion cell 2000 mAh", "Charger IC",
              "Battery protection IC", "Housing polycarbonate", "Carton box large"]


def iso(d):
    return d.isoformat()


def rand_date(rng, lo, hi):
    return lo + timedelta(days=rng.randint(0, (hi - lo).days))


def load_devices():
    if not HEALTH_PATH.exists():
        raise SystemExit(f"{HEALTH_PATH} not found: run make_healthtech_toy.py first")
    con = sqlite3.connect(f"file:{HEALTH_PATH}?mode=ro", uri=True)
    rows = con.execute("SELECT sku, name, release_date, status FROM products WHERE product_type = 'device' "
                       "ORDER BY product_id").fetchall()
    con.close()
    if len(rows) != 16:
        raise SystemExit(f"expected 16 devices in healthtech_toy.products, found {len(rows)}")
    return rows


def generate(rng):
    devices = load_devices()

    # ---- suppliers ----
    categories = list(CATEGORY_COMPONENTS)
    countries = [c for c in COUNTRIES for _ in range(c[3])]
    rng.shuffle(countries)
    roots = NAME_ROOTS[:]
    rng.shuffle(roots)
    suppliers, supplier_cat = [], {}
    for i, (country, legal, cities, _) in enumerate(countries, start=1):
        cat = categories[(i - 1) % 9] if i <= 27 else "multi_category"
        stype = "distributor" if cat == "multi_category" else rng.choices(
            ["manufacturer", "contract_manufacturer", "distributor"], [6, 2, 2])[0]
        name = f"{roots[i - 1]} {rng.choice(SECTORS)} {legal}"
        status = rng.choices(["approved", "probation", "blocked"], [30, 4, 2])[0] if i > 3 else "approved"
        rating = round(rng.uniform(2.0, 4.9), 1) if status != "approved" else round(rng.uniform(3.2, 5.0), 1)
        suppliers.append((i, name, country, rng.choice(cities), stype, cat, rng.choice([30, 45, 60, 60, 90]),
                          rating, iso(rand_date(rng, date(2015, 1, 1), date(2025, 6, 30))), status))
        supplier_cat[i] = cat

    # ---- components ----
    comps, comp_by_name = [], {}
    cid = 0
    for cat, names in CATEGORY_COMPONENTS.items():
        for nm in names:
            cid += 1
            lo, hi = COST_RANGE[cat]
            cost = round(rng.uniform(lo, hi), 2)
            pool = [s[0] for s in suppliers if supplier_cat[s[0]] in (cat, "multi_category")]
            lead = rng.randint(*LEAD_RANGE[cat])
            moq = rng.choice([10, 50, 100, 250, 500])
            comps.append([cid, f"CP-{1000 + cid * 7:04d}", nm, cat, UNIT_OVERRIDE.get(nm, "pcs"), cost, None,
                          rng.choice(pool), lead, moq, "active"])
            comp_by_name[nm] = cid
    # lifecycle: a few phase_out / obsolete
    for c in rng.sample(comps, 12):
        c[10] = "phase_out" if rng.random() < 0.65 else "obsolete"
    comp_row = {c[0]: c for c in comps}

    # ---- bill of materials ----
    bom = []
    for sku, name, _, _ in devices:
        names = list(dict.fromkeys(BASE_BOM + MUST[name] + rng.sample(EXTRA_POOL, rng.randint(1, 3))))
        rev = rng.choice(["A", "B", "B", "C"])
        for nm in names:
            c = comp_row[comp_by_name[nm]]
            if c[4] == "m":
                q = round(rng.uniform(0.2, 1.5), 2)
            elif c[3] in ("pcb", "display", "semiconductor") or "set" == c[4]:
                q = 1 if rng.random() < 0.8 else 2
            else:
                q = rng.choice([1, 1, 1, 2, 4])
            status = "superseded" if c[10] == "obsolete" else "released"
            bom.append((len(bom) + 1, sku, name, c[0], float(q), rev, status))

    # ---- purchase orders ----
    weights = [3 if c[10] == "active" else 1 for c in comps]
    pos = []
    last_price = {}
    for n in range(1, 261):
        c = rng.choices(comps, weights)[0]
        if rng.random() < 0.8:
            sup = c[7]
        else:
            pool = [s[0] for s in suppliers if supplier_cat[s[0]] in (c[3], "multi_category")]
            sup = rng.choice(pool)
        order = date(2025, 1, 2) + timedelta(days=rng.randint(0, 337))
        expected = min(order + timedelta(days=c[8] + rng.randint(0, 5)), YEAR_END)
        roll = rng.random()
        delta = rng.randint(-3, 0) if roll < 0.62 else rng.randint(1, 10) if roll < 0.90 else rng.randint(11, 30)
        arrival = expected + timedelta(days=delta)
        lo, hi = QTY_RANGE[c[3]]
        qty = max(c[9], rng.randint(lo // 10, hi // 10) * 10)
        price = round(c[5] * rng.uniform(0.85, 1.15), 2)
        total = round(qty * price, 2)
        status, received, qrec = "open", None, 0
        if rng.random() < 0.05:
            status = "cancelled"
        elif arrival <= SNAPSHOT:
            r = rng.random()
            received = iso(arrival)
            if r < 0.06:
                status, qrec = "partially_received", int(qty * rng.uniform(0.4, 0.9) // 10 * 10)
            else:
                status = "received"
                qrec = qty if r < 0.88 else int(qty * rng.uniform(0.95, 0.99)) if r < 0.96 else int(qty * 1.03)
        pos.append((n, f"PO-2025-{n:04d}", sup, c[0], iso(order), iso(expected), received, qty, qrec, price, total, status))
        if status != "cancelled" and (c[0] not in last_price or order >= last_price[c[0]][0]):
            last_price[c[0]] = (order, price)
    for c in comps:
        if c[0] in last_price:
            c[6] = last_price[c[0]][1]
    comps = [tuple(c) for c in comps]

    # ---- production batches ----
    weight = {"active": 4, "beta": 1, "discontinued": 1}
    batches = []
    rows_dev = devices
    for n in range(1, 111):
        sku, name, release, pstatus = rng.choices(rows_dev, [weight[d[3]] for d in rows_dev])[0]
        lo = max(date.fromisoformat(release), date(2025, 1, 6))
        hi = date(2025, 6, 30) if pstatus == "discontinued" else date(2025, 12, 31)
        if lo >= hi:
            lo = hi - timedelta(days=30)
        start = rand_date(rng, lo, hi)
        planned = rng.choice([20, 30, 50, 60, 80, 100, 150, 200, 250, 300, 400])
        expected_end = min(start + timedelta(days=rng.randint(3, 15)), YEAR_END)
        slip = rng.choice([0, 0, 0, 1, 2, 4, 7])
        actual_end = expected_end + timedelta(days=slip)
        line = rng.choice(LINES)
        if start > SNAPSHOT:
            status, end, prod, scrap = "planned", None, None, None
        elif rng.random() < 0.03:
            status, end, prod, scrap = "cancelled", None, 0, 0
        elif actual_end > SNAPSHOT:
            span = max((actual_end - start).days, 1)
            done = (SNAPSHOT - start).days / span
            status, end = "in_progress", None
            prod = int(planned * min(done, 0.95) // 5 * 5)
            scrap = int(prod * rng.choice([0, 0.01, 0.02, 0.04]))
        else:
            status = "on_hold" if rng.random() < 0.06 else "completed"
            end = iso(actual_end) if status == "completed" else None
            prod = int(planned * rng.uniform(0.9, 1.0))
            scrap = int(prod * rng.choice([0, 0, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08]))
            if status == "on_hold":
                scrap = int(prod * rng.uniform(0.08, 0.2))
        batches.append((n, f"PB-2025-{n:03d}", sku, name, line, iso(start), iso(expected_end), end, planned, prod, scrap, status))
    batches.sort(key=lambda b: (b[5], b[0]))
    batches = [(i,) + b[1:] for i, b in enumerate(batches, start=1)]
    batches = [(i, f"PB-2025-{i:03d}") + b[2:] for i, b in enumerate(batches, start=1)]

    # ---- quality checks ----
    checks = []

    def add_check(batch_id, po_id, ctype, d, sampled, failed, result):
        checks.append((len(checks) + 1, batch_id, po_id, ctype, iso(d), sampled, failed, result,
                       f"QC-{rng.randint(1, 12):02d}"))

    for b in batches:
        if b[11] in ("planned", "cancelled"):
            continue
        start = date.fromisoformat(b[5])
        stop = date.fromisoformat(b[7]) if b[7] else SNAPSHOT
        produced = b[9] or 0
        kinds = rng.sample(["in_process", "final_test", "electrical_safety", "packaging_audit"], rng.choice([1, 2, 2]))
        for k, kind in enumerate(kinds):
            d = min(rand_date(rng, start, max(stop, start)), SNAPSHOT)
            sampled = max(5, min(produced, rng.choice([8, 10, 16, 20, 32, 50])))
            if b[11] == "on_hold" and k == 0:
                result = "fail"
            else:
                result = rng.choices(["pass", "conditional", "fail"], [84, 10, 6])[0]
            failed = (rng.choice([0, 0, 0, 1]) if result == "pass" else rng.randint(1, 2) if result == "conditional"
                      else rng.randint(2, max(3, sampled // 4)))
            add_check(b[0], None, kind, d, sampled, min(failed, sampled), result)
    received_pos = [p for p in pos if p[6]]
    for p in rng.sample(received_pos, 40):
        d = min(date.fromisoformat(p[6]) + timedelta(days=rng.randint(0, 3)), SNAPSHOT)
        sampled = max(5, min(p[8], rng.choice([10, 20, 32, 50, 80])))
        result = rng.choices(["pass", "conditional", "fail"], [85, 9, 6])[0]
        failed = (rng.choice([0, 0, 1]) if result == "pass" else rng.randint(1, 2) if result == "conditional"
                  else rng.randint(2, max(3, sampled // 5)))
        add_check(None, p[0], "incoming", d, sampled, min(failed, sampled), result)
    checks.sort(key=lambda c: (c[4], c[0]))
    checks = [(i,) + c[1:] for i, c in enumerate(checks, start=1)]

    # ---- warehouse stock ----
    stock = []
    for c in comps:
        _, _, _, cat, _, _, _, _, lead, moq, cstatus = c
        n_wh = 2 if rng.random() < 0.66 else 1
        for wh in rng.sample(WAREHOUSES, n_wh):
            lo, hi = QTY_RANGE[cat]
            reorder = max(20, int(rng.randint(lo, hi) * 0.25 // 10 * 10))
            if cstatus == "obsolete":
                on_hand = rng.choice([0, 0, rng.randint(5, 120)])
            else:
                on_hand = rng.choice([0, int(reorder * rng.uniform(0.2, 1.0)), int(reorder * rng.uniform(1.0, 6.0))] +
                                     [int(reorder * rng.uniform(1.0, 6.0))] * 3)
            reserved = int(on_hand * rng.choice([0, 0, 0.1, 0.3, 0.6, 1.0, 1.1]))
            computed = "out_of_stock" if on_hand == 0 else "low" if on_hand <= reorder else "ok"
            status = "ok" if (computed == "low" and rng.random() < 0.15) else computed  # stale nightly job
            stock.append((len(stock) + 1, c[0], wh, on_hand, reserved, reorder,
                          iso(rand_date(rng, date(2025, 9, 1), SNAPSHOT)), status))

    return {"suppliers": suppliers, "components": comps, "bill_of_materials": bom, "purchase_orders": pos,
            "production_batches": batches, "quality_checks": checks, "warehouse_stock": stock}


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
    # the video upload: two databases of the same company, named without "_toy"
    write_zip(NEXORA_ZIP, [("healthtech.sqlite", HEALTH_PATH.read_bytes()),
                           ("manufacturing.sqlite", DB_PATH.read_bytes())])


def write_xlsx(path, tables):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        print("WARNING: openpyxl not available, xlsx skipped. "
              "Run with: uv run --no-project --with openpyxl python make_manufacturing_toy.py", file=sys.stderr)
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
    wb.properties.creator = "make_manufacturing_toy.py"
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

    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

    def one(sql):
        return con.execute(sql).fetchone()[0]

    check(one("PRAGMA integrity_check") == "ok", "integrity_check ok")
    check(con.execute("PRAGMA foreign_key_check").fetchall() == [], "foreign_key_check: every FK resolves")
    counts = {t: one(f"SELECT COUNT(*) FROM {t}") for t in TABLES}
    total = sum(counts.values())
    check(800 <= total <= 1200, f"{total} rows in {len(TABLES)} tables: {counts}")
    for t in TABLES:
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        with open(DESC_DIR / f"{t}.csv", newline="", encoding="utf-8") as fh:
            desc = list(csv.reader(fh))
        check(desc[0] == ["original_column_name", "column_name", "column_description", "data_format",
                          "value_description"] and [r[0] for r in desc[1:]] == cols,
              f"database_description/{t}.csv matches table_info ({len(cols)} columns)")

    # same devices as healthtech_toy.products
    h = sqlite3.connect(f"file:{HEALTH_PATH}?mode=ro", uri=True)
    hdev = set(h.execute("SELECT sku, name FROM products WHERE product_type = 'device'").fetchall())
    h.close()
    for t in ("bill_of_materials", "production_batches"):
        used = set(con.execute(f"SELECT DISTINCT product_sku, product_name FROM {t}").fetchall())
        check(used <= hdev, f"{t}: every product_sku/product_name is a healthtech device ({len(used)} of {len(hdev)})")
    check(set(con.execute("SELECT DISTINCT product_sku, product_name FROM bill_of_materials").fetchall()) == hdev,
          "bill_of_materials covers all 16 healthtech devices")

    in_2025 = [("purchase_orders", "order_date"), ("purchase_orders", "expected_date"), ("purchase_orders", "received_date"),
               ("production_batches", "start_date"), ("production_batches", "expected_end_date"),
               ("production_batches", "end_date"), ("quality_checks", "check_date"),
               ("warehouse_stock", "last_movement_date")]
    bad = sum(one(f"SELECT COUNT(*) FROM {t} WHERE {c} IS NOT NULL AND {c} NOT LIKE '2025-%'") for t, c in in_2025)
    check(bad == 0, f"all event dates are in 2025 ({bad} outside)")
    check(one("SELECT COUNT(*) FROM suppliers WHERE qualified_since < '2015-01-01' OR qualified_since > '2025-12-31'") == 0,
          "exception: suppliers.qualified_since spans " + " to ".join(
              con.execute("SELECT MIN(qualified_since), MAX(qualified_since) FROM suppliers").fetchone()))
    check(one("SELECT COUNT(*) FROM purchase_orders WHERE expected_date < order_date "
              "OR (received_date IS NOT NULL AND received_date < order_date) OR order_date > '2025-12-15' "
              "OR received_date > '2025-12-15'") == 0, "PO dates ordered; nothing ordered or received after the snapshot")
    check(one("SELECT COUNT(*) FROM purchase_orders WHERE (received_date IS NULL) <> (quantity_received = 0)") == 0,
          "received_date NULL exactly when quantity_received = 0")
    check(one("SELECT COUNT(*) FROM purchase_orders WHERE ABS(total_amount - quantity_ordered * unit_price) > 0.01") == 0,
          "total_amount = quantity_ordered * unit_price")
    check(one("SELECT COUNT(*) FROM production_batches WHERE expected_end_date < start_date "
              "OR (end_date IS NOT NULL AND end_date < start_date) OR (end_date IS NOT NULL AND end_date > '2025-12-15')") == 0,
          "batch dates ordered")
    check(one("SELECT COUNT(*) FROM production_batches WHERE units_scrapped > units_produced") == 0,
          "units_scrapped <= units_produced")
    check(one("SELECT COUNT(*) FROM production_batches WHERE (status = 'planned') <> (units_produced IS NULL)") == 0,
          "units_produced NULL exactly for planned batches")
    check(one("SELECT COUNT(*) FROM quality_checks WHERE (batch_id IS NULL) = (purchase_order_id IS NULL) "
              "OR units_failed > units_sampled OR check_date > '2025-12-15'") == 0,
          "each check targets a batch or a purchase order; failed <= sampled")
    check(one("SELECT COUNT(*) FROM quality_checks q JOIN production_batches b USING(batch_id) "
              "WHERE q.check_date < b.start_date") == 0, "no production check before the batch started")
    check(one("SELECT COUNT(*) FROM quality_checks q JOIN purchase_orders p USING(purchase_order_id) "
              "WHERE q.check_date < p.received_date") == 0, "no incoming check before the goods arrived")
    hits = 0
    for t in TABLES:
        for col, typ in [(r[1], r[2]) for r in con.execute(f"PRAGMA table_info({t})")]:
            if typ == "TEXT":
                hits += one(f"SELECT COUNT(*) FROM {t} WHERE lower({col}) LIKE '%patient%' OR lower({col}) LIKE '%pazient%'")
    check(hits == 0, f"no 'patient'/'paziente' wording in any text column ({hits} hits)")

    print("  ..   hook stats:")
    stats = {
        "POs received after expected_date": "SELECT COUNT(*) FROM purchase_orders WHERE received_date > expected_date",
        "POs received on or before expected_date": "SELECT COUNT(*) FROM purchase_orders WHERE received_date <= expected_date",
        "POs still open past expected_date (no receipt)":
            "SELECT COUNT(*) FROM purchase_orders WHERE status = 'open' AND expected_date < '2025-12-15'",
        "POs 'received' with quantity_received <> quantity_ordered":
            "SELECT COUNT(*) FROM purchase_orders WHERE status = 'received' AND quantity_received <> quantity_ordered",
        "POs whose supplier <> component preferred supplier":
            "SELECT COUNT(*) FROM purchase_orders p JOIN components c USING(component_id) "
            "WHERE p.supplier_id <> c.preferred_supplier_id",
        "POs priced above standard_cost":
            "SELECT COUNT(*) FROM purchase_orders p JOIN components c USING(component_id) WHERE p.unit_price > c.standard_cost",
        "components never ordered": "SELECT COUNT(*) FROM components WHERE last_purchase_price IS NULL",
        "batches with units_scrapped > 0": "SELECT COUNT(*) FROM production_batches WHERE units_scrapped > 0",
        "batches with scrap rate > 5%":
            "SELECT COUNT(*) FROM production_batches WHERE units_produced > 0 AND units_scrapped * 20 > units_produced",
        "batches on_hold": "SELECT COUNT(*) FROM production_batches WHERE status = 'on_hold'",
        "batches with at least one failed check":
            "SELECT COUNT(DISTINCT batch_id) FROM quality_checks WHERE result = 'fail'",
        "failed checks on batches not on_hold":
            "SELECT COUNT(*) FROM quality_checks q JOIN production_batches b USING(batch_id) "
            "WHERE q.result = 'fail' AND b.status <> 'on_hold'",
        "checks with result pass but units_failed > 0":
            "SELECT COUNT(*) FROM quality_checks WHERE result = 'pass' AND units_failed > 0",
        "stock rows status ok although on_hand <= reorder_level":
            "SELECT COUNT(*) FROM warehouse_stock WHERE status = 'ok' AND quantity_on_hand <= reorder_level AND quantity_on_hand > 0",
        "stock rows with reserved > on_hand": "SELECT COUNT(*) FROM warehouse_stock WHERE quantity_reserved > quantity_on_hand",
        "BOM lines superseded": "SELECT COUNT(*) FROM bill_of_materials WHERE status = 'superseded'",
    }
    for label, sql in stats.items():
        print(f"         {label}: {one(sql)}")
    for t, c in [("suppliers", "status"), ("components", "status"), ("purchase_orders", "status"),
                 ("production_batches", "status"), ("quality_checks", "result"), ("warehouse_stock", "status")]:
        vals = ", ".join(f"{v}={n}" for v, n in con.execute(f"SELECT {c}, COUNT(*) FROM {t} GROUP BY 1 ORDER BY 1"))
        print(f"         {t}.{c}: {vals}")
    con.close()

    size = DB_PATH.stat().st_size
    check(size < 1_000_000, f"sqlite size {size} bytes < 1 MB")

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
    with zipfile.ZipFile(NEXORA_ZIP) as z:
        check(z.namelist() == ["healthtech.sqlite", "manufacturing.sqlite"], f"nexora.zip: {z.namelist()}")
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
